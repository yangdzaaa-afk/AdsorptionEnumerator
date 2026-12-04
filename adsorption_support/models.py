"""Model lifecycle and isolated local-checkpoint ASE calculator adapter."""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
import time

from ase.calculators.calculator import Calculator, all_changes
import numpy as np

from .backend_config import BackendOptions
from .runtime_budget import current_budget


class LocalModelCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, config, *, cancel_event=None):
        super().__init__()
        self.cancel_event = cancel_event
        self.calls = 0
        self.current_threads = 1
        self.tuning = None
        self.last_thread_check = 0.
        self.last_tuning_time = 0.
        self.config = BackendOptions.from_dict({"models": [config]}).models[0]
        if not self.config.get("enabled", True):
            raise ValueError("模型已停用：" + self.config["disabled_reason"])
        if current_budget() is not None:
            self.config["threads"] = 1
        self.current_threads = self.config.get("threads", 1)
        path = Path(self.config["path"]).expanduser()
        from .model_artifacts import checkpoint_digest, checkpoint_present
        if self.config["kind"] != "public_catalog" and not checkpoint_present(self.config):
            raise ValueError(f"模型权重不存在：{path}；请先离线安装。")
        self.config["path"] = str(path.resolve())
        if self.config["kind"] == "public_catalog":
            from .catalog_models import resolve_catalog_model
            resolved = resolve_catalog_model(self.config["catalog_root"], self.config["weight_ref"],
                **{key: self.config[key] for key in ("expected_sha256", "expected_catalog_sha256", "expected_adapter_sha256", "expected_runtime_sha256")},
                verify_weights=False)
            if not resolved["file_present"]:
                raise ValueError("公共模型本地权重缺失或文件清单不完整。")
            if Path(self.config["python"]).absolute() != Path(resolved["python"]).absolute():
                raise ValueError("模型运行入口与公共目录不一致。")
        elif self.config.get("expected_sha256") and checkpoint_digest(path) != self.config["expected_sha256"]:
            raise ValueError("模型权重散列与注册记录不同。")
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
                           TRANSFORMERS_OFFLINE="1", MPLBACKEND="Agg")
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + environment.get("PYTHONPATH", "")
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
            environment[variable] = str(self.config.get("threads", 1))
        if self.config["kind"] in {"deepmd", "shared_umlp", "public_catalog"}:
            environment.update(CUDA_VISIBLE_DEVICES="", DP_INTER_OP_PARALLELISM_THREADS="1",
                DP_INTRA_OP_PARALLELISM_THREADS=str(self.current_threads), TF_NUM_INTEROP_THREADS="1",
                TF_NUM_INTRAOP_THREADS=str(self.current_threads))
        if self.config["kind"] in {"shared_umlp", "public_catalog"}:
            environment["TORCHDYNAMO_DISABLE"] = "1"
            environment["TORCH_COMPILE_DISABLE"] = "1"
        command = [self.config.get("python") or sys.executable, "-B", "-m", "adsorption_support.model_worker"]
        execution_runtime = None
        if self.config["kind"] == "public_catalog":
            from .catalog_models import catalog_worker_runtime
            environment["UMLP_THREADS"] = str(self.current_threads)
            runtime_python, execution_runtime = catalog_worker_runtime(self.config, resolved, environment)
            # The public wrapper intentionally replaces PYTHONPATH inside its
            # clean container; bootstrap only our explicitly selected source.
            bootstrap = (f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
                         "from adsorption_support.model_worker import main; raise SystemExit(main())")
            command = [runtime_python, "-B", "-c", bootstrap]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                        encoding="utf-8", bufsize=1, env=environment)
        self.inbox, self.diagnostics = Queue(), deque(maxlen=40)
        def read_output():
            for line in self.process.stdout:
                self.inbox.put(line)
            self.inbox.put(None)
        def read_errors():
            for line in self.process.stderr:
                self.diagnostics.append(line)
        self.readers = [Thread(target=read_output, daemon=True), Thread(target=read_errors, daemon=True)]
        for reader in self.readers:
            reader.start()
        try:
            self.model_info = self._request({"action": "load", "model": self.config})["model"]
            if execution_runtime is not None:
                self.model_info["execution_runtime"] = execution_runtime
        except BaseException:
            self.close()
            raise

    def _request(self, request):
        budget = current_budget()
        if budget is not None:
            budget.wait_for_room(reserve=(512 if request["action"] == "load" else 128) * 2**20)
        try:
            self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise ValueError("模型进程已退出：" + "".join(self.diagnostics)[-2000:]) from error
        start = time.monotonic()
        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                self.close()
                raise InterruptedError("模型计算已取消。")
            if time.monotonic() - start > self.config.get("timeout", 180):
                self.close()
                raise ValueError("模型进程超过单次请求时间预算。")
            try:
                line = self.inbox.get(timeout=.1)
            except Empty:
                continue
            if line is None:
                raise ValueError("模型进程意外退出：" + "".join(self.diagnostics)[-2000:])
            try:
                result = json.loads(line)
            except ValueError as error:
                raise ValueError(f"模型进程返回了无效协议数据：{line[:200]}") from error
            if not result.get("ok"):
                raise ValueError("模型后端失败：" + result.get("error", "unknown"))
            if request["action"] == "evaluate":
                self.calls += 1
            return result

    def set_threads(self, threads):
        if threads != self.current_threads:
            actual = self._request({"action": "set_threads", "threads": threads})["threads"]
            if actual != threads:
                raise ValueError("模型线程设置与请求不符。")
            self.current_threads = actual
            self.model_info["cpu_threads_current"] = actual

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        from .model_routing import applicability_reasons, context_from_atoms
        if hasattr(self, "adsorption_identity"):
            self.atoms.info.setdefault("adsorption_identity", self.adsorption_identity)
        # __new__-based CPU scheduling tests have no worker configuration.
        if "kind" in self.config:
            reasons = applicability_reasons(self.config, context_from_atoms(self.atoms))
            if reasons:
                raise ValueError("模型适用域不匹配：" + "；".join(reasons))
        supported = self.model_info.get("atomic_numbers")
        if supported is not None and set(self.atoms.numbers) - set(supported):
            raise ValueError("模型不覆盖结构中的全部元素。")
        if self.atoms.info.get("charge", 0) != 0 or self.atoms.info.get("spin", 1) != 1:
            raise ValueError("当前界面模型适配器不表达带电或指定磁态，保留几何结果供独立评估。")
        request = {"action": "evaluate", "symbols": self.atoms.get_chemical_symbols(),
                   "positions": self.atoms.positions.tolist(), "cell": self.atoms.cell.array.tolist(),
                   "pbc": self.atoms.pbc.tolist(), "tags": self.atoms.get_tags().tolist()}
        budget = current_budget()
        if (budget is not None and self.config.get("device", "cpu") == "cpu"
                and self.model_info.get("supports_thread_tuning", True)):
            if self.tuning is None:
                from .cpu_tuning import tune
                result = tune(self, request, budget)
                self.model_info["cpu_tuning"] = self.tuning
                self.last_tuning_time = time.monotonic()
            else:
                if time.monotonic() - self.last_thread_check >= 10:
                    cap = budget.available_cpu_budget()
                    tested = self.tuning.get("tested_cap", budget.cpu_max)
                    if (cap > tested and cap >= min(budget.cpu_max, max(2, tested * 2))
                            and time.monotonic() - self.last_tuning_time >= 60
                            and budget.expected_evaluations - self.calls >= 32):
                        from .cpu_tuning import tune
                        self.model_info.setdefault("cpu_tuning_history", []).append(self.tuning)
                        result = tune(self, request, budget)
                        self.model_info["cpu_tuning"] = self.tuning
                        self.last_tuning_time = time.monotonic()
                        self.last_thread_check = time.monotonic()
                        self.results = {"energy": float(result["energy"]), "forces": np.asarray(result["forces"], dtype=float)}
                        return
                    desired = min(self.tuning["selected_threads"], cap)
                    if desired != self.current_threads:
                        self.set_threads(desired)
                        budget.selected_threads = desired
                        budget.log(f"资源调度：按节点负载调整为 {desired} 核。")
                    self.last_thread_check = time.monotonic()
                result = self._request(request)
        else:
            result = self._request(request)
        self.results = {"energy": float(result["energy"]), "forces": np.asarray(result["forces"], dtype=float)}

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=3)
        for reader in self.readers:
            reader.join(timeout=1)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            try:
                stream.close()
            except OSError:
                # A failed launcher can leave buffered stdin on a closed pipe;
                # cleanup must preserve its original diagnostic exception.
                pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
