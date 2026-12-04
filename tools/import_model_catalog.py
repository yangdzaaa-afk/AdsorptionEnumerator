"""Create an explicit backend configuration from an installed public catalog."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adsorption_support.backend_config import BackendOptions, load_backend_config  # noqa: E402
from adsorption_support.catalog_import import merge_catalog  # noqa: E402
from adsorption_support.text_protocol import configure_utf8_stdio  # noqa: E402


def main(argv=None):
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description="登记公共离线模型目录，保留现有模型及筛选设置")
    parser.add_argument("--catalog-root", required=True, type=Path)
    parser.add_argument("--backend-config", type=Path, help="可选的现有配置；保留其模型顺序和流程设置")
    parser.add_argument("--output", required=True, type=Path, help="新配置路径；已有文件不会覆盖")
    parser.add_argument("--container-runtime-json", type=Path, help="可选的显式容器环境映射；用于已在同一容器内运行的应用")
    args = parser.parse_args(argv)
    backend = load_backend_config(args.backend_config).as_dict() if args.backend_config else BackendOptions().as_dict()
    runtimes = json.loads(args.container_runtime_json.read_text(encoding="utf-8")) if args.container_runtime_json else None
    merged = merge_catalog(backend, args.catalog_root, runtimes)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(merged, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output.absolute()), "model_count": len(merged["models"]),
        "added": len(merged["models"]) - len(backend["models"]), "models_loaded": 0,
        "adsorption_domain_expanded": False}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
