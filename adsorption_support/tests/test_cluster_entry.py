"""Exercise the actual container wrapper, including its separate GUI/CLI routes."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.name == "nt", reason="Linux container wrapper requires a POSIX shell")
@pytest.mark.parametrize("private_runtime", ["absent", "unvalidated", "validated"])
@pytest.mark.parametrize("desktop_environment", ["absent", "unvalidated", "validated"])
@pytest.mark.parametrize("arguments,desktop", [([], True), (["POSCAR"], True),
    (["--cli", "--adsorbate", "smiles:O"], False), (["cli", "smiles:O"], False), (["tui"], False)])
def test_real_cluster_script_routes_without_forcing_terminal_and_keeps_resource_caps(tmp_path, arguments, desktop, private_runtime, desktop_environment):
    project = tmp_path/"cluster project"
    libraries = project/".backends/native-runtime/lib"
    libraries.mkdir(parents=True)
    (libraries.parent/"fonts.conf").write_text("test-font-config", encoding="utf-8")
    private = project/".backends/desktop-runtime"
    if private_runtime != "absent":
        private.mkdir()
        if private_runtime == "validated":
            (private/"validated.json").write_text('{}', encoding="utf-8")
    native = project/".backends/native-env"
    if desktop_environment != "absent":
        (native/"bin").mkdir(parents=True)
        (native/"bin/python").touch()
        (native/"bin/python").chmod(0o755)
        if desktop_environment == "validated":
            (native/"desktop-validated.json").write_text('{}', encoding="utf-8")
    fake = tmp_path/"singularity-probe"
    fake.write_text(f"#!{sys.executable}\nimport json,os,sys\n"
        "keys=['ADSORPTION_MEMORY_BUDGET_GB','ADSORPTION_CPU_MAX','OPENBLAS_NUM_THREADS','LD_LIBRARY_PATH','FONTCONFIG_FILE','PYTHONPATH','TCL_LIBRARY','TK_LIBRARY']\n"
        "print(json.dumps({'args':sys.argv[1:],'env':{k:os.environ.get('SINGULARITYENV_'+k)for k in keys}}))\n", encoding="utf-8")
    fake.chmod(0o755)
    script = project/"run_cluster.sh"
    source = (ROOT/"run_cluster.sh").read_text(encoding="utf-8")
    source = source.replace("SINGULARITY=/public/apps/singularity/3.9.2/bin/singularity", "SINGULARITY="+shlex.quote(str(fake)))
    script.write_text(source, encoding="utf-8")
    script.chmod(0o755)
    environment = dict(os.environ, ADSORPTION_MEMORY_BUDGET_GB="20", ADSORPTION_CPU_MAX="10")
    environment.pop("SINGULARITYENV_LD_LIBRARY_PATH", None)
    environment.pop("SINGULARITYENV_FONTCONFIG_FILE", None)
    for key in ('PYTHONPATH', 'TCL_LIBRARY', 'TK_LIBRARY'):
        environment.pop('SINGULARITYENV_'+key, None)
    completed = subprocess.run([str(script), *arguments], capture_output=True, text=True,
                               encoding="utf-8", env=environment, cwd=tmp_path, timeout=10)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    full_desktop = desktop and private_runtime == desktop_environment == "validated"
    assert result['args'][result['args'].index('-B')-1] == str(native/'bin/python' if full_desktop else project/'.venv/bin/python')
    assert result["args"][-2-len(arguments):] == [str(project/"adsorption_support/launcher.py"), "--linux-entry", *arguments]
    assert result["env"]["ADSORPTION_MEMORY_BUDGET_GB"] == "20"
    assert result["env"]["ADSORPTION_CPU_MAX"] == "10"
    assert result["env"]["OPENBLAS_NUM_THREADS"] == "1"
    activated = desktop and private_runtime == "validated"
    assert result["env"]["LD_LIBRARY_PATH"] == (str(private/'lib')+':'+str(libraries) if activated else str(libraries) if desktop else None)
    assert result["env"]["FONTCONFIG_FILE"] == (str(libraries.parent/"fonts.conf") if desktop else None)
    assert result["env"]["PYTHONPATH"] == (str(private/'python') if activated else None)
    assert result["env"]["TCL_LIBRARY"] == (str(private/'lib/tcl8.6') if activated else None)
    assert result["env"]["TK_LIBRARY"] == (str(private/'lib/tk8.6') if activated else None)


@pytest.mark.skipif(os.name == "nt", reason="Linux container wrapper requires a POSIX shell")
@pytest.mark.parametrize("arguments,qualified,setting,active", [
    ([], True, "auto", True), ([], True, "1", True), ([], True, "0", False),
    ([], False, "auto", False), (["--cli"], True, "1", False),
    (["tui"], True, "1", False), (["view"], True, "1", False),
])
def test_cluster_transport_is_verified_and_gui_only(tmp_path, arguments, qualified, setting, active):
    project = tmp_path / "project"
    runtime = project / ".backends/desktop-runtime"
    runtime.mkdir(parents=True)
    (runtime / "x11-raster.json").write_text("{}", encoding="utf-8")
    (project / "tools").mkdir()
    (project / "tools/prepare_cluster_x11.py").write_text(
        f"raise SystemExit({0 if qualified else 1})", encoding="utf-8")
    fake = tmp_path / "singularity"
    fake.write_text(f"#!{sys.executable}\nimport json, os\nprint(json.dumps(dict(os.environ)))", encoding="utf-8")
    fake.chmod(0o755)
    source = (ROOT / "run_cluster.sh").read_text(encoding="utf-8")
    source = source.replace("SINGULARITY=/public/apps/singularity/3.9.2/bin/singularity", "SINGULARITY=" + shlex.quote(str(fake)))
    source = source.replace("/public/apps/anaconda3/bin/python", shlex.quote(sys.executable))
    script = project / "run_cluster.sh"
    script.write_text(source, encoding="utf-8")
    environment = dict(os.environ, ADSORPTION_X11_RASTER=setting, SINGULARITYENV_LD_PRELOAD="/external.so")
    completed = subprocess.run(["bash", str(script), *arguments], capture_output=True, text=True,
                               encoding="utf-8", env=environment, timeout=10)
    assert completed.returncode == 0, completed.stderr
    output = json.loads(completed.stdout)
    expected = str(runtime / "lib/libadsorb-x11.so") + ":/external.so" if active else "/external.so"
    assert output["SINGULARITYENV_LD_PRELOAD"] == expected
    assert output["SINGULARITYENV_QT_XCB_NO_MITSHM"] == "1"
