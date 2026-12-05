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
@pytest.mark.parametrize("arguments,desktop", [([], True), (["POSCAR"], True),
    (["--cli", "--adsorbate", "smiles:O"], False), (["cli", "smiles:O"], False), (["tui"], False)])
def test_real_cluster_script_routes_without_forcing_terminal_and_keeps_resource_caps(tmp_path, arguments, desktop):
    project = tmp_path/"cluster project"
    libraries = project/".backends/native-runtime/lib"
    libraries.mkdir(parents=True)
    (libraries.parent/"fonts.conf").write_text("test-font-config", encoding="utf-8")
    fake = tmp_path/"singularity-probe"
    fake.write_text(f"#!{sys.executable}\nimport json,os,sys\n"
        "keys=['ADSORPTION_MEMORY_BUDGET_GB','ADSORPTION_CPU_MAX','OPENBLAS_NUM_THREADS','LD_LIBRARY_PATH','FONTCONFIG_FILE']\n"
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
    completed = subprocess.run([str(script), *arguments], capture_output=True, text=True,
                               encoding="utf-8", env=environment, cwd=tmp_path, timeout=10)
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout)
    assert result["args"][-2-len(arguments):] == [str(project/"adsorption_support/launcher.py"), "--linux-entry", *arguments]
    assert result["env"]["ADSORPTION_MEMORY_BUDGET_GB"] == "20"
    assert result["env"]["ADSORPTION_CPU_MAX"] == "10"
    assert result["env"]["OPENBLAS_NUM_THREADS"] == "1"
    assert result["env"]["LD_LIBRARY_PATH"] == (str(libraries) if desktop else None)
    assert result["env"]["FONTCONFIG_FILE"] == (str(libraries.parent/"fonts.conf") if desktop else None)
