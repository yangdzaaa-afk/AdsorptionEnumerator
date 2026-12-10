#!/usr/bin/env bash
set -eu
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
if [ -n "${ADSORPTION_PYTHON:-}" ]; then
    TASK_PYTHON="$ADSORPTION_PYTHON"
elif [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    TASK_PYTHON="$SCRIPT_DIR/.venv/bin/python"
elif [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
    TASK_PYTHON="$VIRTUAL_ENV/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    TASK_PYTHON="$(command -v python3)"
else
    echo "找不到 Python；请准备 Python 3.12 环境，或设置 ADSORPTION_PYTHON。" >&2
    exit 2
fi
if ! "$TASK_PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3,12) else 2)'; then
    echo "需要 Python 3.12 或以上。当前解释器：$TASK_PYTHON" >&2
    exit 2
fi
if ! "$TASK_PYTHON" -c 'import numpy, scipy, matplotlib, pymatgen.core, ase, rdkit' ; then
    echo "核心依赖不完整；请在离线环境用 --no-index --find-links 安装 requirements-core.txt。" >&2
    exit 2
fi
export PYTHONUTF8=1
export PYTHONDONTWRITEBYTECODE=1
export MPLBACKEND=Agg
exec "$TASK_PYTHON" "$SCRIPT_DIR/adsorption_support/launcher.py" --linux-entry "$@"
