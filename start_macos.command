#!/bin/zsh
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)" || exit 1
cd -- "$SCRIPT_DIR" || exit 1

if [[ -x "$SCRIPT_DIR/runtime/main/bin/python3.12" ]]; then
    exec "$SCRIPT_DIR/runtime/main/bin/python3.12" -I -B "$SCRIPT_DIR/bundle_bootstrap.py" "$@"
elif [[ -x "$SCRIPT_DIR/.venv/bin/python" ]]; then
    TASK_PYTHON="$SCRIPT_DIR/.venv/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    TASK_PYTHON="$VIRTUAL_ENV/bin/python"
elif [[ -x "$HOME/Python/environments/main-py312/bin/python" ]]; then
    TASK_PYTHON="$HOME/Python/environments/main-py312/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    TASK_PYTHON="$(command -v python3)"
else
    print -u2 "找不到 Python 3。请安装 Python 3.12 后重新启动。"
    read -r "?按回车关闭。"
    exit 2
fi

"$TASK_PYTHON" "$SCRIPT_DIR/adsorption_support/launcher.py"
STATUS=$?
if [[ $STATUS -ne 0 ]]; then
    read -r "?程序退出代码 $STATUS；请按上方说明检查依赖或日志。按回车关闭。"
fi
exit $STATUS
