#!/usr/bin/env bash
set -eu

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
SINGULARITY=/public/apps/singularity/3.9.2/bin/singularity
IMAGE=/public/apps/cp2k-2026.1.sif

export SINGULARITYENV_PYTHONUTF8=1
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
export SINGULARITYENV_MPLBACKEND=Agg
export SINGULARITYENV_ADSORPTION_MEMORY_BUDGET_GB="${ADSORPTION_MEMORY_BUDGET_GB:-20}"
export SINGULARITYENV_ADSORPTION_CPU_MAX="${ADSORPTION_CPU_MAX:-10}"
for variable in OPENBLAS_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS BLIS_NUM_THREADS; do
    export "SINGULARITYENV_${variable}=1"
done
export SINGULARITYENV_QT_X11_NO_MITSHM=1
export SINGULARITYENV_QT_XCB_NO_MITSHM=1
if [ -f "$SCRIPT_DIR/.backends/native-runtime/locale/C.utf8/LC_CTYPE" ]; then
    export SINGULARITYENV_LOCPATH="$SCRIPT_DIR/.backends/native-runtime/locale"
    export SINGULARITYENV_LANG=C.utf8
    export SINGULARITYENV_LC_ALL=C.utf8
fi

# MobaXterm's SSH X11 display is forwarded over the host network. Keep its
# display and cookie inside the clean container environment when present.
for variable in DISPLAY WAYLAND_DISPLAY XAUTHORITY XDG_RUNTIME_DIR; do
    value="${!variable:-}"
    if [ -n "$value" ]; then
        export "SINGULARITYENV_${variable}=${value}"
    fi
done

binds=(--bind /public/apps:/public/apps:ro)
if [ -d /public/software ]; then
    binds+=(--bind /public/software:/public/software:ro)
fi
# Qt's X11 platform queries D-Bus while constructing a window. The minimal
# image has no machine ID, which makes the host D-Bus library abort outright.
if [ -r /etc/machine-id ]; then
    binds+=(--bind /etc/machine-id:/etc/machine-id:ro)
fi
xauthority_file="${XAUTHORITY:-${HOME:-}/.Xauthority}"
if [ -n "${DISPLAY:-}" ] && [ -f "$xauthority_file" ]; then
    export SINGULARITYENV_XAUTHORITY="$xauthority_file"
    binds+=(--bind "$xauthority_file:$xauthority_file:ro")
fi

# Tk is present in the container's Python, but its X11 library lives in the
# already staged graphics runtime. Keep this loader change out of batch/TUI.
needs_desktop=1
case "${1:-}" in
    cli|tui|view) needs_desktop=0 ;;
esac
for argument in "$@"; do
    case "$argument" in
        --cli|--tui|--help|-h) needs_desktop=0 ;;
    esac
done
graphics_libraries="$SCRIPT_DIR/.backends/native-runtime/lib"
if [ "$needs_desktop" -eq 1 ] && [ -d "$graphics_libraries" ]; then
    export SINGULARITYENV_LD_LIBRARY_PATH="$graphics_libraries${SINGULARITYENV_LD_LIBRARY_PATH:+:$SINGULARITYENV_LD_LIBRARY_PATH}"
    desktop_runtime="$SCRIPT_DIR/.backends/desktop-runtime"
    if [ -f "$desktop_runtime/validated.json" ]; then
        export SINGULARITYENV_PYTHONPATH="$desktop_runtime/python${SINGULARITYENV_PYTHONPATH:+:$SINGULARITYENV_PYTHONPATH}"
        export SINGULARITYENV_LD_LIBRARY_PATH="$desktop_runtime/lib:$SINGULARITYENV_LD_LIBRARY_PATH"
        export SINGULARITYENV_TCL_LIBRARY="$desktop_runtime/lib/tcl8.6"
        export SINGULARITYENV_TK_LIBRARY="$desktop_runtime/lib/tk8.6"
    fi
    if [ -f "$SCRIPT_DIR/.backends/native-runtime/fonts.conf" ]; then
        export SINGULARITYENV_FONTCONFIG_FILE="${SINGULARITYENV_FONTCONFIG_FILE:-$SCRIPT_DIR/.backends/native-runtime/fonts.conf}"
    fi
fi

application_python="$SCRIPT_DIR/.venv/bin/python"
desktop_python="$SCRIPT_DIR/.backends/native-env/bin/python"
if [ "$needs_desktop" -eq 1 ] && [ -f "$SCRIPT_DIR/.backends/desktop-runtime/validated.json" ] \
    && [ -f "$SCRIPT_DIR/.backends/native-env/desktop-validated.json" ] && [ -x "$desktop_python" ]; then
    application_python="$desktop_python"
fi

if [ "$needs_desktop" -eq 1 ] && [ "${ADSORPTION_X11_RASTER:-auto}" != 0 ] \
    && [ -f "$SCRIPT_DIR/.backends/desktop-runtime/x11-raster.json" ] \
    && /public/apps/anaconda3/bin/python "$SCRIPT_DIR/tools/prepare_cluster_x11.py" --verify --root "$SCRIPT_DIR" >/dev/null 2>&1; then
    export SINGULARITYENV_LD_PRELOAD="$SCRIPT_DIR/.backends/desktop-runtime/lib/libadsorb-x11.so${SINGULARITYENV_LD_PRELOAD:+:$SINGULARITYENV_LD_PRELOAD}"
    export SINGULARITYENV_ADSORPTION_X11_RASTER="${ADSORPTION_X11_RASTER:-auto}"
fi

exec nice -n 10 "$SINGULARITY" exec --cleanenv \
    "${binds[@]}" \
    "$IMAGE" "$application_python" -B \
    "$SCRIPT_DIR/adsorption_support/launcher.py" --linux-entry "$@"
