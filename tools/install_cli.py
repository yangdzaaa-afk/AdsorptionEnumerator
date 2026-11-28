"""Install the user command without changing the caller's working directory.

Uses only the standard library; no package download or root access is needed.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shlex
import stat
import tempfile


MARKER = "# AdsorptionEnumerator managed command"
PATH_START = "# >>> AdsorptionEnumerator PATH >>>"
PATH_END = "# <<< AdsorptionEnumerator PATH <<<"


def atomic_text(path, text, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                         prefix=".adsorb-install-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.chmod(mode)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def install(launcher, *, bin_dir=None, shell_init=None, name="adsorb", python=None):
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]*", name):
        raise ValueError("命令名只支持英文字母、数字、下划线和短横线，并以字母开头。")
    launcher = Path(launcher).expanduser().resolve()
    if not launcher.is_file() or not os.access(launcher, os.X_OK):
        raise ValueError(f"启动文件不存在或不可执行：{launcher}")
    directory = Path(bin_dir or Path.home() / ".local/bin").expanduser().resolve()
    command = directory / name
    if command.is_symlink() or (command.exists() and MARKER not in command.read_text(encoding="utf-8")):
        raise ValueError(f"已有同名命令，未覆盖：{command}；可用 --name 更换名字。")
    command_prefix = ""
    if python is not None:
        # Preserve a virtual environment entry point instead of resolving
        # its symlink to the shared base interpreter.
        python = Path(python).expanduser().absolute()
        if not python.is_file() or not os.access(python, os.X_OK):
            raise ValueError(f"Python 不存在或不可执行：{python}")
        command_prefix = "export ADSORPTION_PYTHON=" + shlex.quote(str(python)) + "\n"
    content = f'#!/bin/sh\n{MARKER}\n{command_prefix}exec {shlex.quote(str(launcher))} "$@"\n'
    # Validate shell configuration before making any change.
    path_file, updated = None, None
    if shell_init is not None:
        path_file = Path(shell_init).expanduser().resolve()
        old = path_file.read_text(encoding="utf-8") if path_file.exists() else ""
        block = (f'{PATH_START}\ncase ":$PATH:" in\n'
                 f'  *:{shlex.quote(str(directory))}:*) ;;\n'
                 f'  *) export PATH={shlex.quote(str(directory))}:"$PATH" ;;\nesac\n{PATH_END}')
        if PATH_START in old or PATH_END in old:
            pattern = re.compile(re.escape(PATH_START) + r".*?" + re.escape(PATH_END), re.S)
            if old.count(PATH_START) != 1 or old.count(PATH_END) != 1 or not pattern.search(old):
                raise ValueError(f"PATH 管理块不完整，未修改：{path_file}")
            updated = pattern.sub(lambda _: block, old)
        else:
            updated = old + ("" if not old or old.endswith("\n") else "\n") + "\n" + block + "\n"
    if not command.exists() or command.read_text(encoding="utf-8") != content:
        atomic_text(command, content, 0o755)
    if path_file is not None and updated != old:
        mode = stat.S_IMODE(path_file.stat().st_mode) if path_file.exists() else 0o644
        atomic_text(path_file, updated, mode)
    return command, path_file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launcher", type=Path, default=Path(__file__).resolve().parents[1] / "start_linux.sh")
    parser.add_argument("--name", default="adsorb")
    parser.add_argument("--bin-dir", type=Path)
    parser.add_argument("--python", type=Path, help="固定本地解释器；使用集群启动器时可不指定")
    parser.add_argument("--shell-init", type=Path)
    parser.add_argument("--no-path", action="store_true", help="只安装命令，不修改 shell 配置")
    args = parser.parse_args(argv)
    profile = args.shell_init
    if profile is None and not args.no_path:
        profile = Path.home() / (".zshrc" if Path(os.environ.get("SHELL", "bash")).name == "zsh" else ".bashrc")
    try:
        command, path_file = install(args.launcher, bin_dir=args.bin_dir, name=args.name,
                                     shell_init=None if args.no_path else profile, python=args.python)
    except (OSError, ValueError) as error:
        parser.exit(2, f"安装未完成：{error}\n")
    print(f"已安装命令：{command}\n在 POSCAR 所在目录输入 {args.name} 即可使用。")
    if path_file:
        print(f"PATH 已加入 {path_file}；当前终端执行：. {shlex.quote(str(path_file))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
