"""Progress remains one terminal line and yields cleanly to ordinary messages."""

from io import StringIO
import errno
import os
import sys

import pytest

from adsorption_support.terminal_ui import ProgressLine, RunLog


def _drain_closed_pty(master, read_size):
    """Drain every block after all slave writers close, on Linux and macOS."""
    chunks = []
    while True:
        try:
            chunk = os.read(master, read_size)
        except OSError as error:
            if error.errno == errno.EIO:
                break  # Linux reports a closed PTY slave this way.
            raise
        if not chunk:
            break  # macOS can instead report ordinary EOF.
        chunks.append(chunk)
    return b"".join(chunks)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pseudo-terminal")
@pytest.mark.parametrize("read_size", [10000, 1, 7])
def test_progress_uses_one_real_tty_line_and_finishes_before_logs(read_size):
    import pty
    import select
    import time
    master, slave = pty.openpty()
    try:
        with os.fdopen(os.dup(slave), "w", encoding="utf-8") as stream:
            line = ProgressLine(lambda text: print(text, file=stream, flush=True), stream)
            for count in (2680, 3020, 3310):
                line.update(f"原始起点 {count}/18144；已保留 879")
            line.log("模型已加载")
            line.finish()
        # macOS can discard unread PTY output when the last slave closes.
        # The producer is already closed: collect its final delimited log
        # while retaining the original slave only as a queue keepalive.
        collected = bytearray()
        final_log = "模型已加载".encode("utf-8")
        deadline = time.monotonic() + 5
        while final_log not in collected or not collected.endswith(b"\n"):
            remaining = deadline - time.monotonic()
            assert remaining > 0 and select.select([master], [], [], remaining)[0], "PTY log did not complete"
            chunk = os.read(master, read_size)
            assert chunk, "PTY reached EOF before the final log"
            collected.extend(chunk)
        while select.select([master], [], [], 0)[0]:
            chunk = os.read(master, read_size)
            assert chunk
            collected.extend(chunk)
        os.close(slave)
        slave = None
        result = (bytes(collected) + _drain_closed_pty(master, read_size)).decode("utf-8")
        assert result.count("\x1b[2K") == 3
        assert result.count("\n") == 2  # End progress once, then one log line.
        assert result.index("3310/18144") < result.index("\n") < result.index("模型已加载")
    finally:
        os.close(master)
        if slave is not None:
            os.close(slave)


@pytest.mark.parametrize("terminator", [b"", OSError(errno.EIO, "closed pseudo-terminal")])
def test_pty_drain_collects_split_utf8_before_either_eof_form(monkeypatch, terminator):
    expected = "\r\x1b[2K进度\r\n模型已加载\r\n".encode("utf-8")
    chunks = iter([*(expected[i:i + 2] for i in range(0, len(expected), 2)), terminator])
    def read(fd, size):
        assert fd == 123 and size == 2
        chunk = next(chunks)
        if isinstance(chunk, OSError):
            raise chunk
        return chunk
    monkeypatch.setattr(os, "read", read)
    assert _drain_closed_pty(123, 2) == expected


def test_pty_drain_does_not_hide_unrelated_read_errors(monkeypatch):
    def read(fd, size):
        raise OSError(errno.EBADF, "invalid descriptor")
    monkeypatch.setattr(os, "read", read)
    with pytest.raises(OSError) as caught:
        _drain_closed_pty(123, 2)
    assert caught.value.errno == errno.EBADF


def test_redirected_output_keeps_plain_readable_log_lines():
    stream = StringIO()
    line = ProgressLine(lambda text: print(text, file=stream), stream)
    line.update("原始起点 1/2")
    line.update("原始起点 2/2")
    line.log("完成")
    assert stream.getvalue().splitlines() == ["原始起点 1/2", "原始起点 2/2", "完成"]
    assert "\x1b" not in stream.getvalue()


def test_model_steps_are_rate_limited_on_screen_but_complete_in_log(tmp_path, monkeypatch):
    now = [0.]
    monkeypatch.setattr("adsorption_support.terminal_ui.time.monotonic", lambda: now[0])
    output = []
    log = RunLog(ProgressLine(output.append))
    log.write("ML 预弛豫 1/4：候选 1。")
    for step in range(5):
        now[0] = step * .6
        log.write(f"ML 优化进度 1/4；步数 {step}/50；最大力 0.300 eV/Å")
    log.write("预选阶段：检查模型终点并合并严格相近的结构…")
    saved = log.save(tmp_path).read_text(encoding="utf-8")
    steps = [line for line in output if line.startswith("ML 优化进度")]
    assert len(steps) == 2
    assert "步数 0/50" in steps[0] and "步数 4/50" in steps[-1]
    assert saved.count("ML 优化进度") == 5
    assert output[-1] == "检查模型终点并合并严格相近的结构…"


def test_single_point_progress_keeps_all_scores_in_log_without_screen_flood(tmp_path, monkeypatch):
    now = [0.]
    monkeypatch.setattr("adsorption_support.terminal_ui.time.monotonic", lambda: now[0])
    output = []
    log = RunLog(ProgressLine(output.append))
    for index in range(10):
        now[0] = index * .3
        log.write(f"ML 单点进度 {index + 1}/10；成功 {index + 1}；失败 0")
    saved = log.save(tmp_path).read_text(encoding="utf-8")
    assert len(output) == 2 and saved.count('ML 单点进度') == 10


@pytest.mark.parametrize("prefix", ["几何核对", "分数核对", "相似分组"])
def test_reselection_progress_uses_the_same_rate_limited_line(tmp_path, monkeypatch, prefix):
    now=[0.]
    monkeypatch.setattr("adsorption_support.terminal_ui.time.monotonic", lambda:now[0])
    output=[]
    log=RunLog(ProgressLine(output.append))
    for i in range(10):
        now[0]=i*.3
        log.write(f"{prefix} {i+1}/10")
    saved=log.save(tmp_path).read_text(encoding="utf-8")
    assert len(output)==2 and saved.count(prefix)==10
