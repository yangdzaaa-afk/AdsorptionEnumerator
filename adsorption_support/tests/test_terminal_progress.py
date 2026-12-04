"""Progress remains one terminal line and yields cleanly to ordinary messages."""

from io import StringIO
import os
import sys

import pytest

from adsorption_support.terminal_ui import ProgressLine, RunLog


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pseudo-terminal")
def test_progress_uses_one_real_tty_line_and_finishes_before_logs():
    import pty
    master, slave = pty.openpty()
    try:
        with os.fdopen(os.dup(slave), "w", encoding="utf-8") as stream:
            line = ProgressLine(lambda text: print(text, file=stream, flush=True), stream)
            for count in (2680, 3020, 3310):
                line.update(f"原始起点 {count}/18144；已保留 879")
            line.log("模型已加载")
            line.finish()
        result = os.read(master, 10000).decode("utf-8")
        assert result.count("\x1b[2K") == 3
        assert result.count("\n") == 2  # End progress once, then one log line.
        assert result.index("3310/18144") < result.index("\n") < result.index("模型已加载")
    finally:
        os.close(master)
        os.close(slave)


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


@pytest.mark.parametrize("prefix", ["分数核对", "相似分组"])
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
