from types import SimpleNamespace
from unittest.mock import patch
import json
import pytest
from extraction import resolve, seconds
from analyzer import analyze_transcript
from downloader import download_section


def options(text, **overrides):
    args = dict(request=text, clips=None, min_duration=None, max_duration=None, quality=None, vertical=None)
    args.update(overrides)
    return resolve(SimpleNamespace(**args), {})


def test_requests():
    assert options("extract 10 shorts from this video") == (10, 15, 60, "blur", "1080p")
    assert options("2-5 mins clips from the video") == (5, 120, 300, "off", "1080p")
    assert options("3 2 to 5 minute clips in 4K") == (3, 120, 300, "off", "2160p")
    assert options("10 shorts in 720p", clips=2, vertical="auto", quality="best") == (2, 15, 60, "auto", "best")
    assert seconds("2.5m") == 150
    with pytest.raises(ValueError):
        options("5-2 minute clips")


def test_duration_before_ranking():
    with patch("analyzer._call_openrouter", return_value=json.dumps([
        dict(start_time="00:00", end_time="00:30", virality_score=99),
        dict(start_time="00:00", end_time="02:30", virality_score=75),
    ])) as call:
        clips = analyze_transcript("[00:00] Start\n[00:30] First\n[02:30] End", "title", "", "fake",
                                   min_clip_seconds=120, max_clip_seconds=300, max_clips=1,
                                   brief="pricing", enforce_duration=True)
    assert [c["end_time"] for c in clips] == ["02:30"]
    assert "pricing" in call.call_args.kwargs["messages"][0]["content"]


@pytest.mark.parametrize("q,limit", [("720p", "[height<=720]"), ("best", "")])
def test_formats(tmp_path, q, limit):
    path = tmp_path / "test.mp4"
    path.touch()
    with patch("downloader.subprocess.run") as run:
        run.return_value.returncode = 0
        download_section("url", 0, 30, str(path), quality=q)
    cmd = run.call_args.args[0]
    fmt = cmd[cmd.index("-f") + 1]
    assert fmt.count(limit) == 3 if limit else "height" not in fmt
