"""Regression tests for bugs fixed in the review pass."""
from unittest.mock import patch

import analyzer
from analyzer import (
    TranscriptChunk, _analyze_chunk, _deduplicate_clips,
    clamp_clips_to_duration, format_time, parse_transcript_lines,
)
import downloader
import cutter


def _clip(start, end, score=50, title="t"):
    return {"start_time": start, "end_time": end, "virality_score": score, "title": title}


def test_dedupe_handles_string_and_null_scores():
    clips = [_clip("00:10", "00:40", "85"), _clip("05:00", "05:30", None), _clip("09:00", "09:30", 70)]
    out = _deduplicate_clips(clips)  # used to raise TypeError (str vs int compare)
    assert out[0]["virality_score"] == "85"
    assert len(out) == 3


def test_clamp_drops_and_trims_to_video_duration():
    clips = [_clip("00:10", "00:40"), _clip("01:50", "02:20"), _clip("05:00", "05:30")]
    out = clamp_clips_to_duration(clips, 120)
    assert [c["start_time"] for c in out] == ["00:10", "01:50"]
    assert out[1]["end_time"] == "02:00"
    assert clamp_clips_to_duration(clips, 0) == clips  # unknown duration → no-op


def test_format_time():
    assert format_time(65) == "01:05"
    assert format_time(3725) == "1:02:05"


def test_chunk_rejects_out_of_range_clip():
    lines = parse_transcript_lines("\n".join(f"[00:{i:02d}] word {i}" for i in range(0, 20)))
    chunk = TranscriptChunk(0, lines, 0, 19, 100)
    resp = {"choices": [{"message": {"content": '{"clips": [' +
            '{"start_time": "00:02", "end_time": "00:15", "title": "ok"},' +
            '{"start_time": "40:00", "end_time": "40:30", "title": "hallucinated"}]}'}}]}
    with patch("analyzer.requests.post") as post:
        post.return_value.status_code = 200
        post.return_value.json.return_value = resp
        res = _analyze_chunk(chunk, "T", "k", "m", 15, 60)
    assert [c["title"] for c in res.clips] == ["ok"]


def test_vtt_rolling_captions_deduplicated(tmp_path):
    vtt = tmp_path / "a.vtt"
    vtt.write_text(
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nhello world\n\n"
        "00:00:02.000 --> 00:00:03.000\nhello world\n\n"
        "00:00:03.000 --> 00:00:04.000\nnext line\n", encoding="utf-8")
    out = downloader._parse_vtt_subs(str(vtt)).splitlines()
    assert out == ["[00:01] hello world", "[00:03] next line"]


def test_add_to_path_uses_os_pathsep(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    downloader._add_to_path("/opt/x")
    downloader._add_to_path("/opt/x")  # idempotent
    import os
    assert os.environ["PATH"].split(os.pathsep) == ["/opt/x", "/usr/bin"]


def test_download_escapes_percent_in_output_template(tmp_path):
    out = tmp_path / "100% real.mp4"
    captured = {}

    def fake_run(cmd, **kw):
        captured["cmd"] = cmd
        out.write_bytes(b"x")
        class R: returncode = 0; stderr = ""
        return R()

    with patch("downloader.subprocess.run", fake_run), patch("downloader.get_ffmpeg_path", return_value="ffmpeg"):
        downloader.download_section("u", 5, 20, str(out))
    assert captured["cmd"][captured["cmd"].index("-o") + 1].endswith("100%% real.mp4")


def test_cutter_numbers_clips_from_start_index(tmp_path):
    seen = []
    def fake_dl(url, start_seconds, end_seconds, output_path, padding):
        seen.append(output_path); return output_path
    with patch("cutter.download_section", fake_dl):
        cutter.download_clips("u", [_clip("00:10", "00:30", title=None)], str(tmp_path), "V", start_index=3)
    assert "_clip3_clip_3" in seen[0]


# ── Heatmap ("Most replayed") tests ─────────────────────────────

from analyzer import (
    find_hot_windows, heat_at, build_hot_chunks, analyze_transcript, split_into_chunks,
)


def _heatmap(duration, hot_idx, n=100):
    seg = duration / n
    return [{"start_time": i * seg, "end_time": (i + 1) * seg, "value": 1.0 if i in hot_idx else 0.1}
            for i in range(n)]


def _long_transcript(hours):
    # one line every 10s, ~12 words each — roughly realistic speech density
    out = []
    for t in range(0, int(hours * 3600), 10):
        out.append(f"[{t // 60:02d}:{t % 60:02d}] " + "word " * 12)
    return "\n".join(out)


def test_hot_windows_pick_peak_and_merge_adjacent():
    hm = _heatmap(86400, hot_idx={40, 41, 70})
    wins = find_hot_windows(hm, max_clips=1, context_seconds=60)
    # top-k with k=6 includes the 3 hot segments; 40+41 touch → merged
    starts = [round(a) for a, _ in wins]
    assert any(abs(a - (40 * 864 - 60)) < 2 for a, _ in wins)
    assert len([w for w in wins if w[0] < 41 * 864 < w[1]]) == 1  # one merged window covers 40-41
    assert any(w[0] < 70 * 864 < w[1] for w in wins)


def test_heat_at_weights_by_overlap():
    hm = [{"start_time": 0, "end_time": 10, "value": 1.0}, {"start_time": 10, "end_time": 20, "value": 0.5}]
    assert heat_at(hm, 0, 10) == 1.0
    assert abs(heat_at(hm, 5, 15) - 0.75) < 1e-9
    assert heat_at(hm, 100, 110) == 0.0
    assert heat_at([], 0, 10) == 0.0


def test_24h_stream_only_analyses_hot_regions():
    lines = parse_transcript_lines(_long_transcript(24))
    full_chunks = split_into_chunks(lines)
    hm = _heatmap(24 * 3600, hot_idx={33, 67})
    hot = build_hot_chunks(lines, find_hot_windows(hm, max_clips=2))
    assert len(full_chunks) > 30
    assert 0 < len(hot) < len(full_chunks) / 3      # big cost saving
    assert [c.index for c in hot] == list(range(len(hot)))


def test_end_to_end_24h_most_viewed_moment_wins():
    """The clip inside the hottest region must outrank an equally-AI-scored cold one."""
    transcript = _long_transcript(24)
    hot_start = 67 * 864 + 100          # inside segment 67 (the hot one)
    cold_start = 10 * 864 + 100         # inside a cold segment
    hm = _heatmap(24 * 3600, hot_idx={67})
    hm[10]["value"] = 0.6              # warm: analysed, but less replayed than segment 67

    def fake_chunk(chunk, *a, **kw):
        clips = []
        for s in (hot_start, cold_start):
            if chunk.start_seconds <= s <= chunk.end_seconds:
                clips.append({"start_time": format_time(s), "end_time": format_time(s + 30),
                              "title": "hot" if s == hot_start else "cold", "virality_score": 80})
        return analyzer.ChunkResult(chunk.index, clips, "success" if clips else "empty")

    with patch("analyzer._analyze_chunk", fake_chunk), patch("analyzer._call_openrouter") as api:
        res = analyze_transcript(transcript, "T", "", "k", max_clips=2, heatmap=hm)
        api.assert_not_called()          # AI re-rank skipped when heat data is present
    titles = [c["title"] for c in res]
    assert titles == ["hot", "cold"]     # both analysed; heat decides the order
    assert res[0]["virality_score"] > res[1]["virality_score"]
    assert res[0]["heat_score"] > 90 and res[0]["ai_score"] == 80


# ── OpenRouter null content & model rotation + 403 fallback ─────

def test_null_content_does_not_raise_typeerror_and_rotates():
    """Reasoning models returning content=None must not crash on len(None) and should rotate."""
    calls = []

    def fake_post(url, headers=None, json=None, timeout=None):
        calls.append(json["model"])
        class Resp:
            pass
        r = Resp()
        r.status_code = 200
        if len(calls) == 1:
            r.json = lambda: {"choices": [{"message": {"content": None, "reasoning": "thinking..."}}]}
        else:
            r.json = lambda: {"choices": [{"message": {"content": '{"clips": []}'}}]}
        return r

    with patch("analyzer.requests.post", fake_post), patch("analyzer.time.sleep"):
        out = analyzer._call_openrouter(
            [{"role": "user", "content": "hi"}],
            api_key="k",
            model=["m1:free", "m2:free"],
        )
    assert out == '{"clips": []}'
    assert calls == ["m1:free", "m2:free"]


def test_multi_model_rotates_on_404_429_and_paid_402():
    """Model list rotates past 402 (paid), 404, and 429 until a free model succeeds."""
    responses = [
        (402, "no credits"),
        (404, "model retired"),
        (429, "rate limited"),
        (200, '{"clips": []}'),
    ]
    seen_models = []

    def fake_post(url, headers=None, json=None, timeout=None):
        seen_models.append(json["model"])
        code, body = responses.pop(0)
        class Resp:
            status_code = code
            text = body
            def json(self):
                return {"choices": [{"message": {"content": body}}]}
        return Resp()

    with patch("analyzer.requests.post", fake_post), patch("analyzer.time.sleep"):
        out = analyzer._call_openrouter(
            [{"role": "user", "content": "hi"}],
            api_key="k",
            model="paid/model,retired:free,busy:free,good:free",
        )
    assert out == '{"clips": []}'
    assert seen_models == ["paid/model", "retired:free", "busy:free", "good:free"]


def test_download_section_retries_with_fallback_client_on_403(tmp_path):
    out = tmp_path / "clip.mp4"
    cmds = []

    def fake_run(cmd, **kw):
        cmds.append(cmd)
        class R:
            pass
        r = R()
        if len(cmds) == 1:
            r.returncode = 1
            r.stderr = "Server returned 403 Forbidden (access denied)"
        else:
            out.write_bytes(b"mp4")
            r.returncode = 0
            r.stderr = ""
        return r

    with patch("downloader.subprocess.run", fake_run), patch("downloader.get_ffmpeg_path", return_value="ffmpeg"):
        res = downloader.download_section("u", 5, 20, str(out))
    assert res == str(out)
    assert len(cmds) == 2
    assert "--extractor-args" in cmds[1]
