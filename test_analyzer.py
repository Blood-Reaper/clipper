"""
Tests for the chunked transcript analyzer.
Covers: parsing, chunking, deduplication, API error handling, and end-to-end flow.

Run:  python -m pytest test_analyzer.py -v
"""
import json
import os
import sys
import pytest
from unittest.mock import patch, MagicMock

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from analyzer import (
    estimate_tokens,
    parse_time,
    parse_transcript_lines,
    split_into_chunks,
    _deduplicate_clips,
    _parse_clips_json,
    _analyze_chunk,
    analyze_transcript,
    TranscriptLine,
    TranscriptChunk,
    InsufficientCreditsError,
    AI_CHUNK_MAX_TOKENS,
)


# ── Helpers ─────────────────────────────────────────────────────

def _make_transcript(n_lines: int, seconds_per_line: float = 2.0) -> str:
    """Generate a synthetic timestamped transcript with n_lines."""
    lines = []
    for i in range(n_lines):
        total_sec = i * seconds_per_line
        mins = int(total_sec // 60)
        secs = int(total_sec % 60)
        lines.append(f"[{mins:02d}:{secs:02d}] This is line number {i} of the transcript with some words.")
    return "\n".join(lines)


def _make_api_response(clips: list[dict], status_code: int = 200) -> MagicMock:
    """Create a mock requests.Response."""
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    if status_code == 200:
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": json.dumps(clips)}}]
        }
    else:
        mock_resp.text = json.dumps({"error": f"Error {status_code}"})
    return mock_resp


# ── 1. Token estimation ────────────────────────────────────────

class TestTokenEstimation:
    def test_empty_string(self):
        assert estimate_tokens("") == 0

    def test_short_string(self):
        tokens = estimate_tokens("hello world")
        assert 1 <= tokens <= 10

    def test_longer_string(self):
        text = "word " * 1000  # ~5000 chars
        tokens = estimate_tokens(text)
        assert 1000 < tokens < 2000


# ── 2. Time parsing ────────────────────────────────────────────

class TestParseTime:
    def test_mm_ss(self):
        assert parse_time("01:30") == 90.0

    def test_hh_mm_ss(self):
        assert parse_time("01:30:00") == 5400.0

    def test_zero(self):
        assert parse_time("00:00") == 0.0

    def test_large_minutes(self):
        assert parse_time("120:30") == 7230.0


# ── 3. Transcript parsing ──────────────────────────────────────

class TestTranscriptParsing:
    def test_normal_lines(self):
        transcript = "[00:00] Hello world\n[00:05] Second line\n[00:10] Third"
        lines = parse_transcript_lines(transcript)
        assert len(lines) == 3
        assert lines[0].seconds == 0.0
        assert lines[0].text == "Hello world"
        assert lines[2].seconds == 10.0

    def test_empty_transcript(self):
        lines = parse_transcript_lines("")
        assert lines == []

    def test_lines_without_timestamps(self):
        transcript = "[00:00] First line\nThis continues the first line\n[00:05] Second"
        lines = parse_transcript_lines(transcript)
        assert len(lines) == 2
        assert "continues" in lines[0].text

    def test_whitespace_only(self):
        lines = parse_transcript_lines("   \n\n   ")
        assert lines == []


# ── 4. Chunking ────────────────────────────────────────────────

class TestChunking:
    def test_small_transcript_single_chunk(self):
        transcript = _make_transcript(5)
        lines = parse_transcript_lines(transcript)
        chunks = split_into_chunks(lines, max_tokens=50000)
        assert len(chunks) == 1
        assert chunks[0].index == 0

    def test_large_transcript_multiple_chunks(self):
        transcript = _make_transcript(2000)  # ~2000 lines ≈ large transcript
        lines = parse_transcript_lines(transcript)
        chunks = split_into_chunks(lines, max_tokens=500, overlap_seconds=10)
        assert len(chunks) > 1
        # Every line should be covered
        all_covered_times = set()
        for chunk in chunks:
            for line in chunk.lines:
                all_covered_times.add(line.seconds)
        original_times = {l.seconds for l in lines}
        assert original_times == all_covered_times

    def test_chunk_overlap(self):
        transcript = _make_transcript(200, seconds_per_line=3.0)
        lines = parse_transcript_lines(transcript)
        chunks = split_into_chunks(lines, max_tokens=500, overlap_seconds=20)
        if len(chunks) >= 2:
            # Check that consecutive chunks share some time range
            c0_end = chunks[0].end_seconds
            c1_start = chunks[1].start_seconds
            assert c1_start < c0_end, "Chunks should overlap in time"

    def test_empty_lines(self):
        chunks = split_into_chunks([], max_tokens=5000)
        assert chunks == []

    def test_no_infinite_loop(self):
        """Ensure chunking terminates even with very low token limits."""
        transcript = _make_transcript(50)
        lines = parse_transcript_lines(transcript)
        # Very low limit — each line might be its own chunk
        chunks = split_into_chunks(lines, max_tokens=20, overlap_seconds=0)
        assert len(chunks) >= 1
        # Should produce at most len(lines) chunks
        assert len(chunks) <= len(lines)


# ── 5. JSON parsing ────────────────────────────────────────────

class TestJsonParsing:
    def test_raw_array(self):
        content = json.dumps([{"start_time": "01:00", "end_time": "01:30"}])
        result = _parse_clips_json(content)
        assert len(result) == 1

    def test_wrapped_in_object(self):
        content = json.dumps({"clips": [{"start_time": "01:00", "end_time": "01:30"}]})
        result = _parse_clips_json(content)
        assert len(result) == 1

    def test_markdown_fenced(self):
        content = '```json\n[{"start_time": "01:00", "end_time": "01:30"}]\n```'
        result = _parse_clips_json(content)
        assert len(result) == 1

    def test_empty_response(self):
        assert _parse_clips_json("") == []
        assert _parse_clips_json("   ") == []

    def test_malformed_json(self):
        result = _parse_clips_json("this is not json at all {{{")
        assert result == []

    def test_empty_array(self):
        result = _parse_clips_json("[]")
        assert result == []

    def test_various_wrapper_keys(self):
        for key in ("clips", "segments", "results", "data", "moments", "viral_moments"):
            content = json.dumps({key: [{"x": 1}]})
            result = _parse_clips_json(content)
            assert len(result) == 1, f"Failed for key: {key}"


# ── 6. Deduplication ───────────────────────────────────────────

class TestDeduplication:
    def test_no_duplicates(self):
        clips = [
            {"start_time": "00:10", "end_time": "00:30", "virality_score": 80},
            {"start_time": "02:00", "end_time": "02:30", "virality_score": 70},
        ]
        result = _deduplicate_clips(clips)
        assert len(result) == 2

    def test_overlapping_keeps_highest_score(self):
        clips = [
            {"start_time": "00:10", "end_time": "00:40", "virality_score": 60},
            {"start_time": "00:15", "end_time": "00:45", "virality_score": 90},
        ]
        result = _deduplicate_clips(clips)
        assert len(result) == 1
        assert result[0]["virality_score"] == 90

    def test_empty_list(self):
        assert _deduplicate_clips([]) == []

    def test_adjacent_non_overlapping(self):
        clips = [
            {"start_time": "00:00", "end_time": "00:30", "virality_score": 80},
            {"start_time": "00:31", "end_time": "01:00", "virality_score": 70},
        ]
        result = _deduplicate_clips(clips)
        assert len(result) == 2

    def test_three_way_overlap(self):
        clips = [
            {"start_time": "01:00", "end_time": "01:30", "virality_score": 50},
            {"start_time": "01:10", "end_time": "01:40", "virality_score": 90},
            {"start_time": "01:20", "end_time": "01:50", "virality_score": 70},
        ]
        result = _deduplicate_clips(clips)
        # Highest scored (90) kept; then 70 overlaps with it, so dropped; 50 overlaps too
        assert len(result) == 1
        assert result[0]["virality_score"] == 90


# ── 7. API error handling ──────────────────────────────────────

class TestAPIErrorHandling:
    @patch("analyzer.requests.post")
    def test_402_raises_insufficient_credits(self, mock_post):
        mock_post.return_value = _make_api_response([], status_code=402)
        chunk = TranscriptChunk(
            index=0,
            lines=[TranscriptLine("00:00", 0, "Hello")],
            start_seconds=0, end_seconds=5, estimated_tokens=10,
        )
        with pytest.raises(InsufficientCreditsError):
            _analyze_chunk(
                chunk, "Test", "fake-key", "test-model",
                min_clip_seconds=15, max_clip_seconds=60,
            )

    @patch("analyzer.requests.post")
    def test_429_retries_then_fails(self, mock_post):
        mock_post.return_value = _make_api_response([], status_code=429)
        chunk = TranscriptChunk(
            index=0,
            lines=[TranscriptLine("00:00", 0, "Hello")],
            start_seconds=0, end_seconds=5, estimated_tokens=10,
        )
        # With AI_MAX_RETRIES=3, this should retry and eventually fail
        with patch("analyzer.AI_MAX_RETRIES", 1), patch("analyzer.time.sleep"):
            result = _analyze_chunk(
                chunk, "Test", "fake-key", "test-model",
                min_clip_seconds=15, max_clip_seconds=60,
            )
            assert result.status == "error"
            assert "429" in result.error_message or "Rate" in result.error_message

    @patch("analyzer.requests.post")
    def test_200_success(self, mock_post):
        clips_data = [
            {"start_time": "00:10", "end_time": "00:30", "title": "Test",
             "hook": "Hook", "virality_score": 80, "description": "Desc",
             "emotional_impact": "humor", "moment_category": "quote",
             "reasoning": "Funny", "suggested_caption": "Cap",
             "hashtags": ["#test"]},
        ]
        mock_post.return_value = _make_api_response(clips_data)
        chunk = TranscriptChunk(
            index=0,
            lines=[TranscriptLine("00:00", 0, "Hello"), TranscriptLine("00:30", 30, "World")],
            start_seconds=0, end_seconds=30, estimated_tokens=20,
        )
        result = _analyze_chunk(
            chunk, "Test", "fake-key", "test-model",
            min_clip_seconds=15, max_clip_seconds=60,
        )
        assert result.status == "success"
        assert len(result.clips) == 1

    @patch("analyzer.requests.post")
    def test_malformed_response(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "not json at all!!!"}}]
        }
        mock_post.return_value = mock_resp
        chunk = TranscriptChunk(
            index=0,
            lines=[TranscriptLine("00:00", 0, "Hello")],
            start_seconds=0, end_seconds=5, estimated_tokens=10,
        )
        result = _analyze_chunk(
            chunk, "Test", "fake-key", "test-model",
            min_clip_seconds=15, max_clip_seconds=60,
        )
        assert result.status == "empty"
        assert len(result.clips) == 0


# ── 8. End-to-end analyze_transcript ───────────────────────────

class TestAnalyzeTranscript:
    @patch("analyzer.requests.post")
    def test_short_transcript(self, mock_post):
        """Short transcript should use single-shot analysis."""
        clips_data = [
            {"start_time": "00:05", "end_time": "00:20", "title": "Hook",
             "hook": "Wow", "virality_score": 85, "description": "Great",
             "emotional_impact": "humor", "moment_category": "quote",
             "reasoning": "Fun", "suggested_caption": "Cap", "hashtags": []},
        ]
        mock_post.return_value = _make_api_response(clips_data)

        transcript = _make_transcript(10)
        result = analyze_transcript(
            transcript=transcript,
            video_title="Test Video",
            video_description="A test",
            api_key="fake-key",
            model="test-model",
            max_clips=5,
        )
        assert len(result) >= 1
        assert mock_post.call_count == 1  # Single request

    @patch("analyzer.requests.post")
    def test_long_transcript_uses_chunks(self, mock_post):
        """Long transcript should be split into multiple chunks."""
        clips_data = [
            {"start_time": "01:00", "end_time": "01:30", "title": "Moment",
             "hook": "Hook", "virality_score": 80, "description": "D",
             "emotional_impact": "shock", "moment_category": "reveal",
             "reasoning": "R", "suggested_caption": "C", "hashtags": []},
        ]
        mock_post.return_value = _make_api_response(clips_data)

        # Generate a very long transcript (~100K+ tokens)
        transcript = _make_transcript(15000)
        result = analyze_transcript(
            transcript=transcript,
            video_title="Long Video",
            video_description="Long",
            api_key="fake-key",
            model="test-model",
            max_clips=5,
        )
        # Should have made multiple API calls (chunks + possibly aggregation)
        assert mock_post.call_count > 1

    def test_empty_transcript(self):
        with pytest.raises(ValueError, match="empty"):
            analyze_transcript(
                transcript="",
                video_title="T",
                video_description="D",
                api_key="k",
            )

    def test_no_timestamps(self):
        with pytest.raises(ValueError, match="no parseable"):
            analyze_transcript(
                transcript="just some text without any timestamps at all",
                video_title="T",
                video_description="D",
                api_key="k",
            )

    @patch("analyzer.requests.post")
    def test_402_on_first_chunk_no_prior_results(self, mock_post):
        """402 on first chunk with no results should raise."""
        mock_post.return_value = _make_api_response([], status_code=402)
        transcript = _make_transcript(10)
        with pytest.raises(InsufficientCreditsError):
            analyze_transcript(
                transcript=transcript,
                video_title="T",
                video_description="D",
                api_key="k",
            )

    @patch("analyzer.requests.post")
    def test_partial_failure(self, mock_post):
        """If some chunks fail but others succeed, return partial results."""
        call_count = [0]
        def side_effect(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] % 2 == 0:
                # Every other call fails with 500
                return _make_api_response([], status_code=500)
            clips_data = [
                {"start_time": "01:00", "end_time": "01:30", "title": "Good",
                 "hook": "H", "virality_score": 80, "description": "D",
                 "emotional_impact": "humor", "moment_category": "quote",
                 "reasoning": "R", "suggested_caption": "C", "hashtags": []},
            ]
            return _make_api_response(clips_data)

        mock_post.side_effect = side_effect

        # Long enough transcript to produce multiple chunks
        transcript = _make_transcript(5000)
        with patch("analyzer.AI_MAX_RETRIES", 0), patch("analyzer.time.sleep"):
            result = analyze_transcript(
                transcript=transcript,
                video_title="T",
                video_description="D",
                api_key="k",
                max_clips=5,
            )
        # Should still return results from successful chunks
        assert len(result) >= 1

    @patch("analyzer.requests.post")
    def test_progress_callback(self, mock_post):
        """Progress callback should be called for each chunk."""
        clips_data = [
            {"start_time": "00:05", "end_time": "00:20", "title": "X",
             "hook": "H", "virality_score": 80, "description": "D",
             "emotional_impact": "humor", "moment_category": "quote",
             "reasoning": "R", "suggested_caption": "C", "hashtags": []},
        ]
        mock_post.return_value = _make_api_response(clips_data)

        callback_calls = []
        def callback(completed, total, message):
            callback_calls.append((completed, total, message))

        transcript = _make_transcript(10)
        analyze_transcript(
            transcript=transcript,
            video_title="T",
            video_description="D",
            api_key="k",
            progress_callback=callback,
        )
        assert len(callback_calls) >= 1

    @patch("analyzer.requests.post")
    def test_duplicate_across_chunks_deduplicated(self, mock_post):
        """Overlapping clips from different chunks should be deduplicated."""
        clips_data = [
            {"start_time": "01:00", "end_time": "01:30", "title": "Same Moment",
             "hook": "H", "virality_score": 85, "description": "D",
             "emotional_impact": "humor", "moment_category": "quote",
             "reasoning": "R", "suggested_caption": "C", "hashtags": []},
        ]
        # Every chunk returns the same clip (simulating overlap detection)
        mock_post.return_value = _make_api_response(clips_data)

        transcript = _make_transcript(5000)
        result = analyze_transcript(
            transcript=transcript,
            video_title="T",
            video_description="D",
            api_key="k",
            max_clips=5,
        )
        # Should be deduplicated to just 1
        same_time_clips = [
            c for c in result if c.get("start_time") == "01:00"
        ]
        assert len(same_time_clips) <= 1


# ── 9. Timestamp validation ────────────────────────────────────

class TestTimestampValidation:
    @patch("analyzer.requests.post")
    def test_invalid_timestamps_filtered(self, mock_post):
        """Clips with end <= start should be filtered out."""
        clips_data = [
            {"start_time": "01:30", "end_time": "01:00", "title": "Bad",
             "hook": "H", "virality_score": 80, "description": "D",
             "emotional_impact": "humor", "moment_category": "quote",
             "reasoning": "R", "suggested_caption": "C", "hashtags": []},
            {"start_time": "02:00", "end_time": "02:30", "title": "Good",
             "hook": "H", "virality_score": 70, "description": "D",
             "emotional_impact": "humor", "moment_category": "quote",
             "reasoning": "R", "suggested_caption": "C", "hashtags": []},
        ]
        mock_post.return_value = _make_api_response(clips_data)

        transcript = _make_transcript(10)
        chunk = TranscriptChunk(
            index=0,
            lines=parse_transcript_lines(transcript),
            start_seconds=0, end_seconds=18, estimated_tokens=100,
        )
        result = _analyze_chunk(
            chunk, "Test", "fake-key", "test-model",
            min_clip_seconds=15, max_clip_seconds=60,
        )
        assert len(result.clips) == 1
        assert result.clips[0]["title"] == "Good"


# ── 10. Configuration ──────────────────────────────────────────

class TestConfiguration:
    def test_env_overrides(self):
        """Environment variables should override defaults."""
        with patch.dict(os.environ, {"AI_CHUNK_MAX_TOKENS": "3000"}):
            # Re-import to pick up new env
            import importlib
            import analyzer
            importlib.reload(analyzer)
            assert analyzer.AI_CHUNK_MAX_TOKENS == 3000
            # Restore
            importlib.reload(analyzer)
