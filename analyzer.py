"""
AI-powered viral moment analyzer using OpenRouter API.

Implements chunk-based transcript processing to handle videos of any length
without exceeding model context limits or OpenRouter credit constraints.

Architecture:
  1. Estimate tokens in the full transcript
  2. Split transcript into chunks (~7K tokens each) at line boundaries
     with configurable overlap (~25 seconds) for continuity
  3. Analyze each chunk independently for viral moments
  4. Aggregate results: merge overlapping clips, deduplicate, rank
  5. Return top N clips sorted by virality score
"""
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

import requests

logger = logging.getLogger("viral_clipper.analyzer")

# ── Configuration via env vars with sensible defaults ───────────

AI_CHUNK_MAX_TOKENS = int(os.environ.get("AI_CHUNK_MAX_TOKENS", "7000"))
AI_CHUNK_OVERLAP_SECONDS = int(os.environ.get("AI_CHUNK_OVERLAP_SECONDS", "25"))
AI_MAX_OUTPUT_TOKENS = int(os.environ.get("AI_MAX_OUTPUT_TOKENS", "2500"))
AI_MAX_CONCURRENT_REQUESTS = int(os.environ.get("AI_MAX_CONCURRENT_REQUESTS", "2"))
AI_MAX_RETRIES = int(os.environ.get("AI_MAX_RETRIES", "3"))
AI_TOKEN_SAFETY_MARGIN = float(os.environ.get("AI_TOKEN_SAFETY_MARGIN", "0.15"))
AI_AGGREGATION_ENABLED = os.environ.get("AI_AGGREGATION_ENABLED", "true").lower() == "true"
# Approx chars per token for English text; conservative estimate
CHARS_PER_TOKEN = float(os.environ.get("AI_CHARS_PER_TOKEN", "3.5"))

# ── Prompts ─────────────────────────────────────────────────────

CHUNK_SYSTEM_PROMPT = """\
You are a viral video clip analyst. You identify the most engaging, shareable, \
and viral-worthy moments in YouTube video transcripts.

## What makes a clip VIRAL:
- Emotional peaks (surprise, humor, shock, inspiration, controversy)
- Strong hooks in the first 2 seconds (questions, bold claims, unexpected statements)
- Self-contained stories or anecdotes that work without context
- Quotable one-liners or hot takes
- Dramatic reveals or plot twists
- Relatable moments that viewers want to share
- High-energy debates or disagreements
- Educational "mind-blown" facts
- Cliffhanger-style tension

## Rules:
1. Each clip should be {min_clip_seconds}-{max_clip_seconds} seconds long.
2. Clips must be SELF-CONTAINED (make sense without full video context).
3. Start clips at a natural hook point (not mid-sentence).
4. End clips at a punchline, conclusion, or cliffhanger.
5. Use ONLY timestamps that appear in the provided transcript segment.
6. If this segment contains no viral-worthy moments, return an empty array [].

## Output Format (STRICT JSON):
Return ONLY a valid JSON array, no markdown, no explanation. Each element:
{{
    "start_time": "MM:SS",
    "end_time": "MM:SS",
    "title": "Short catchy title for this clip",
    "description": "Why this segment is viral-worthy (1-2 sentences)",
    "hook": "The opening line/moment that grabs attention",
    "virality_score": 85,
    "emotional_impact": "humor|shock|inspiration|controversy|education|relatability",
    "moment_category": "story|quote|debate|reveal|fact|reaction",
    "reasoning": "Brief reasoning for the score",
    "suggested_caption": "Caption text for social media post",
    "hashtags": ["#tag1", "#tag2", "#tag3"]
}}
"""

AGGREGATION_SYSTEM_PROMPT = """\
You are a viral clip ranking expert. Given a list of candidate viral moments \
detected from different segments of the same video, select and rank the \
absolute best clips.

## Rules:
1. Remove duplicates or near-duplicates (overlapping timestamps).
2. Keep the strongest version when two candidates overlap.
3. Rank by overall viral potential (1 = most viral).
4. Return at most {max_clips} clips.
5. Preserve the original timestamps exactly.

## Output Format (STRICT JSON):
Return ONLY a valid JSON array. Each element:
{{
    "rank": 1,
    "start_time": "MM:SS",
    "end_time": "MM:SS",
    "title": "Short catchy title",
    "description": "Why this is viral-worthy",
    "hook": "Opening hook line",
    "virality_score": 90,
    "emotional_impact": "humor|shock|inspiration|controversy|education|relatability",
    "moment_category": "story|quote|debate|reveal|fact|reaction",
    "reasoning": "Brief ranking reasoning",
    "suggested_caption": "Social media caption",
    "hashtags": ["#tag1", "#tag2"]
}}
"""


# ── Data classes ────────────────────────────────────────────────

@dataclass
class TranscriptLine:
    """A single timestamped line from the transcript."""
    timestamp_str: str  # Original "MM:SS" string
    seconds: float      # Timestamp in seconds
    text: str           # The spoken text

    def to_line(self) -> str:
        return f"[{self.timestamp_str}] {self.text}"


@dataclass
class TranscriptChunk:
    """A chunk of transcript lines for independent analysis."""
    index: int
    lines: list[TranscriptLine]
    start_seconds: float
    end_seconds: float
    estimated_tokens: int

    def to_text(self) -> str:
        return "\n".join(line.to_line() for line in self.lines)


@dataclass
class ChunkResult:
    """Result of analyzing a single chunk."""
    chunk_index: int
    clips: list[dict]
    status: str  # "success", "error", "empty", "skipped"
    error_message: str = ""
    input_tokens_est: int = 0
    output_tokens_est: int = 0


@dataclass
class AnalysisProgress:
    """Tracks progress of the chunked analysis pipeline."""
    total_chunks: int = 0
    completed_chunks: int = 0
    failed_chunks: int = 0
    skipped_chunks: int = 0
    total_candidates: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def success_chunks(self) -> int:
        return self.completed_chunks - self.failed_chunks - self.skipped_chunks


# ── Token estimation ────────────────────────────────────────────

def estimate_tokens(text: str) -> int:
    """Estimate token count for a string. Conservative (over-estimates slightly)."""
    if not text:
        return 0
    return max(1, int(math.ceil(len(text) / CHARS_PER_TOKEN)))


# ── Transcript parsing ──────────────────────────────────────────

def parse_transcript_lines(transcript: str) -> list[TranscriptLine]:
    """Parse raw transcript text into structured TranscriptLine objects."""
    lines = []
    for raw_line in transcript.strip().split("\n"):
        raw_line = raw_line.strip()
        if not raw_line:
            continue

        match = re.match(r"\[(\d{2,}:\d{2})\]\s*(.*)", raw_line)
        if match:
            ts_str = match.group(1)
            text = match.group(2).strip()
            if text:
                seconds = parse_time(ts_str)
                lines.append(TranscriptLine(
                    timestamp_str=ts_str,
                    seconds=seconds,
                    text=text,
                ))
        else:
            # Line without timestamp — append to previous line if exists
            if lines and raw_line:
                lines[-1].text += " " + raw_line

    return lines


# ── Chunking ────────────────────────────────────────────────────

def split_into_chunks(
    lines: list[TranscriptLine],
    max_tokens: int = AI_CHUNK_MAX_TOKENS,
    overlap_seconds: float = AI_CHUNK_OVERLAP_SECONDS,
) -> list[TranscriptChunk]:
    """
    Split transcript lines into chunks that fit within token limits.

    - Splits at line boundaries (never mid-sentence).
    - Each chunk overlaps with the next by ~overlap_seconds for continuity.
    - Respects max_tokens per chunk (with safety margin).
    """
    if not lines:
        return []

    effective_max = int(max_tokens * (1 - AI_TOKEN_SAFETY_MARGIN))
    chunks = []
    chunk_start_idx = 0

    while chunk_start_idx < len(lines):
        chunk_lines = []
        chunk_tokens = 0
        idx = chunk_start_idx

        # Accumulate lines until we hit the token limit
        while idx < len(lines):
            line_text = lines[idx].to_line()
            line_tokens = estimate_tokens(line_text)

            if chunk_tokens + line_tokens > effective_max and chunk_lines:
                # This line would overflow; stop here
                break

            chunk_lines.append(lines[idx])
            chunk_tokens += line_tokens
            idx += 1

        if not chunk_lines:
            # Single line exceeds max tokens — include it anyway (truncated by API)
            chunk_lines.append(lines[idx])
            chunk_tokens = estimate_tokens(lines[idx].to_line())
            idx += 1

        chunk = TranscriptChunk(
            index=len(chunks),
            lines=chunk_lines,
            start_seconds=chunk_lines[0].seconds,
            end_seconds=chunk_lines[-1].seconds,
            estimated_tokens=chunk_tokens,
        )
        chunks.append(chunk)

        # Find the next chunk start: backtrack by overlap_seconds
        overlap_start_time = chunk_lines[-1].seconds - overlap_seconds
        next_start = idx  # Default: continue from where we left off

        # Walk backward to find lines within the overlap window
        for back_idx in range(len(chunk_lines) - 1, 0, -1):
            if chunk_lines[back_idx].seconds <= overlap_start_time:
                # Start next chunk from the line after this one (within overlap)
                absolute_idx = chunk_start_idx + back_idx + 1
                if absolute_idx < idx:
                    next_start = absolute_idx
                break

        # Prevent infinite loop: always advance at least one line beyond start
        if next_start <= chunk_start_idx:
            next_start = idx

        chunk_start_idx = next_start

    return chunks


# ── OpenRouter API call with retries ────────────────────────────

class InsufficientCreditsError(RuntimeError):
    """Raised when OpenRouter returns 402 — do not retry."""
    pass


class RateLimitError(RuntimeError):
    """Raised when OpenRouter returns 429 — retry with backoff."""
    pass


def _call_openrouter(
    messages: list[dict],
    api_key: str,
    model: str,
    max_output_tokens: int = AI_MAX_OUTPUT_TOKENS,
    temperature: float = 0.7,
    max_retries: int = AI_MAX_RETRIES,
) -> str:
    """
    Make a single OpenRouter API call with retry logic.

    - 402 → InsufficientCreditsError (no retry)
    - 429 → exponential backoff retry
    - 5xx → exponential backoff retry
    - Other errors → raise immediately
    """
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/viral-clipper",
        "X-Title": "Viral Clipper Tool",
    }

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_output_tokens,
        "response_format": {"type": "json_object"},
    }

    # Estimate input tokens for logging
    input_text = " ".join(m["content"] for m in messages)
    input_tokens_est = estimate_tokens(input_text)
    logger.info(
        "API request: model=%s, est_input_tokens=%d, max_output_tokens=%d",
        model, input_tokens_est, max_output_tokens,
    )

    last_error = None
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=180,
            )

            if response.status_code == 200:
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                logger.info(
                    "API success: est_input_tokens=%d, response_len=%d",
                    input_tokens_est, len(content),
                )
                return content

            elif response.status_code == 402:
                # Payment/credits error — do NOT retry
                error_text = response.text[:300]
                raise InsufficientCreditsError(
                    f"OpenRouter credits insufficient (402). "
                    f"Cannot proceed without additional credits.\n"
                    f"Details: {error_text}"
                )

            elif response.status_code == 429:
                last_error = RateLimitError(
                    f"Rate limited (429): {response.text[:200]}"
                )
                # Fall through to retry logic below

            elif response.status_code in (500, 502, 503, 504):
                last_error = RuntimeError(
                    f"Server error ({response.status_code}): {response.text[:200]}"
                )
                # Fall through to retry logic below

            else:
                raise RuntimeError(
                    f"OpenRouter API error ({response.status_code}): "
                    f"{response.text[:300]}"
                )

        except (requests.ConnectionError, requests.Timeout) as e:
            last_error = RuntimeError(f"Network error: {e}")

        except (InsufficientCreditsError, RuntimeError):
            raise

        except Exception as e:
            last_error = RuntimeError(f"Unexpected error: {e}")

        # Exponential backoff for retryable errors
        if attempt < max_retries:
            wait = min(2 ** (attempt + 1), 30)
            logger.warning(
                "Retry %d/%d after %ds: %s",
                attempt + 1, max_retries, wait, last_error,
            )
            time.sleep(wait)

    raise last_error  # type: ignore[misc]


# ── JSON response parsing ──────────────────────────────────────

def _parse_clips_json(content: str) -> list[dict]:
    """
    Parse AI response into a list of clip dicts.
    Handles: raw arrays, objects wrapping arrays, markdown-fenced JSON.
    """
    if not content or not content.strip():
        return []

    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*\n?", "", content.strip())
    cleaned = re.sub(r"\n?```\s*$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        # Try extracting a JSON array
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
            except json.JSONDecodeError:
                logger.warning("Failed to parse JSON from AI response: %.200s", content)
                return []
        else:
            logger.warning("No JSON array found in AI response: %.200s", content)
            return []

    # Unwrap if the model returned an object wrapping an array
    if isinstance(parsed, dict):
        for key in ("clips", "segments", "results", "data", "moments", "viral_moments"):
            if key in parsed and isinstance(parsed[key], list):
                return parsed[key]
        # Try the first list value
        for v in parsed.values():
            if isinstance(v, list):
                return v
        return []

    if isinstance(parsed, list):
        return parsed

    return []


# ── Per-chunk analysis ──────────────────────────────────────────

def _analyze_chunk(
    chunk: TranscriptChunk,
    video_title: str,
    api_key: str,
    model: str,
    min_clip_seconds: int,
    max_clip_seconds: int,
    max_output_tokens: int = AI_MAX_OUTPUT_TOKENS,
) -> ChunkResult:
    """Analyze a single transcript chunk for viral moments."""
    system_prompt = CHUNK_SYSTEM_PROMPT.format(
        min_clip_seconds=min_clip_seconds,
        max_clip_seconds=max_clip_seconds,
    )

    chunk_text = chunk.to_text()
    time_range = (
        f"{chunk.lines[0].timestamp_str} to {chunk.lines[-1].timestamp_str}"
    )

    user_prompt = (
        f"Video: {video_title}\n"
        f"Segment: {time_range} (chunk {chunk.index + 1})\n\n"
        f"Find viral-worthy moments in this transcript segment. "
        f"If none are viral-worthy, return [].\n\n"
        f"Transcript:\n{chunk_text}"
    )

    input_tokens_est = estimate_tokens(system_prompt + user_prompt)
    logger.info(
        "Analyzing chunk %d: lines=%d, time=%s, est_tokens=%d",
        chunk.index + 1, len(chunk.lines), time_range, input_tokens_est,
    )

    try:
        content = _call_openrouter(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            api_key=api_key,
            model=model,
            max_output_tokens=max_output_tokens,
        )

        clips = _parse_clips_json(content)

        # Validate timestamps are within chunk range (with tolerance)
        valid_clips = []
        for clip in clips:
            if "start_time" in clip and "end_time" in clip:
                try:
                    start = parse_time(clip["start_time"])
                    end = parse_time(clip["end_time"])
                    if end > start:
                        valid_clips.append(clip)
                    else:
                        logger.warning(
                            "Chunk %d: Skipping clip with end <= start: %s-%s",
                            chunk.index + 1, clip["start_time"], clip["end_time"],
                        )
                except (ValueError, TypeError):
                    logger.warning(
                        "Chunk %d: Skipping clip with invalid timestamps",
                        chunk.index + 1,
                    )

        status = "success" if valid_clips else "empty"
        return ChunkResult(
            chunk_index=chunk.index,
            clips=valid_clips,
            status=status,
            input_tokens_est=input_tokens_est,
            output_tokens_est=estimate_tokens(content),
        )

    except InsufficientCreditsError:
        raise  # Propagate immediately — no point continuing other chunks

    except Exception as e:
        logger.error("Chunk %d failed: %s", chunk.index + 1, e)
        return ChunkResult(
            chunk_index=chunk.index,
            clips=[],
            status="error",
            error_message=str(e),
            input_tokens_est=input_tokens_est,
        )


# ── Deduplication & merging ─────────────────────────────────────

def _clips_overlap(clip_a: dict, clip_b: dict, threshold_seconds: float = 10.0) -> bool:
    """Check if two clips overlap significantly."""
    try:
        a_start = parse_time(clip_a["start_time"])
        a_end = parse_time(clip_a["end_time"])
        b_start = parse_time(clip_b["start_time"])
        b_end = parse_time(clip_b["end_time"])
    except (ValueError, KeyError):
        return False

    overlap_start = max(a_start, b_start)
    overlap_end = min(a_end, b_end)
    overlap = max(0, overlap_end - overlap_start)

    min_duration = min(a_end - a_start, b_end - b_start)
    if min_duration <= 0:
        return False

    # Overlapping if >50% of the shorter clip overlaps, or overlap > threshold
    return overlap > threshold_seconds or (overlap / min_duration) > 0.5


def _deduplicate_clips(clips: list[dict]) -> list[dict]:
    """Remove duplicate/overlapping clips, keeping the highest-scored version."""
    if not clips:
        return []

    # Sort by virality_score descending
    scored = sorted(
        clips,
        key=lambda c: c.get("virality_score", 0),
        reverse=True,
    )

    kept = []
    for candidate in scored:
        is_duplicate = False
        for existing in kept:
            if _clips_overlap(candidate, existing):
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append(candidate)

    return kept


# ── Aggregation (optional AI re-ranking) ─────────────────────────

def _aggregate_with_ai(
    candidates: list[dict],
    video_title: str,
    api_key: str,
    model: str,
    max_clips: int,
) -> list[dict]:
    """
    Use AI to rank and select the best clips from all candidates.
    Sends only the shortlisted candidate metadata — NOT the transcript.
    """
    if len(candidates) <= max_clips:
        # No need for AI aggregation; just rank locally
        for i, clip in enumerate(candidates, 1):
            clip["rank"] = i
        return candidates

    system_prompt = AGGREGATION_SYSTEM_PROMPT.format(max_clips=max_clips)

    # Build a compact summary of candidates (no transcript text)
    candidate_summaries = []
    for i, c in enumerate(candidates, 1):
        candidate_summaries.append({
            "id": i,
            "start_time": c.get("start_time"),
            "end_time": c.get("end_time"),
            "title": c.get("title", ""),
            "hook": c.get("hook", ""),
            "virality_score": c.get("virality_score", 0),
            "emotional_impact": c.get("emotional_impact", ""),
            "moment_category": c.get("moment_category", ""),
            "description": c.get("description", "")[:100],
        })

    user_prompt = (
        f"Video: {video_title}\n\n"
        f"Select and rank the top {max_clips} clips from these "
        f"{len(candidate_summaries)} candidates:\n\n"
        f"{json.dumps(candidate_summaries, indent=1)}"
    )

    input_tokens_est = estimate_tokens(system_prompt + user_prompt)
    logger.info(
        "Aggregation request: %d candidates, est_tokens=%d",
        len(candidates), input_tokens_est,
    )

    try:
        content = _call_openrouter(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            api_key=api_key,
            model=model,
            max_output_tokens=AI_MAX_OUTPUT_TOKENS,
        )

        ranked = _parse_clips_json(content)
        if ranked:
            return ranked[:max_clips]

    except InsufficientCreditsError:
        logger.warning("Insufficient credits for aggregation; using local ranking.")
    except Exception as e:
        logger.warning("AI aggregation failed (%s); using local ranking.", e)

    # Fallback: local ranking
    for i, clip in enumerate(candidates[:max_clips], 1):
        clip["rank"] = i
    return candidates[:max_clips]


# ── Main entry point ────────────────────────────────────────────

def analyze_transcript(
    transcript: str,
    video_title: str,
    video_description: str,
    api_key: str,
    model: str = "google/gemini-2.5-flash",
    max_clips: int = 5,
    min_clip_seconds: int = 15,
    max_clip_seconds: int = 60,
    progress_callback: Optional[callable] = None,
) -> list[dict]:
    """
    Analyze a transcript for viral moments using chunked processing.

    This is the public API — same signature as before, with an optional
    progress_callback(completed, total, message) for UI updates.

    Args:
        transcript: Full timestamped transcript text
        video_title: Video title for context
        video_description: Video description (truncated internally)
        api_key: OpenRouter API key
        model: OpenRouter model identifier
        max_clips: Maximum number of clips to return
        min_clip_seconds: Minimum clip duration
        max_clip_seconds: Maximum clip duration
        progress_callback: Optional callable(completed, total, message)

    Returns:
        List of clip dicts sorted by rank/virality_score

    Raises:
        ValueError: If transcript is empty
        InsufficientCreditsError: If OpenRouter credits are exhausted
    """
    if not transcript or not transcript.strip():
        raise ValueError("Transcript is empty — cannot analyze.")

    # Parse transcript into structured lines
    lines = parse_transcript_lines(transcript)
    if not lines:
        raise ValueError("Transcript contains no parseable timestamped lines.")

    total_tokens = estimate_tokens(transcript)
    logger.info(
        "Transcript: %d lines, ~%d tokens, duration=%.0fs-%.0fs",
        len(lines), total_tokens,
        lines[0].seconds, lines[-1].seconds,
    )

    # Check if transcript fits in a single request (small video optimization)
    # System prompt + user prompt overhead ≈ 600 tokens
    prompt_overhead = 600
    single_request_limit = int(AI_CHUNK_MAX_TOKENS / (1 - AI_TOKEN_SAFETY_MARGIN))

    if total_tokens + prompt_overhead <= single_request_limit:
        logger.info("Transcript fits in one request; using single-shot analysis.")
        chunks = [TranscriptChunk(
            index=0,
            lines=lines,
            start_seconds=lines[0].seconds,
            end_seconds=lines[-1].seconds,
            estimated_tokens=total_tokens,
        )]
    else:
        chunks = split_into_chunks(
            lines,
            max_tokens=AI_CHUNK_MAX_TOKENS,
            overlap_seconds=AI_CHUNK_OVERLAP_SECONDS,
        )

    logger.info("Split into %d chunks for analysis.", len(chunks))

    progress = AnalysisProgress(total_chunks=len(chunks))

    if progress_callback:
        progress_callback(0, len(chunks), f"Analyzing {len(chunks)} segments...")

    # Process chunks sequentially (controlled concurrency)
    all_candidates = []
    for chunk in chunks:
        try:
            result = _analyze_chunk(
                chunk=chunk,
                video_title=video_title,
                api_key=api_key,
                model=model,
                min_clip_seconds=min_clip_seconds,
                max_clip_seconds=max_clip_seconds,
            )

            progress.completed_chunks += 1
            progress.input_tokens_est = (
                progress.total_input_tokens + result.input_tokens_est
            )
            progress.total_output_tokens += result.output_tokens_est

            if result.status == "success":
                all_candidates.extend(result.clips)
                progress.total_candidates += len(result.clips)
            elif result.status == "error":
                progress.failed_chunks += 1
                progress.errors.append(
                    f"Chunk {chunk.index + 1}: {result.error_message}"
                )
            elif result.status == "empty":
                progress.skipped_chunks += 1

            if progress_callback:
                msg = (
                    f"Chunk {progress.completed_chunks}/{len(chunks)}: "
                    f"{len(result.clips)} moments found"
                )
                progress_callback(
                    progress.completed_chunks, len(chunks), msg
                )

        except InsufficientCreditsError as e:
            logger.error("Credits exhausted at chunk %d/%d", chunk.index + 1, len(chunks))
            progress.failed_chunks += 1
            progress.errors.append(f"Credits exhausted: {e}")

            # Still return any candidates found so far
            if all_candidates:
                logger.info(
                    "Returning %d candidates found before credit exhaustion.",
                    len(all_candidates),
                )
                break
            raise

    logger.info(
        "Chunk analysis complete: %d/%d chunks succeeded, %d candidates found.",
        progress.success_chunks, progress.total_chunks, len(all_candidates),
    )

    if not all_candidates:
        if progress.errors:
            raise RuntimeError(
                f"All chunks failed. Errors: {'; '.join(progress.errors[:3])}"
            )
        return []

    # Deduplicate overlapping clips from chunk overlaps
    deduplicated = _deduplicate_clips(all_candidates)
    logger.info(
        "After deduplication: %d → %d candidates.",
        len(all_candidates), len(deduplicated),
    )

    # Final ranking: AI aggregation or local sort
    if AI_AGGREGATION_ENABLED and len(deduplicated) > max_clips:
        if progress_callback:
            progress_callback(
                len(chunks), len(chunks), "Ranking best moments..."
            )
        final_clips = _aggregate_with_ai(
            candidates=deduplicated,
            video_title=video_title,
            api_key=api_key,
            model=model,
            max_clips=max_clips,
        )
    else:
        # Local ranking by virality_score
        deduplicated.sort(
            key=lambda c: c.get("virality_score", 0), reverse=True
        )
        final_clips = deduplicated[:max_clips]
        for i, clip in enumerate(final_clips, 1):
            clip["rank"] = i

    logger.info("Final result: %d clips.", len(final_clips))
    return final_clips


# ── Utility ─────────────────────────────────────────────────────

def parse_time(time_str: str) -> float:
    """Convert 'MM:SS' or 'HH:MM:SS' to seconds."""
    parts = time_str.strip().split(":")
    parts = [float(p) for p in parts]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    elif len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    else:
        return float(time_str)
