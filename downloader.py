"""
YouTube video metadata, transcript extraction, and partial segment downloading.
Downloads ONLY the clip sections identified by the AI — never the full video.
"""
import os
import json
import subprocess
import re
import shutil
import tempfile
from pathlib import Path


def get_ffmpeg_path() -> str:
    """
    Find or provision the ffmpeg executable.
    Checks:
      1. System PATH
      2. Local project bin/ffmpeg.exe
      3. imageio-ffmpeg bundled binary
    """
    # 1. System PATH
    in_path = shutil.which("ffmpeg")
    if in_path:
        return in_path

    # 2. Local bin/ffmpeg.exe
    project_bin = os.path.abspath(os.path.join(os.path.dirname(__file__), "bin", "ffmpeg.exe"))
    if os.path.exists(project_bin):
        # Ensure bin is on PATH for child processes
        bin_dir = os.path.dirname(project_bin)
        if bin_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = f"{bin_dir};{os.environ.get('PATH', '')}"
        return project_bin

    # 3. imageio-ffmpeg fallback
    try:
        import imageio_ffmpeg
        src = imageio_ffmpeg.get_ffmpeg_exe()
        if src and os.path.exists(src):
            os.makedirs(os.path.dirname(project_bin), exist_ok=True)
            if not os.path.exists(project_bin):
                shutil.copyfile(src, project_bin)
            bin_dir = os.path.dirname(project_bin)
            if bin_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{bin_dir};{os.environ.get('PATH', '')}"
            return project_bin
    except Exception:
        pass

    return "ffmpeg"


def fetch_metadata(url: str) -> dict:
    """Fetch video metadata WITHOUT downloading any video content."""
    cmd = [
        "yt-dlp",
        "--dump-json",
        "--no-playlist",
        "--skip-download",
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"Failed to get video info: {result.stderr}")

    info = json.loads(result.stdout)
    return {
        "video_id": info.get("id", "unknown"),
        "title": info.get("title", "untitled"),
        "duration": info.get("duration", 0),
        "url": url,
        "description": info.get("description", ""),
        "channel": info.get("channel", ""),
        "view_count": info.get("view_count", 0),
        "webpage_url": info.get("webpage_url", url),
    }


def extract_transcript(url: str, video_info: dict = None) -> str:
    """
    Extract transcript/subtitles WITHOUT downloading video.
    Tries: manual captions → auto-generated captions, json3 → vtt.
    Returns timestamped transcript text.
    """
    video_id = video_info["video_id"] if video_info else "unknown"

    with tempfile.TemporaryDirectory() as tmpdir:
        sub_path = os.path.join(tmpdir, video_id)

        # Try each combination: (manual, auto) × (json3, vtt)
        attempts = [
            ("--write-subs", "json3"),
            ("--write-auto-subs", "json3"),
            ("--write-subs", "vtt"),
            ("--write-auto-subs", "vtt"),
        ]

        for sub_flag, sub_fmt in attempts:
            cmd = [
                "yt-dlp",
                sub_flag,
                "--sub-langs", "en",
                "--sub-format", sub_fmt,
                "--skip-download",
                "--no-playlist",
                "-o", sub_path,
                url,
            ]
            subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")

            for f in os.listdir(tmpdir):
                if f.endswith(f".{sub_fmt}"):
                    sub_file = os.path.join(tmpdir, f)
                    if sub_fmt == "json3":
                        return _parse_json3_subs(sub_file)
                    else:
                        return _parse_vtt_subs(sub_file)

    return ""


def download_section(
    url: str,
    start_seconds: float,
    end_seconds: float,
    output_path: str,
    padding: float = 1.0,
) -> str:
    """
    Download ONLY a specific time range from a YouTube video using yt-dlp
    --download-sections. Never downloads the full video.

    Args:
        url: YouTube video URL
        start_seconds: Start time in seconds
        end_seconds: End time in seconds
        output_path: Where to save the clip
        padding: Extra seconds of buffer before/after

    Returns:
        Path to the downloaded clip
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    # Apply padding (don't go below 0)
    actual_start = max(0, start_seconds - padding)
    actual_end = end_seconds + padding

    # Format as HH:MM:SS.ss for yt-dlp
    start_ts = _seconds_to_timestamp(actual_start)
    end_ts = _seconds_to_timestamp(actual_end)

    ffmpeg_path = get_ffmpeg_path()
    ffmpeg_dir = os.path.dirname(ffmpeg_path) if os.path.isabs(ffmpeg_path) else None

    # yt-dlp --download-sections "*START-END" downloads only that range
    section_arg = f"*{start_ts}-{end_ts}"

    cmd = [
        "yt-dlp",
        "--ffmpeg-location", ffmpeg_path,
        "-f", "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
        "--merge-output-format", "mp4",
        "--download-sections", section_arg,
        "--no-playlist",
        "--force-keyframes-at-cuts",   # Clean cut at exact timestamps
        "-o", output_path,
        url,
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")

    if result.returncode != 0:
        raise RuntimeError(
            f"Failed to download section {start_ts}–{end_ts}:\n{result.stderr[-500:]}"
        )

    # yt-dlp may adjust the filename; find the actual output
    if os.path.exists(output_path):
        return output_path

    # Check for slight name variations yt-dlp might produce
    base_dir = os.path.dirname(output_path) or "."
    base_name = os.path.splitext(os.path.basename(output_path))[0]
    for f in os.listdir(base_dir):
        if f.startswith(base_name) and f.endswith(".mp4"):
            return os.path.join(base_dir, f)

    raise FileNotFoundError(
        f"Download completed but output file not found at {output_path}"
    )


def _seconds_to_timestamp(seconds: float) -> str:
    """Convert seconds to HH:MM:SS.ss format."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


# ── Subtitle Parsers ────────────────────────────────────────────


def _parse_json3_subs(filepath: str) -> str:
    """Parse YouTube json3 subtitle format into timestamped text."""
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    lines = []
    events = data.get("events", [])
    for event in events:
        start_ms = event.get("tStartMs", 0)
        segs = event.get("segs", [])
        text = "".join(s.get("utf8", "") for s in segs).strip()
        if text and text != "\n":
            start_sec = start_ms / 1000
            mins = int(start_sec // 60)
            secs = int(start_sec % 60)
            lines.append(f"[{mins:02d}:{secs:02d}] {text}")

    return "\n".join(lines)


def _parse_vtt_subs(filepath: str) -> str:
    """Parse VTT subtitle file into timestamped text."""
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    lines = []
    pattern = r"(\d{2}:\d{2}:\d{2})\.\d{3}\s*-->"
    blocks = re.split(r"\n\n+", content)

    for block in blocks:
        match = re.search(pattern, block)
        if match:
            timestamp = match.group(1)
            text_lines = block.split("\n")[1:]
            text = " ".join(
                line.strip()
                for line in text_lines
                if line.strip()
                and not re.match(r"\d{2}:\d{2}:\d{2}", line)
                and not line.startswith("WEBVTT")
                and not line.startswith("Kind:")
                and not line.startswith("Language:")
            )
            text = re.sub(r"<[^>]+>", "", text).strip()
            if text:
                parts = timestamp.split(":")
                mins = int(parts[0]) * 60 + int(parts[1])
                secs = int(parts[2])
                lines.append(f"[{mins:02d}:{secs:02d}] {text}")

    return "\n".join(lines)
