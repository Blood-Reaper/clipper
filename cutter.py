"""
Clip downloader — downloads only the AI-identified viral segments,
never the full video. Uses yt-dlp --download-sections for each clip.
"""
import os
import re

from analyzer import parse_time
from downloader import download_section


def download_clips(
    url: str,
    clips: list[dict],
    output_dir: str = "clips",
    video_title: str = "clip",
    padding: float = 1.0,
    start_index: int = 1,
    quality: str = "1080p",
) -> list[dict]:
    """
    Download only the viral clip segments directly from YouTube.
    No full video download — each clip is fetched independently.

    Args:
        url: YouTube video URL
        clips: List of clip dicts from the analyzer (with start_time, end_time)
        output_dir: Directory to save clips
        video_title: Base name for output files
        padding: Seconds of padding to add around each clip
        start_index: Number of the first clip (keeps filenames unique when
            clips are downloaded one call at a time)

    Returns:
        List of clip dicts with added 'file_path' and 'status' fields
    """
    os.makedirs(output_dir, exist_ok=True)

    safe_title = re.sub(r'[\\/*?:"<>|]', "_", video_title)[:40]

    results = []
    for i, clip in enumerate(clips, start_index):
        start = parse_time(clip["start_time"])
        end = parse_time(clip["end_time"])

        clip_name = re.sub(r'[\\/*?:"<>|]', "_", clip.get("title") or f"clip_{i}")[:50]
        output_path = os.path.join(
            output_dir, f"{safe_title}_clip{i}_{clip_name}.mp4"
        )

        # Keep earlier exports when repeating a selection at another quality.
        base, ext = os.path.splitext(output_path)
        version = 1
        while os.path.exists(output_path) or os.path.exists(os.path.splitext(output_path)[0] + "_vertical.mp4"):
            version += 1
            output_path = f"{base}_{version}{ext}"

        try:
            actual_path = download_section(
                url=url,
                start_seconds=start,
                end_seconds=end,
                output_path=output_path,
                padding=padding,
                **({"quality": quality} if quality != "1080p" else {}),
            )
            clip["file_path"] = actual_path
            clip["status"] = "success"
            clip["duration_seconds"] = round(end - start, 1)
        except Exception as e:
            clip["file_path"] = None
            clip["status"] = f"error: {e}"

        results.append(clip)

    return results
