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

    Returns:
        List of clip dicts with added 'file_path' and 'status' fields
    """
    os.makedirs(output_dir, exist_ok=True)

    safe_title = re.sub(r'[\\/*?:"<>|]', "_", video_title)[:40]

    results = []
    for i, clip in enumerate(clips, 1):
        start = parse_time(clip["start_time"])
        end = parse_time(clip["end_time"])

        clip_name = re.sub(r'[\\/*?:"<>|]', "_", clip.get("title", f"clip_{i}"))[:50]
        output_path = os.path.join(
            output_dir, f"{safe_title}_clip{i}_{clip_name}.mp4"
        )

        try:
            actual_path = download_section(
                url=url,
                start_seconds=start,
                end_seconds=end,
                output_path=output_path,
                padding=padding,
            )
            clip["file_path"] = actual_path
            clip["status"] = "success"
            clip["duration_seconds"] = round(end - start, 1)
        except Exception as e:
            clip["file_path"] = None
            clip["status"] = f"error: {e}"

        results.append(clip)

    return results
