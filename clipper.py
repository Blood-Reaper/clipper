#!/usr/bin/env python3
"""
🎬 Viral Clipper — AI-powered YouTube viral clip extractor.

Downloads ONLY the viral segments, NOT the full video.

Usage:
    python clipper.py <youtube_url>                     # Analyze + clip only
    python clipper.py <youtube_url> --upload             # Also upload to YouTube
    python clipper.py <youtube_url> --clips 3            # Limit to 3 clips
    python clipper.py <youtube_url> --privacy public     # Upload as public
    python clipper.py <youtube_url> --model google/gemini-2.5-pro
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich import box

from downloader import fetch_metadata, extract_transcript, get_ffmpeg_path
from analyzer import analyze_transcript, parse_time, estimate_tokens, InsufficientCreditsError
from cutter import download_clips
from uploader import upload_all_clips

console = Console()


def load_config(config_path: str = "config.json") -> dict:
    """Load configuration from JSON file."""
    defaults = {
        "openrouter_api_key": "",
        "openrouter_model": "google/gemini-2.5-flash",
        "youtube_upload": {
            "enabled": False,
            "client_secrets_file": "client_secret.json",
            "category_id": "22",
            "privacy_status": "private",
            "default_tags": ["shorts", "viral", "clips"],
        },
        "clipping": {
            "max_clips": 5,
            "min_clip_seconds": 15,
            "max_clip_seconds": 60,
            "output_dir": "clips",
            "format": "mp4",
            "add_padding_seconds": 1.0,
        },
    }

    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            user_config = json.load(f)
        _deep_merge(defaults, user_config)

    return defaults


def _deep_merge(base: dict, override: dict):
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def print_banner():
    console.print(
        Panel(
            "[bold magenta]🎬 Viral Clipper[/bold magenta]\n"
            "[dim]AI-powered YouTube clip extractor[/dim]\n"
            "[dim green]⚡ Smart mode: downloads only viral segments, not the full video[/dim green]",
            box=box.DOUBLE,
            border_style="bright_magenta",
            padding=(1, 4),
        )
    )


def print_clips_table(clips: list[dict], phase: str = "analysis"):
    """Print a table of identified clips."""
    if phase == "analysis":
        title = "🔥 Viral Moments Identified by AI"
    else:
        title = "✂️  Clip Download Results"

    table = Table(
        title=title,
        box=box.ROUNDED,
        border_style="bright_cyan",
        show_lines=True,
    )
    table.add_column("#", style="bold yellow", width=3)
    table.add_column("Title", style="bold white", max_width=35)
    table.add_column("Time", style="green", width=15)
    table.add_column("Score", style="bold magenta", width=6)
    table.add_column("Hook", style="dim", max_width=40)

    if phase == "download":
        table.add_column("Status", style="bold", width=10)

    for clip in clips:
        row = [
            str(clip.get("rank", "?")),
            clip.get("title", "Untitled"),
            f"{clip.get('start_time', '?')} → {clip.get('end_time', '?')}",
            str(clip.get("virality_score", "?")),
            clip.get("hook", "")[:40],
        ]
        if phase == "download":
            status = clip.get("status", "pending")
            icon = "✅" if status == "success" else "❌"
            row.append(f"{icon} {status[:8]}")

        table.add_row(*row)

    console.print(table)


def print_upload_results(clips: list[dict]):
    """Print upload results."""
    table = Table(
        title="📤 Upload Results",
        box=box.ROUNDED,
        border_style="bright_green",
    )
    table.add_column("Clip", style="bold white")
    table.add_column("Status", style="bold")
    table.add_column("YouTube URL", style="blue underline")

    for clip in clips:
        upload_status = clip.get("upload_status", "?")
        icon = "✅" if upload_status == "uploaded" else "⏭️" if upload_status == "skipped" else "❌"
        url = clip.get("youtube_url", "—")
        table.add_row(
            clip.get("title", "?")[:30],
            f"{icon} {upload_status}",
            url,
        )

    console.print(table)


def format_duration(seconds: int) -> str:
    """Format seconds as human-readable duration."""
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    return f"{h}h {m}m {s}s"


def main():
    parser = argparse.ArgumentParser(
        description="🎬 Viral Clipper — Extract viral moments from YouTube videos using AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python clipper.py https://youtube.com/watch?v=abc123
  python clipper.py https://youtube.com/watch?v=abc123 --upload --privacy unlisted
  python clipper.py https://youtube.com/watch?v=abc123 --clips 3 --model google/gemini-2.5-pro
        """,
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("--upload", action="store_true", help="Upload clips to YouTube")
    parser.add_argument("--clips", type=int, help="Number of clips to extract (default: 5)")
    parser.add_argument("--min-duration", type=int, help="Minimum clip length in seconds")
    parser.add_argument("--max-duration", type=int, help="Maximum clip length in seconds")
    parser.add_argument("--model", help="OpenRouter model (e.g. google/gemini-2.5-pro)")
    parser.add_argument("--privacy", choices=["private", "unlisted", "public"], help="YouTube privacy")
    parser.add_argument("--api-key", help="OpenRouter API key (overrides config)")
    parser.add_argument("--config", default="config.json", help="Config file path")
    parser.add_argument("--output-dir", help="Output directory for clips")

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    clip_config = config["clipping"]
    upload_config = config["youtube_upload"]

    # CLI overrides
    api_key = args.api_key or config.get("openrouter_api_key", "")
    model = args.model or config.get("openrouter_model", "google/gemini-2.5-flash")
    max_clips = args.clips or clip_config.get("max_clips", 5)
    min_clip = args.min_duration or clip_config.get("min_clip_seconds", 15)
    max_clip = args.max_duration or clip_config.get("max_clip_seconds", 60)
    output_dir = args.output_dir or clip_config.get("output_dir", "clips")
    padding = clip_config.get("add_padding_seconds", 1.0)
    do_upload = args.upload or upload_config.get("enabled", False)
    privacy = args.privacy or upload_config.get("privacy_status", "private")

    # Validate API key
    if not api_key or api_key == "YOUR_OPENROUTER_API_KEY_HERE":
        console.print(
            Panel(
                "[bold red]❌ OpenRouter API key not set![/bold red]\n\n"
                "Set it in one of these ways:\n"
                "  1. Edit [cyan]config.json[/cyan] → [yellow]openrouter_api_key[/yellow]\n"
                "  2. Pass [cyan]--api-key YOUR_KEY[/cyan] on the command line\n\n"
                "Get a key at: [blue underline]https://openrouter.ai/keys[/blue underline]",
                title="Configuration Error",
                border_style="red",
            )
        )
        sys.exit(1)

    # ── Start Pipeline ──────────────────────────────────────────
    print_banner()

    # Pre-flight check: ensure ffmpeg is available
    ffmpeg_exe = get_ffmpeg_path()
    if not os.path.exists(ffmpeg_exe) and not shutil.which("ffmpeg"):
        console.print(
            Panel(
                "[bold red]❌ ffmpeg not found![/bold red]\n\n"
                "ffmpeg is required to download partial video clips.\n"
                "Install it using: [cyan]pip install imageio-ffmpeg[/cyan]",
                title="Dependency Error",
                border_style="red",
            )
        )
        sys.exit(1)
    else:
        console.print(f"  [dim green]🔧 ffmpeg active: {ffmpeg_exe}[/dim green]")

    # Step 1: Fetch metadata only (NO download)
    console.print("\n[bold cyan]📋 Step 1:[/bold cyan] Fetching video metadata (no download)...")
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as p:
        task = p.add_task("Fetching info...", total=None)
        try:
            video_info = fetch_metadata(args.url)
            p.update(task, description=f"[green]✅ {video_info['title'][:50]}[/green]")
        except Exception as e:
            console.print(f"[red]❌ Failed: {e}[/red]")
            sys.exit(1)

    dur = format_duration(video_info["duration"])
    console.print(f"  📺 Channel: [yellow]{video_info.get('channel', '?')}[/yellow]")
    console.print(f"  ⏱️  Duration: [yellow]{dur}[/yellow]")
    console.print(f"  👁️  Views: [yellow]{video_info.get('view_count', 0):,}[/yellow]")
    console.print(f"  💾 [dim green]No video downloaded yet — saving bandwidth![/dim green]")

    # Step 2: Extract transcript (NO download)
    console.print("\n[bold cyan]📝 Step 2:[/bold cyan] Extracting transcript (captions only)...")
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as p:
        task = p.add_task("Extracting captions...", total=None)
        try:
            transcript = extract_transcript(args.url, video_info)
            if not transcript:
                p.update(task, description="[yellow]⚠️ No captions found[/yellow]")
                console.print("[yellow]  This video has no captions. Try a video with auto-captions.[/yellow]")
                sys.exit(1)
            lines = transcript.count("\n") + 1
            p.update(task, description=f"[green]✅ Extracted {lines} transcript lines[/green]")
        except Exception as e:
            console.print(f"[red]❌ Transcript extraction failed: {e}[/red]")
            sys.exit(1)

    # Step 3: AI Analysis (chunked for long videos)
    est_tokens = estimate_tokens(transcript)
    console.print(
        f"\n[bold cyan]🤖 Step 3:[/bold cyan] AI scanning for viral moments "
        f"(model: [yellow]{model}[/yellow], ~{est_tokens:,} tokens)..."
    )
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        console=console,
    ) as p:
        task = p.add_task("Analyzing...", total=100)

        def on_progress(completed, total, message):
            if total > 0:
                pct = int(completed / total * 100)
                p.update(task, completed=pct, description=message)

        try:
            clips = analyze_transcript(
                transcript=transcript,
                video_title=video_info["title"],
                video_description=video_info.get("description", ""),
                api_key=api_key,
                model=model,
                max_clips=max_clips,
                min_clip_seconds=min_clip,
                max_clip_seconds=max_clip,
                progress_callback=on_progress,
            )
            p.update(
                task, completed=100,
                description=f"[green]✅ Found {len(clips)} viral moments[/green]",
            )
        except InsufficientCreditsError as e:
            console.print(
                Panel(
                    f"[bold red]❌ OpenRouter credits exhausted[/bold red]\n\n"
                    f"{e}\n\n"
                    f"Top up at: [blue underline]https://openrouter.ai/credits[/blue underline]",
                    title="Insufficient Credits",
                    border_style="red",
                )
            )
            sys.exit(1)
        except Exception as e:
            console.print(f"[red]❌ AI analysis failed: {e}[/red]")
            sys.exit(1)

    # Show what AI found
    console.print()
    print_clips_table(clips, phase="analysis")

    # Estimate savings
    total_clip_secs = sum(
        parse_time(c["end_time"]) - parse_time(c["start_time"]) for c in clips
    )
    video_dur = video_info["duration"]
    if video_dur > 0:
        saved_pct = (1 - total_clip_secs / video_dur) * 100
        console.print(
            f"\n  ⚡ Downloading [bold green]~{format_duration(int(total_clip_secs))}[/bold green] "
            f"instead of [dim]{format_duration(video_dur)}[/dim] "
            f"([bold green]{saved_pct:.0f}% bandwidth saved[/bold green])"
        )

    # Step 4: Download ONLY the clip segments
    console.print(f"\n[bold cyan]⬇️  Step 4:[/bold cyan] Downloading {len(clips)} clip segments...")
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
        console=console,
    ) as p:
        task = p.add_task("Downloading clips...", total=len(clips))
        try:
            processed = []
            for i, clip in enumerate(clips, 1):
                p.update(task, description=f"Clip {i}/{len(clips)}: {clip.get('title', '?')[:30]}")
                result = download_clips(
                    url=args.url,
                    clips=[clip],
                    output_dir=output_dir,
                    video_title=video_info["title"],
                    padding=padding,
                )
                processed.extend(result)
                p.advance(task)

            clips = processed
            success_count = sum(1 for c in clips if c.get("status") == "success")
            p.update(task, description=f"[green]✅ Downloaded {success_count}/{len(clips)} clips[/green]")
        except Exception as e:
            console.print(f"[red]❌ Download failed: {e}[/red]")
            sys.exit(1)

    console.print()
    print_clips_table(clips, phase="download")

    # Step 5: Upload (optional)
    if do_upload:
        console.print(f"\n[bold cyan]📤 Step 5:[/bold cyan] Uploading to YouTube (privacy: [yellow]{privacy}[/yellow])...")
        try:
            clips = upload_all_clips(
                clips=clips,
                client_secrets_file=upload_config.get("client_secrets_file", "client_secret.json"),
                category_id=upload_config.get("category_id", "22"),
                privacy_status=privacy,
                default_tags=upload_config.get("default_tags", []),
                source_title=video_info["title"],
            )
            print_upload_results(clips)
        except FileNotFoundError as e:
            console.print(f"[red]❌ {e}[/red]")
        except Exception as e:
            console.print(f"[red]❌ Upload failed: {e}[/red]")
    else:
        console.print(
            f"\n[dim]💡 To upload clips to YouTube, run with [cyan]--upload[/cyan] flag[/dim]"
        )

    # ── Summary ─────────────────────────────────────────────────
    success_clips = [c for c in clips if c.get("status") == "success"]
    console.print(
        Panel(
            f"[bold green]✅ Done![/bold green]\n\n"
            f"📁 Clips saved to: [cyan]{os.path.abspath(output_dir)}[/cyan]\n"
            f"🎬 Source: [dim]{video_info['title']}[/dim]\n"
            f"✂️  Clips: [yellow]{len(success_clips)}[/yellow] / {len(clips)}\n"
            f"⚡ Downloaded only the clips — full video was never saved",
            title="Summary",
            border_style="green",
            padding=(1, 2),
        )
    )

    # Print clip file paths
    if success_clips:
        console.print("\n[bold]📂 Your clips:[/bold]")
        for c in success_clips:
            size_mb = os.path.getsize(c["file_path"]) / (1024 * 1024) if c.get("file_path") and os.path.exists(c["file_path"]) else 0
            console.print(f"  [green]•[/green] {c.get('title', '?')[:40]}")
            console.print(f"    [dim]{c['file_path']} ({size_mb:.1f} MB)[/dim]")

    # Save report
    report_path = os.path.join(output_dir, "clip_report.json")
    report = {
        "source_video": {
            "title": video_info["title"],
            "url": args.url,
            "duration": video_info["duration"],
            "channel": video_info.get("channel", ""),
        },
        "ai_model": model,
        "clips": clips,
        "bandwidth_saved_pct": round(saved_pct, 1) if video_dur > 0 else 0,
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    console.print(f"\n📋 Report: [cyan]{report_path}[/cyan]")


if __name__ == "__main__":
    main()
