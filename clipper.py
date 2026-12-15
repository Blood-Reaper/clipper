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
from analyzer import (
    analyze_transcript, parse_time, estimate_tokens,
    clamp_clips_to_duration, InsufficientCreditsError,
)
from extraction import QUALITY, resolve, seconds
from speech import refine_audio, burn, remote_speech, transcribe, transcript_text
from selection import select
from reframer import probe_video
from cutter import download_clips
from reframer import reframe_clip, MODES as VERTICAL_MODES
from uploader import upload_all_clips

console = Console()


def load_config(config_path: str = "config.json") -> dict:
    """Load configuration from JSON file."""
    defaults = {
        "openrouter_api_key": "",
        "openrouter_model": "openrouter/free",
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
            "vertical_mode": "auto",   # auto | stack | track | blur | center | off
            "stack_game": "fit",      # stack layout: crop (fills panel) | fit (whole frame)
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
    has_heat = any("heat_score" in c for c in clips)
    if has_heat:
        table.add_column("Heat", style="bold red", width=6)
    table.add_column("Hook", style="dim", max_width=40)

    if phase == "download":
        table.add_column("Status", style="bold", width=10)

    for clip in clips:
        row = [
            str(clip.get("rank", "?")),
            clip.get("title", "Untitled"),
            f"{clip.get('start_time', '?')} → {clip.get('end_time', '?')}",
            str(clip.get("virality_score", "?")),
        ]
        if has_heat:
            row.append(str(clip.get("heat_score", "—")))
        row.append((clip.get("hook") or "")[:40])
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
    if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(
        description="🎬 Viral Clipper — Extract viral moments from YouTube videos using AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python clipper.py URL --request "10 shorts about the funniest moments" --quality 720p
  python clipper.py URL --request "2-5 minute clips" --clips 3
  python clipper.py https://youtube.com/watch?v=abc123 --upload --privacy unlisted
  python clipper.py https://youtube.com/watch?v=abc123 --clips 3 --model google/gemini-2.5-pro
        """,
    )
    parser.add_argument("url", help="YouTube video URL")
    parser.add_argument("--subtitles", choices=["auto","whisper","off"], default="auto",
                        help="Burn highlighted captions in both layouts (auto), use local ASR, or disable")
    parser.add_argument("--language", help="Spoken language code, e.g. en or hi")
    parser.add_argument("--whisper-model", default="base", choices=["tiny","base","small","medium","large-v3"])
    parser.add_argument("--caption-only", action="store_true", help="Subtitle a local media file without clipping")
    parser.add_argument("--words", help="Edited JSON word timings for --caption-only")
    parser.add_argument("--local", action="store_true", help="Select clips locally without OpenRouter")
    parser.add_argument("--ai-only", action="store_true", help="Disable local selection fallback")
    parser.add_argument("--no-upload", action="store_true",help="Disable publishing even if enabled in config")
    parser.add_argument("--upload", action="store_true", help="Upload clips to YouTube")
    parser.add_argument("--request", default="", help='e.g. "10 shorts about pricing" or "2-5 min clips in 720p"')
    parser.add_argument("--quality", choices=QUALITY, help="Source resolution ceiling, or best available")
    parser.add_argument("--clips", type=int, help="Number of clips to extract (default: 5)")
    parser.add_argument("--min-duration", type=seconds, help="Minimum length, e.g. 15s or 2m")
    parser.add_argument("--max-duration", type=seconds, help="Maximum length, e.g. 60s or 5m")
    parser.add_argument("--model", help="OpenRouter model or comma-separated fallback list (e.g. openrouter/free)")
    parser.add_argument("--privacy", choices=["private", "unlisted", "public"], help="YouTube privacy")
    parser.add_argument("--api-key", help="OpenRouter API key (overrides config)")
    parser.add_argument("--config", default="config.json", help="Config file path")
    parser.add_argument("--output-dir", help="Output directory for clips")
    parser.add_argument(
        "--vertical", choices=VERTICAL_MODES,
        help="Convert clips to 9:16: auto or scene (adaptive framing), stack, track, blur, center, off",
    )
    parser.add_argument(
        "--stack-game", choices=["crop", "fit"],
        help="Stack layout gameplay panel: crop (fills the panel) or fit (whole frame, blurred fill)",
    )
    parser.add_argument(
        "--no-heatmap", action="store_true",
        help="Ignore YouTube 'Most replayed' data and scan the whole transcript",
    )

    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    clip_config = config["clipping"]
    upload_config = config["youtube_upload"]

    # CLI overrides
    api_key = args.api_key or config.get("openrouter_api_key", "")
    model = args.model or config.get("openrouter_models") or config.get("openrouter_model", "openrouter/free")
    model_display = ", ".join(model) if isinstance(model, (list, tuple)) else str(model)
    try:
        max_clips, min_clip, max_clip, vertical_mode, quality = resolve(args, clip_config)
    except ValueError as exc:
        parser.error(str(exc))
    if vertical_mode=="auto" or (vertical_mode=="blur" and args.vertical is None and args.request and clip_config.get("vertical_mode")!="blur"):
        vertical_mode="scene"
    output_dir = args.output_dir or clip_config.get("output_dir", "clips")
    padding = clip_config.get("add_padding_seconds", 1.0)
    stack_game = args.stack_game or clip_config.get("stack_game", "fit")
    do_upload = not args.no_upload and (args.upload or upload_config.get("enabled", False))
    privacy = args.privacy or upload_config.get("privacy_status", "private")

    if args.caption_only:
        src = Path(args.url)
        if not src.is_file():
            parser.error("--caption-only requires a local video path")
        dest = Path(args.output_dir or src.parent) / (src.stem + "_captioned.mp4")
        dest.parent.mkdir(parents=True, exist_ok=True)
        version = 1
        while dest.exists() or dest.with_suffix(".words.json").exists():
            version += 1
            dest = dest.with_name(f"{src.stem}_captioned_{version}.mp4")
        words = (json.loads(Path(args.words).read_text(encoding="utf-8-sig")) if args.words
                 else transcribe(src, args.whisper_model, args.language))
        dest.with_suffix(".words.json").write_text(json.dumps(words,ensure_ascii=False,indent=2),encoding="utf8")
        burn(src,dest,words)
        console.print(f"Captioned video saved to {dest}")
        return
    console.print(f"Target {max_clips} clips | {min_clip}-{max_clip}s | vertical {vertical_mode} | source {quality}")
    use_ai = not args.local and bool(api_key and api_key != "YOUR_OPENROUTER_API_KEY_HERE")
    if args.ai_only and not use_ai:
        parser.error("--ai-only requires an API key and cannot be combined with --local")
    if not use_ai:
        model_display = "local transcript selection"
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
    console.print(f"  👁️  Views: [yellow]{video_info.get('view_count') or 0:,}[/yellow]")
    console.print(f"  💾 [dim green]No video downloaded yet — saving bandwidth![/dim green]")

    # Step 2: Extract transcript (NO download)
    console.print("\n[bold cyan]📝 Step 2:[/bold cyan] Extracting transcript (captions only)...")
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as p:
        task = p.add_task("Extracting captions...", total=None)
        try:
            words = []
            if args.subtitles != "whisper":
                extract_transcript(args.url, video_info, words, args.language or "en")
            timing_source = "source captions"
            if not words:
                console.print("Using local speech recognition on source audio.")
                words = remote_speech(args.url,args.whisper_model,args.language)
                timing_source = "Whisper"
            if not words:
                raise ValueError("No speech detected")
            transcript = transcript_text(words)
            lines = transcript.count("\n") + 1
            p.update(task, description=f"[green]✅ Extracted {lines} transcript lines[/green]")
        except Exception as e:
            console.print(f"[red]❌ Transcript extraction failed: {e}[/red]")
            sys.exit(1)

    heatmap = [] if args.no_heatmap or max_clip > 120 else video_info.get("heatmap", [])
    if video_info.get("is_live"):
        console.print("  [yellow]🔴 Stream is still live — captions/view data may be incomplete.[/yellow]")
    if heatmap:
        console.print(f"  🔥 [dim green]'Most replayed' data found ({len(heatmap)} segments) — "
                      f"AI will focus on the most-viewed parts[/dim green]")
    elif not args.no_heatmap and max_clip <= 120:
        console.print("  [dim]ℹ️  No 'Most replayed' data for this video — scanning the full transcript[/dim]")

    # Step 3: AI Analysis (chunked for long videos)
    scan = {}
    est_tokens = estimate_tokens(transcript)
    console.print(
        f"\n[bold cyan]🤖 Step 3:[/bold cyan] AI scanning for viral moments "
        f"(model: [yellow]{model_display}[/yellow], ~{est_tokens:,} tokens)..."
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
                heatmap=heatmap, brief=args.request, enforce_duration=True,
                diagnostics=scan, cache_dir=Path(output_dir)/".analysis",
            ) if use_ai else []
        except (InsufficientCreditsError, RuntimeError) as exc:
            if args.ai_only:
                parser.error(str(exc))
            console.print(f"[yellow]AI interrupted, using local selection. {str(exc)[:140]}[/yellow]")
            scan["interrupted"] = True
            clips = []
        clips = select(words, clips, max_clips, min_clip, max_clip, video_info["duration"],
                       args.request, padding, fill=not args.ai_only)
        local_count = sum(c["selection"] == "local" for c in clips)
        p.update(task, completed=100, description=f"Selected {len(clips)} clips ({local_count} local)")
    if scan.get("failed"):
        console.print(f"[yellow]Incomplete AI coverage: {scan['failed']} of {scan['total']} sections failed.[/yellow]")
    if any(c["boundary"] == "word" for c in clips):
        console.print("[yellow]Review word-level cuts where no sentence or pause fit the duration.[/yellow]")

    # Drop/trim clips whose timestamps fall outside the real video length
    clips = clamp_clips_to_duration(clips, video_info["duration"])
    clips = [c for c in clips if min_clip <= round(parse_time(c["end_time"]) - parse_time(c["start_time"]),3) <= max_clip]
    if len(clips) < max_clips:
        console.print(f"[yellow]Found {len(clips)} of {max_clips} requested clips within the duration range.[/yellow]")
    if not clips:
        console.print("[yellow]⚠️  No usable viral moments were found in this video.[/yellow]")
        sys.exit(0)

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
            aligned_words = {}
            for i, clip in enumerate(clips, 1):
                p.update(task, description=f"Clip {i}/{len(clips)}: {clip.get('title', '?')[:30]}")
                start,end = parse_time(clip["start_time"]),parse_time(clip["end_time"])
                buffer = 8 if timing_source=="source captions" and (
                    clip["boundary"]=="word" or clip.get("start_boundary")=="word") else 0
                result = download_clips(
                    url=args.url,
                    clips=[clip],
                    output_dir=output_dir,
                    video_title=video_info["title"],
                    padding=buffer,
                    quality=quality,
                    start_index=i,
                )
                if buffer and clip.get("status")=="success":
                    left = max([0]+[parse_time(c["end_time"]) for c in clips if parse_time(c["end_time"])<=start])
                    right = min([video_dur or float("inf")]+[parse_time(c["start_time"]) for c in clips if parse_time(c["start_time"])>=end])
                    try:
                        aligned_words[clip["rank"]] = refine_audio(clip,max(0,start-buffer),min_clip,max_clip,
                                                                    args.whisper_model,args.language,left,right)
                    except Exception as exc:
                        clip["status"] = f"error: speech trim failed: {exc}"
                processed.extend(result)
                p.advance(task)

            clips = processed
            success_count = sum(1 for c in clips if c.get("status") == "success")
            p.update(task, description=f"[green]✅ Downloaded {success_count}/{len(clips)} clips[/green]")
        except Exception as e:
            console.print(f"[red]❌ Download failed: {e}[/red]")
            sys.exit(1)

    # Step 4b: horizontal → vertical (9:16)
    if vertical_mode != "off":
        ok_clips = [c for c in clips if c.get("status") == "success" and c.get("file_path")]
        if ok_clips:
            console.print(f"\n[bold cyan]📱 Step 4b:[/bold cyan] Converting to vertical 9:16 "
                          f"(mode: [yellow]{vertical_mode}[/yellow])...")
        for c in ok_clips:
            try:
                with console.status(f"Reframing: {c.get('title', '?')[:40]}"):
                    r = reframe_clip(c["file_path"], mode=vertical_mode, stack_game=stack_game, quality=quality)
                if r["path"] != c["file_path"]:
                    c["horizontal_file_path"] = c["file_path"]
                    c["file_path"] = r["path"]
                c["reframe_mode"] = r["mode_used"]
                c["reframe_note"] = r["note"]
                console.print(f"  [green]✓[/green] {c.get('title', '?')[:35]} — [dim]{r['note']}[/dim]")
            except Exception as e:
                # keep the horizontal clip rather than losing it
                c["reframe_mode"] = f"failed: {e}"
                console.print(f"  [yellow]⚠️  Reframe failed for {c.get('title', '?')[:30]} "
                              f"(kept horizontal): {str(e)[:120]}[/yellow]")

    if args.subtitles != "off":
        console.print("Rendering captions")
    for c in clips:
        if c.get("status") != "success":
            continue
        start,end = parse_time(c["start_time"]),parse_time(c["end_time"])
        timed = [(max(0,a-start),min(b,end)-start,t) for a,b,t in words if start <= (a+b)/2 < end]
        if c.get("timing_warning"):
            console.print(f"[yellow]Using original cue times: {c['timing_warning']}[/yellow]")
        if aligned_words.get(c["rank"]):
            timed = aligned_words[c["rank"]]
        c["renders"] = []
        for field in ("horizontal_file_path","file_path"):
            if not c.get(field):
                continue
            path = Path(c[field])
            try:
                meta = probe_video(str(path),ffmpeg_exe)
                if abs(meta["duration"]-(end-start)) > .5:
                    raise ValueError("Downloaded length differs from selection")
                if args.subtitles != "off":
                    dest = path.with_name(path.stem+"_captioned.mp4")
                    dest.with_suffix(".words.json").write_text(json.dumps(timed,ensure_ascii=False,indent=2),encoding="utf8")
                    burn(path, dest, timed)
                    c[field] = str(dest)
                c["renders"].append(dict(meta,path=c[field],subtitles=args.subtitles))
            except Exception as exc:
                c["status"] = f"error: {exc}"
                console.print(f"[red]Export failed for {path.name}: {exc}[/red]")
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
    version = 1
    while os.path.exists(report_path):
        version += 1
        report_path = os.path.join(output_dir,f"clip_report_{version}.json")
    report = {
        "source_video": {
            "title": video_info["title"],
            "url": args.url,
            "duration": video_info["duration"],
            "channel": video_info.get("channel", ""),
        },
        "ai_model": model if use_ai else None, "scan": scan, "timing_source": timing_source,
        "request": {"brief": args.request, "count": max_clips, "min_seconds": min_clip,
                    "max_seconds": max_clip, "quality": quality, "vertical": vertical_mode},
        "clips": clips,
        "bandwidth_saved_pct": round(saved_pct, 1) if video_dur > 0 else 0,
    }
    os.makedirs(output_dir, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    console.print(f"\n📋 Report: [cyan]{report_path}[/cyan]")


if __name__ == "__main__":
    main()
