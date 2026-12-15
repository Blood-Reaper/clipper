# Clipper

Run these from the clipper folder in PowerShell. Replace URL with a quoted YouTube link.

## Extract clips

```powershell
python clipper.py "URL" --request "10 shorts" --quality 1080p
python clipper.py "URL" --request "3 clips about the interview" --min-duration 2m --max-duration 5m --vertical off
python clipper.py "URL" --request "5 shorts about pricing" --vertical blur --quality 720p
```

Explicit flags take precedence over common English count, range and layout phrases. For precise requests use --clips, --min-duration, --max-duration and --vertical. Quality limits the source resolution. Vertical rendering goes up to 1080x1920. Source quality still limits detail.

- Auto mode uses scene detection. Try --vertical blur to always keep full slides, --vertical stack --stack-game fit for gaming, or --vertical off for original framing.
- Use --local for transcript-based selection without OpenRouter. Local selection scores keyword matches, punctuation and speech density. It can miss topic intent. Use --ai-only to prevent automatic local fill.
- The target count depends on the available speech and length constraints. Check selection, boundary, renders and scan in the numbered clip reports. Word-level cuts deserve review.
- Successful AI results are cached under the output folder in .analysis. A new output folder starts a fresh scan. --no-heatmap processes the entire transcript.
- Captioned files end in _captioned.mp4. Clean versions are retained. Run time and disk space increase with duration, count and resolution.

## Caption any local video

```powershell
python clipper.py "C:\Videos\interview.mp4" --caption-only
python clipper.py "C:\Videos\interview.mp4" --caption-only --language hi
python clipper.py "C:\Videos\interview.mp4" --caption-only --words "C:\Videos\interview_captioned.words.json"
```

Each timing row contains start seconds, end seconds and text. Correct names in the JSON and rerun against the clean video. The rendered captions are permanent. The local command preserves the source frame layout and does not use OpenRouter.

YouTube extraction uses available English captions by default. Use --language for another caption language, --subtitles whisper to transcribe source audio locally, or --subtitles off for clean exports only. Without usable captions the program downloads source audio for transcription. Some source captions only have phrase timing, so word positions are estimated. On unpunctuated cuts the program can fetch extra context and recheck speech with Whisper.

## Installation

Use Python with the dependencies in requirements.txt, FFmpeg with libass and the Impact font for the closest match. This workspace includes a local multilingual base model in .venv/whisper-base. Another machine or model size needs a first-run model download. --whisper-model small trades speed for transcription accuracy. The font may fall back for other scripts.

## Browser studio

Double-click **Start Clipper.cmd** to start the app at http://127.0.0.1:8766/ or reopen a running studio. Leave the server window running while editing. Close it after a job finishes to stop the local server.

1. Choose **Clip a video** for a YouTube URL, or **Add subtitles** to caption a local file without cutting it.
2. Open **Settings** for the request, count, duration in seconds, framing, quality and speech language. Processing options include local-only selection and the Whisper model.
3. Start processing, then check **My clips** for previews and downloads. The studio runs one job at a time and disables automatic publishing.

The server listens only on this computer. It reads MP4 exports from the clips folder. Closing the browser alone does not stop a running job.
