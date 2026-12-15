"""Timed speech, local ASR and reference-style subtitle rendering."""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from functools import lru_cache
from html import unescape

from analyzer import parse_time, format_time
from downloader import get_ffmpeg_path, YTDLP, _js_runtime_args
from reframer import probe_video


def distribute(text, start, end):
    parts = unescape(text).split()
    step = (end - start) / max(1, len(parts))
    return [(start+i*step, start+(i+1)*step, w) for i, w in enumerate(parts)] if step > 0 else []


def read_words(path):
    words = []
    if path.endswith(".json3"):
        events = json.loads(Path(path).read_text(encoding="utf-8-sig")).get("events", [])
        for i, event in enumerate(events):
            start = event.get("tStartMs", 0)
            segs = [s for s in event.get("segs", []) if s.get("utf8", "").strip()]
            if not segs:
                continue
            stop = start + event.get("dDurationMs", 3000)
            if i+1 < len(events):
                nxt = events[i+1].get("tStartMs", stop)
                if nxt > start + segs[-1].get("tOffsetMs", 0):
                    stop = min(stop, nxt)
            if not any(s.get("tOffsetMs") for s in segs):
                words.extend(distribute("".join(s["utf8"] for s in event["segs"]), start/1000, stop/1000))
                continue
            for j, s in enumerate(segs):
                a = start+s.get("tOffsetMs", 0)
                b = start+segs[j+1].get("tOffsetMs", 0) if j+1 < len(segs) else min(stop, a+650)
                words.extend(distribute(s["utf8"], a/1000, max(a+10, b)/1000))
    else:
        for block in re.split(r"\n\s*\n", Path(path).read_text(encoding="utf-8-sig")):
            m = re.search(r"([\d:.]+) --> ([\d:.]+).*\n([\s\S]+)", block)
            if m:
                parts = re.sub("<[^>]+>", "", m[3]).split()
                for n in range(min(len(words),len(parts)), 0, -1):
                    if [w[2] for w in words[-n:]] == parts[:n]:
                        parts = parts[n:]
                        break
                words.extend(distribute(" ".join(parts), parse_time(m[1]), parse_time(m[2])))
    return sorted(words)


@lru_cache(maxsize=2)
def model(name):
    libs = Path(__file__).parent / ".venv" / "libs"
    if libs.exists():
        sys.path.append(str(libs))
    from faster_whisper import WhisperModel
    local = Path(__file__).parent / ".venv" / ("whisper-" + name)
    return WhisperModel(str(local) if local.is_dir() else name, device="cpu", compute_type="int8")


def transcribe(path, name="base", language=None):
    import numpy as np
    audio = subprocess.check_output([get_ffmpeg_path(), "-v", "error", "-i", str(path), "-vn",
                                     "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
    segments, _ = model(name).transcribe(np.frombuffer(audio, dtype=np.float32), word_timestamps=True, language=language,
                                          vad_filter=True, beam_size=3)
    return [(w.start, w.end, w.word.strip()) for seg in segments for w in seg.words or []
            if w.end > w.start and w.word.strip()]


def remote_speech(url, name, language):
    with tempfile.TemporaryDirectory() as td:
        dest = str(Path(td)/"speech.%(ext)s")
        subprocess.run([*YTDLP, *_js_runtime_args(), "--no-playlist", "-f", "bestaudio/best",
                        "-o", dest, url], check=True)
        return transcribe(next(Path(td).glob("speech.*")), name, language)


def transcript_text(words):
    return "\n".join(f"[{format_time(words[i][0])}] " + " ".join(w[2] for w in words[i:i+8])
                     for i in range(0,len(words),8))


def stamp(t):
    m, cs = divmod(round(max(0,t)*100), 6000)
    return f"{m//60}:{m%60:02d}:{cs//100:02d}.{cs%100:02d}"


def phrases(words, limit):
    group = []
    for w in words:
        if group and (len(group) >= 5 or sum(len(x[2])+1 for x in group)+len(w[2]) > limit
                      or w[0]-group[-1][1] > .4 or re.search(r"[.!?]$",group[-1][2])):
            yield group
            group = []
        group.append(w)
    if group:
        yield group


def ass(words, width, height):
    vertical = width < height
    size = round(min(width*.078, height*.072))
    margin = round(height*(.16 if vertical else .053))
    out = [f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Main,Impact,{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H70000000,0,0,0,0,85,100,0,0,1,{max(1,size*.065):.2f},{size*.04:.2f},2,{width//20},{width//20},{margin},1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"""]
    groups = list(phrases(words, 19 if vertical else 34))
    for g, group in enumerate(groups):
        for i,(a,b,_) in enumerate(group):
            if i+1 < len(group):
                b = group[i+1][0]
            elif g+1 < len(groups):
                b = min(b+.09,groups[g+1][0][0])
            if b <= a:
                continue
            parts = [re.sub(r"[{}\\\r\n]", "", w[2]) for w in group]
            parts[i] = r"{\c&H00DEFF&\fs" + str(round(size*1.42)) + "}" + parts[i] + r"{\rMain}"
            out.append(f"Dialogue: 0,{stamp(a)},{stamp(b)},Main,,0,0,0,,{' '.join(parts)}")
    return "\n".join(out)+"\n"


def burn(src, dest, words):
    ff = str(Path(get_ffmpeg_path()).resolve()) if Path(get_ffmpeg_path()).exists() else get_ffmpeg_path()
    info = probe_video(str(src),ff)
    if not words:
        raise ValueError("No timed speech to caption")
    with tempfile.TemporaryDirectory() as td:
        Path(td,"words.ass").write_text(ass(words,info["width"],info["height"]),encoding="utf8")
        subprocess.run([ff,"-nostdin","-v","error","-y","-i",str(Path(src).resolve()),"-vf","ass=words.ass",
                        "-c:v","libx264","-crf","17","-preset","veryfast","-pix_fmt","yuv420p","-c:a","aac",
                        "-b:a","192k","-movflags","+faststart","render.mp4"],cwd=td,check=True)
        check = probe_video(str(Path(td,"render.mp4")),ff)
        if abs(check["duration"]-info["duration"]) > .35 or any(check[k]!=info[k] for k in ("width","height")):
            raise RuntimeError("Caption render failed duration or frame size check")
        import shutil
        shutil.move(str(Path(td,"render.mp4")),str(dest))

def refine_audio(clip, origin, low, high, name, language, available_start, available_end):
    """Trim a buffered section to the nearest usable spoken boundaries."""
    from selection import select, timestamp
    src = Path(clip["file_path"])
    ff = get_ffmpeg_path()
    length = probe_video(str(src),ff)["duration"]
    start = parse_time(clip["start_time"])-origin
    end = parse_time(clip["end_time"])-origin
    words = []
    try:
        words = transcribe(src,name,language)
        eligible = [(a,b,t) for a,b,t in words if a+origin>=available_start and b+origin<=available_end]
        refined = select(eligible,[dict(start_time=timestamp(start),end_time=timestamp(end))],
                         1,low,high,length,fill=False)
        if refined and refined[0]["boundary"] in ("sentence","pause"):
            a,b = [parse_time(refined[0][key]) for key in ("start_time","end_time")]
            if a+origin>=available_start and b+origin<=available_end:
                start,end = a,b
                clip["boundary"] = "audio "+refined[0]["boundary"]
    except Exception as exc:
        clip["timing_warning"] = str(exc)[:160]
    with tempfile.TemporaryDirectory(dir=src.parent) as folder:
        dest = Path(folder)/"trim.mp4"
        subprocess.run([ff,"-nostdin","-v","error","-ss",str(start),"-i",str(src),"-t",str(end-start),
                        "-c:v","libx264","-preset","veryfast","-crf","16","-c:a","aac","-b:a","192k",
                        "-movflags","+faststart",str(dest)],check=True)
        if abs(probe_video(str(dest),ff)["duration"]-(end-start))>.35:
            raise RuntimeError("Speech trim length mismatch")
        dest.replace(src)
    clip.update(start_time=timestamp(start+origin),end_time=timestamp(end+origin),duration_seconds=round(end-start,3))
    return [(max(0,a-start),min(b,end)-start,t) for a,b,t in words if start<=(a+b)/2<end]
