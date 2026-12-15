"""Local browser interface for clipper.py. No remote hosting or publishing."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, unquote, quote
import uuid
import webbrowser

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "clips"
WEB = ROOT / "studio"
ALLOWED = {
    "quality": ("480p", "720p", "1080p", "1440p", "2160p", "best"),
    "vertical": ("scene", "blur", "off", "stack", "track", "center"),
    "subtitles": ("auto", "off", "whisper"),
    "whisper-model": ("tiny", "base", "small", "medium", "large-v3"),
}
lock = threading.Lock()
current = {"state": "idle"}
process = None


def build_args(data, src, local):
    cmd = [sys.executable, "-u", str(ROOT/"clipper.py"), src, "--output-dir", str(OUTPUT), "--no-upload"]
    if local:
        cmd.append("--caption-only")
    else:
        url = urlsplit(src)
        if url.scheme != "https" or url.hostname not in ("youtube.com", "youtu.be", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
            raise ValueError("Enter a YouTube link starting with https://")
        brief = str(data.get("request", "")).strip()
        if brief:
            cmd.append("--request="+brief[:1000])
        for key in ("clips","min-duration","max-duration"):
            if data.get(key):
                n = int(data[key])
                if n <= 0:
                    raise ValueError("Count and duration must be positive.")
                cmd += ["--"+key, str(n)]
        if data.get("min-duration") and data.get("max-duration") and int(data["min-duration"])>int(data["max-duration"]):
            raise ValueError("Minimum duration exceeds maximum.")
        if data.get("engine") == "local":
            cmd.append("--local")
        if data.get("engine") == "ai":
            cmd.append("--ai-only")
        if data.get("full"):
            cmd.append("--no-heatmap")
    for key, choices in ALLOWED.items():
        if data.get(key) and (not local or key=="whisper-model"):
            if data[key] not in choices:
                raise ValueError("Invalid "+key)
            cmd += ["--"+key, data[key]]
    if data.get("language"):
        if not re.fullmatch("[a-z]{2,3}", data["language"]):
            raise ValueError("Use a language code like en or hi.")
        cmd += ["--language",data["language"]]
    return cmd


def videos():
    OUTPUT.mkdir(exist_ok=True)
    return {p.name:p for p in OUTPUT.glob("*.mp4") if p.is_file() and not p.is_symlink() and p.stat().st_size}


def run(cmd, tmp, before):
    global process
    try:
        with lock:
            if current["state"]=="stopping":
                current.update(state="cancelled")
                return
            process = subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                       encoding="utf8",errors="replace",env=dict(os.environ,PYTHONUTF8="1",NO_COLOR="1"),
                                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            current.update(state="running",message="Listening to audio" if tmp else "Reading video information")
        reason = ""
        for line in process.stdout:
            line = line.strip()
            if not line:
                continue
            if any(x in line.lower() for x in ("error","failed","no usable","no speech","not found")):
                reason = re.sub(r"sk-[\w-]+","[redacted]",line)[:200]
            for token, label in (("Step 1:", "Reading video information"), ("Step 2:", "Getting speech timings"),
                                 ("Step 3:", "Selecting moments"), ("Step 4:", "Downloading clips"),
                                 ("Step 4b:", "Framing video"), ("Rendering captions", "Rendering captions")):
                if token in line:
                    with lock:
                        current.update(message=label)
        code = process.wait()
        added = set(videos())-before
        if not tmp:
            reports = sorted(OUTPUT.glob("clip_report*.json"),key=lambda p:p.stat().st_mtime)
            if reports and reports[-1].stat().st_mtime >= current["started"]:
                clips = json.loads(reports[-1].read_text(encoding="utf8"))["clips"]
                added = {Path(c["file_path"]).name for c in clips if c.get("status")=="success"} & added
            else:
                added = set()
        with lock:
            if current["state"]=="stopping":
                current.update(state="cancelled",message="Processing stopped")
            elif not code and added:
                current.update(state="done",message="Ready to watch",files=sorted(added))
            else:
                current.update(state="error",message=reason or "No clips exported. Check the source and duration settings.")
    except Exception as exc:
        with lock:
            current.update(state="error",message=str(exc)[:180])
    finally:
        if tmp:
            tmp.cleanup()


def thumb(path):
    import cv2
    video = cv2.VideoCapture(str(path))
    try:
        video.set(cv2.CAP_PROP_POS_FRAMES, int(video.get(7)*.33))
        ok, frame = video.read()
        if not ok:
            raise ValueError("Preview unavailable")
        h,w = frame.shape[:2]
        frame = cv2.resize(frame,(round(600*w/max(w,h)),round(600*h/max(w,h))))
        return cv2.imencode(".jpg",frame)[1].tobytes()
    finally:
        video.release()


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def allowed(self):
        hosts = {f"{h}:{self.server.server_port}" for h in ("127.0.0.1","localhost")}
        host = self.headers.get("Host")
        return host in hosts and self.headers.get("Origin") in (None,"http://"+host)

    def send(self, body, mime="application/json", code=200):
        if mime=="application/json":
            body=json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Content-Security-Policy","default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def media(self,path,download):
        n = path.stat().st_size
        start,end = 0,n-1
        requested=self.headers.get("Range")
        if requested:
            m=re.fullmatch(r"bytes=(\d+)-(\d*)",requested)
            if not m:
                return self.send_error(416)
            start,end=int(m[1]),min(end,int(m[2] or end))
            if start>end:
                return self.send_error(416)
        self.send_response(206 if requested else 200)
        self.send_header("Content-Type","video/mp4")
        self.send_header("Accept-Ranges","bytes")
        self.send_header("Content-Length",str(end-start+1))
        if requested:
            self.send_header("Content-Range",f"bytes {start}-{end}/{n}")
        if download:
            self.send_header("Content-Disposition","attachment; filename*=UTF-8''"+quote(path.name))
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            while start<=end:
                chunk=f.read(min(256*1024,end-start+1))
                if not chunk:
                    break
                self.wfile.write(chunk)
                start+=len(chunk)

    def do_GET(self):
        if not self.allowed():
            return self.send_error(403)
        route=urlsplit(self.path).path
        try:
            if route=="/api/status":
                with lock:
                    return self.send(current.copy())
            if route=="/api/library":
                files=sorted(videos().values(),key=lambda p:p.stat().st_mtime,reverse=True)
                return self.send([dict(name=p.name,size=p.stat().st_size,modified=p.stat().st_mtime) for p in files])
            kind,_,name=route[1:].partition("/")
            if kind in ("media","download","thumb"):
                path=videos().get(unquote(name))
                if not path:
                    return self.send_error(404)
                if kind=="thumb":
                    return self.send(thumb(path),"image/jpeg")
                return self.media(path,kind=="download")
            if route in ("/","/app.js","/style.css"):
                file=WEB/("index.html" if route=="/" else route[1:])
                return self.send(file.read_bytes(),{"/":"text/html; charset=utf-8","/app.js":"text/javascript","/style.css":"text/css"}[route])
            self.send_error(404)
        except (ConnectionError,BrokenPipeError):
            pass
        except (ValueError,OSError):
            self.send_error(404)

    def do_POST(self):
        if not self.allowed() or self.headers.get("X-Clipper")!="studio":
            return self.send_error(403)
        if self.path=="/api/stop":
            with lock:
                if current["state"]=="running" and process and process.poll() is None:
                    current.update(state="stopping",message="Stopping")
                    if os.name=="nt":
                        subprocess.Popen(["taskkill","/F","/T","/PID",str(process.pid)],creationflags=subprocess.CREATE_NO_WINDOW)
                    else:
                        process.terminate()
            return self.send({})
        if self.path!="/api/run":
            return self.send_error(404)
        with lock:
            if current["state"] in ("running","loading","stopping"):
                return self.send({"error":"Another job is in progress."},code=409)
            current.clear()
            current.update(state="loading",message="Preparing source",started=time.time())
        tmp=None
        try:
            size=int(self.headers.get("Content-Length",0))
            data=json.loads(unquote(self.headers.get("X-Options","{}")))
            if not isinstance(data,dict):
                raise ValueError("Invalid options")
            src=str(data.get("url","")).strip()
            if data.get("file"):
                if not size or size>shutil.disk_usage(ROOT).free:
                    raise ValueError("Empty video or insufficient disk space.")
                ext=Path(data["file"]).suffix.lower()
                if ext not in (".mp4",".mov",".webm",".mkv",".avi",".m4v"):
                    raise ValueError("Choose an MP4, MOV, WebM, MKV, AVI or M4V.")
                tmp=tempfile.TemporaryDirectory()
                src=str(Path(tmp.name)/("Video-"+uuid.uuid4().hex[:8]+ext))
                with open(src,"wb") as out:
                    while size:
                        part=self.rfile.read(min(size,1024*1024))
                        if not part:
                            raise ValueError("Transfer interrupted")
                        out.write(part)
                        size-=len(part)
            cmd=build_args(data,src,bool(tmp))
            threading.Thread(target=run,args=(cmd,tmp,set(videos())),daemon=True).start()
            self.send({"ok":True})
        except Exception as e:
            if tmp:
                tmp.cleanup()
            with lock:
                current.update(state="error",message=str(e)[:160])
            self.send({"error":str(e)[:160]},code=400)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--open",action="store_true")
    parser.add_argument("--port",type=int,default=8766)
    args=parser.parse_args()
    if args.open:
        from urllib.request import urlopen
        base = f"http://127.0.0.1:{args.port}/"
        try:
            with urlopen(base+"api/status",timeout=1) as reply:
                if "state" in json.load(reply):
                    webbrowser.open(base)
                    sys.exit(0)
        except (OSError,ValueError):
            pass
    server=ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    url=f"http://127.0.0.1:{server.server_port}/"
    print(url,flush=True)
    if args.open:
        webbrowser.open(url)
    server.serve_forever()
