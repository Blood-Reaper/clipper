"""
Horizontal → vertical (9:16) reframing for clips.

Modes
-----
auto    Picks the best layout for the clip:
          1. gameplay + corner facecam  → `stack`
          2. talking head               → `track`
          3. anything else              → `blur` (nothing is cut off)
stack   Gameplay on top, facecam below (the classic streamer Shorts layout).
        Needs a static facecam overlay with a detectable face; else → `blur`.
track   Follow the largest face with a smoothed virtual camera. If no face is
        found it falls back to a centre crop.
blur    Whole video fitted to the width, sitting on a blurred copy of itself
        (the "fit, don't crop" look). Never hides any part of the picture.
center  Plain centre crop (what you get from a naive crop — mostly for testing).
off     Leave the clip untouched.

Face tracking needs OpenCV (`opencv-python-headless`, 4.x). Without it, `auto`
simply uses `blur`.
"""
import os
import re
import subprocess
from typing import Optional

OUT_W, OUT_H = 1080, 1920
MODES = ("scene", "auto", "stack", "track", "blur", "center", "off")

SAMPLE_FPS = 2.0            # face-detection samples per second
MIN_DETECT_RATIO = 0.30     # below this share of frames with a face → not a "face" video
# Stacked layout (must add up to OUT_H)
GAME_H, CAM_H = 1152, 768
CAM_SAMPLES = 12            # frames sampled across the clip to look for a facecam
CAM_MIN_HIT_RATIO = 0.40    # share of sampled frames that must contain the face
CAM_MAX_FACE_HEIGHT = 0.30  # face taller than 30% of the frame = talking head, not a facecam
CAM_EDGE_ZONE = 0.30        # facecam face must sit within 30% of the left/right frame edge
EDGE_THRESHOLD = 60.0       # Sobel strength that counts as an overlay border
MIN_FACE_CONFIDENCE = 2.5   # Haar level-weight; real faces ≈ 4-10, false positives ≈ 1-2
MAX_KEYPOINTS = 50          # keeps the ffmpeg crop expression small
DEADZONE = 0.04             # camera holds still unless the face moves > this (fraction of frame width)


# ── Probing ─────────────────────────────────────────────────────

def probe_video(path: str, ffmpeg: str) -> dict:
    """Return {'width', 'height', 'duration'} by parsing `ffmpeg -i` (no ffprobe needed)."""
    r = subprocess.run([ffmpeg, "-hide_banner", "-i", path],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    err = r.stderr
    m = re.search(r"Video:.*?[,\s](\d{2,5})x(\d{2,5})", err)
    if not m:
        raise RuntimeError(f"Could not read video size of {path}")
    d = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", err)
    duration = (int(d.group(1)) * 3600 + int(d.group(2)) * 60 + float(d.group(3))) if d else 0.0
    return {"width": int(m.group(1)), "height": int(m.group(2)), "duration": duration}


# ── Face tracking ───────────────────────────────────────────────

def detect_face_samples(path: str, sample_fps: float = SAMPLE_FPS) -> Optional[list]:
    """
    Sample the clip and return [(time_s, face_center_x_fraction | None), ...].
    Returns None if OpenCV / the detector isn't available.
    """
    try:
        import cv2
    except ImportError:
        return None

    data = getattr(cv2, "data", None)
    if data is None:  # e.g. OpenCV 5.x wheels don't bundle the cascade files
        return None
    cascade = cv2.CascadeClassifier(os.path.join(data.haarcascades, "haarcascade_frontalface_default.xml"))
    if cascade.empty():
        return None

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(fps / sample_fps)))

    samples, idx = [], 0
    try:
        while cap.grab():
            if idx % stride == 0:
                ok, frame = cap.retrieve()
                if ok:
                    samples.append((idx / fps, _best_face_cx(cv2, cascade, frame)))
            idx += 1
    finally:
        cap.release()
    return samples


def _load_cascade(cv2):
    data = getattr(cv2, "data", None)
    if data is None:  # e.g. OpenCV 5.x wheels don't bundle the cascade files
        return None
    cascade = cv2.CascadeClassifier(os.path.join(data.haarcascades, "haarcascade_frontalface_default.xml"))
    return None if cascade.empty() else cascade


def _best_face(cv2, cascade, frame, max_w: int = 640, min_frac: float = 0.06):
    """
    Most *confident* face as (confidence, (x, y, w, h)) with coordinates
    normalised to 0-1, or None. (Largest-box picks false positives.)
    """
    h, w = frame.shape[:2]
    if w > max_w:
        frame = cv2.resize(frame, (max_w, int(h * max_w / w)))
        h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces, _, weights = cascade.detectMultiScale3(
        gray, scaleFactor=1.1, minNeighbors=6,
        minSize=(max(24, int(min_frac * h)),) * 2, outputRejectLevels=True,
    )
    best = None
    for (x, y, fw, fh), conf in zip(faces, weights):
        if conf >= MIN_FACE_CONFIDENCE and (best is None or conf > best[0]):
            best = (float(conf), (x / w, y / h, fw / w, fh / h))
    return best


def _best_face_cx(cv2, cascade, frame) -> Optional[float]:
    """Centre-x (0-1) of the most confident face, or None."""
    best = _best_face(cv2, cascade, frame)
    return None if best is None else best[1][0] + best[1][2] / 2


def smooth_track(samples: list, min_ratio: float = MIN_DETECT_RATIO) -> Optional[list]:
    """
    Turn noisy per-sample detections into a stable virtual-camera path:
    [(t, centre_x_fraction), ...] — or None when there are too few detections.
    """
    if not samples:
        return None
    found = [(t, cx) for t, cx in samples if cx is not None]
    if len(found) / len(samples) < min_ratio or not found:
        return None

    # 1. fill gaps by linear interpolation (hold at the ends)
    filled = [(t, _interp(t, found)) for t, _ in samples]
    # 2. median filter (kills single-frame false positives)
    xs = [cx for _, cx in filled]
    med = [sorted(xs[max(0, i - 2): i + 3])[len(xs[max(0, i - 2): i + 3]) // 2] for i in range(len(xs))]
    # 3. virtual camera: stay put inside a dead-zone; once the subject leaves it,
    #    re-centre so the subject sits just inside the zone (no lag, no jitter).
    cam, path = med[0], []
    for (t, _), target in zip(filled, med):
        if abs(target - cam) > DEADZONE:
            cam = target - (DEADZONE * 0.5 if target > cam else -DEADZONE * 0.5)
        path.append((t, cam))
    return path


def _interp(t: float, pts: list) -> float:
    if t <= pts[0][0]:
        return pts[0][1]
    for (t0, x0), (t1, x1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            return x0 if t1 == t0 else x0 + (x1 - x0) * (t - t0) / (t1 - t0)
    return pts[-1][1]


def _simplify(pts: list, tol: float) -> list:
    """Ramer–Douglas–Peucker on (t, x): drop points that lie within `tol` of a straight line."""
    if len(pts) < 3:
        return pts
    (t0, x0), (t1, x1) = pts[0], pts[-1]
    worst_i, worst_d = 0, -1.0
    for i in range(1, len(pts) - 1):
        t, x = pts[i]
        line_x = x0 if t1 == t0 else x0 + (x1 - x0) * (t - t0) / (t1 - t0)
        if abs(x - line_x) > worst_d:
            worst_i, worst_d = i, abs(x - line_x)
    if worst_d <= tol:
        return [pts[0], pts[-1]]
    return _simplify(pts[: worst_i + 1], tol)[:-1] + _simplify(pts[worst_i:], tol)


def crop_x_expression(path: list, src_w: int, crop_w: int) -> str:
    """
    Build an ffmpeg expression (function of `t`) giving the crop's left edge,
    piecewise-linear between keypoints, clamped inside the frame.
    """
    max_x = src_w - crop_w
    pts = [(t, min(max(cx * src_w - crop_w / 2, 0.0), float(max_x))) for t, cx in path]
    tol = 1.0
    simplified = _simplify(pts, tol)
    while len(simplified) > MAX_KEYPOINTS:
        tol *= 1.5
        simplified = _simplify(pts, tol)
    pts = simplified
    if len(pts) == 1 or (len(pts) == 2 and abs(pts[0][1] - pts[1][1]) < 0.5):
        return f"{pts[0][1]:.1f}"

    expr = f"{pts[-1][1]:.1f}"
    for (t0, x0), (t1, x1) in reversed(list(zip(pts, pts[1:]))):
        expr = (f"if(lt(t,{t1:.2f}),{x0:.1f}+({x1 - x0:.1f})*(t-{t0:.2f})/{t1 - t0:.2f},{expr})")
    return f"if(lt(t,{pts[0][0]:.2f}),{pts[0][1]:.1f},{expr})"


# ── Facecam detection (gameplay + corner webcam) ────────────────

def detect_facecam(path: str, info: dict, samples: int = CAM_SAMPLES) -> Optional[dict]:
    """
    Look for a streamer-style facecam: a face that is small, static, and sits
    toward an edge/corner of the frame (not a big centred talking head).

    Returns {'box': (x, y, w, h), 'face': (x, y, w, h), 'refined': bool, 'hits': n}
    in source pixels, or None.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    cascade = _load_cascade(cv2)
    if cascade is None:
        return None
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total < 2:
        cap.release()
        return None

    W, H = info["width"], info["height"]
    faces, grays = [], []
    try:
        for k in range(samples):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(total * (0.05 + 0.9 * k / max(1, samples - 1))))
            ok, frame = cap.read()
            if not ok:
                continue
            grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            f = _best_face(cv2, cascade, frame, max_w=960, min_frac=0.04)
            if f:
                faces.append(f[1])
    finally:
        cap.release()

    if not grays or len(faces) / len(grays) < CAM_MIN_HIT_RATIO:
        return None
    arr = np.array(faces)
    cxs, cys = arr[:, 0] + arr[:, 2] / 2, arr[:, 1] + arr[:, 3] / 2
    if np.std(cxs) > 0.04 or np.std(cys) > 0.06:        # a facecam doesn't wander
        return None
    mcx, mcy, mfh = float(np.median(cxs)), float(np.median(cys)), float(np.median(arr[:, 3]))
    if mfh > CAM_MAX_FACE_HEIGHT:                       # big face = talking head
        return None
    if min(mcx, 1 - mcx) > CAM_EDGE_ZONE:               # webcams live in a corner/side; a head up top-centre is not one
        return None

    med = np.median(arr, axis=0)
    face = (med[0] * W, med[1] * H, med[2] * W, med[3] * H)
    still = np.median(np.stack(grays), axis=0).astype(np.uint8)  # moving game blurs away, overlay stays
    box, refined = _refine_cam_box(cv2, np, still, face, W, H)
    return {"box": box, "face": face, "refined": refined, "hits": len(faces)}


def _refine_cam_box(cv2, np, gray, face, W: int, H: int):
    """
    Find the overlay's rectangle by walking outward from the face until a long,
    straight, high-contrast line (the overlay border) or the frame edge is hit.
    Falls back to a generous box around the face when no border is found.
    """
    fx, fy, fw, fh = face
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    y0, y1 = int(fy), int(min(H, fy + fh))
    x0, x1 = int(fx), int(min(W, fx + fw))
    col = (gx[y0:y1, :] > EDGE_THRESHOLD).mean(axis=0)   # vertical lines crossing the face's rows
    row = (gy[:, x0:x1] > EDGE_THRESHOLD).mean(axis=1)   # horizontal lines crossing the face's columns

    def walk(frac, start, direction, size, limit):
        for d in range(max(2, int(0.2 * size)), int(2.6 * size)):
            c = int(start + direction * d)
            if c <= 1 or c >= len(frac) - 2:
                return limit, True                        # flush with the frame edge
            if frac[c] >= 0.8:
                return c - direction * 3, True            # step inside the border line
        return None, False

    found = 0
    edges = []
    for frac, start, direction, size, limit, default in (
        (col, fx, -1, fw, 0, fx - 0.9 * fw),
        (col, fx + fw, 1, fw, W, fx + fw + 0.9 * fw),
        (row, fy, -1, fh, 0, fy - 0.9 * fh),
        (row, fy + fh, 1, fh, H, fy + fh + 0.9 * fh),
    ):
        e, ok = walk(frac, start, direction, size, limit)
        found += ok
        edges.append(e if ok else min(max(default, 0), W if frac is col else H))
    left, right, top, bottom = edges
    box = (left, top, right - left, bottom - top)
    if box[2] < 1.2 * fw or box[3] < 1.2 * fh:            # nonsense → heuristic box
        left, right = max(0, fx - 0.9 * fw), min(W, fx + fw + 0.9 * fw)
        top, bottom = max(0, fy - 0.9 * fh), min(H, fy + fh + 0.9 * fh)
        return (left, top, right - left, bottom - top), False
    return box, found >= 3


def _cam_crop(cam: dict) -> tuple:
    """Crop (x, y, w, h) that fits the facecam panel's aspect *inside* the overlay, centred on the face."""
    bx, by, bw, bh = cam["box"]
    fx, fy, fw, fh = cam["face"]
    aspect = OUT_W / CAM_H
    if bw / bh > aspect:                                  # overlay too wide → trim sides
        cw, ch = bh * aspect, bh
    else:                                                 # too tall → trim top/bottom
        cw, ch = bw, bw / aspect
    cx = min(max(fx + fw / 2 - cw / 2, bx), bx + bw - cw)
    cy = min(max(fy + fh / 2 - ch / 2, by), by + bh - ch)
    return _even(cx), _even(cy), max(2, _even(cw)), max(2, _even(ch))


def _game_crop(info: dict, cam: dict) -> tuple:
    """Crop (x, y, w, h) of the gameplay at the panel's aspect, shifted away from the facecam."""
    W, H = info["width"], info["height"]
    aspect = OUT_W / GAME_H
    gw, gh = (H * aspect, H) if H * aspect <= W else (W, W / aspect)
    x = (W - gw) / 2
    bx, _, bw, _ = cam["box"]
    m = 12   # margin: the detected box sits just inside the overlay's border line, so clear that too
    if bx + bw / 2 < W / 2 and x < bx + bw + m:           # cam on the left → push crop right of it
        x = min(bx + bw + m, W - gw)
    elif bx + bw / 2 >= W / 2 and x + gw > bx - m:        # cam on the right → push crop left of it
        x = max(bx - m - gw, 0)
    return _even(x), _even((H - gh) / 2), _even(gw), _even(gh)


def stack_filter(info: dict, cam: dict, game: str = "crop") -> str:
    """Gameplay panel on top, facecam panel below → 1080x1920."""
    cx, cy, cw, ch = _cam_crop(cam)
    if game == "fit":                                     # whole game frame, blurred fill (cam stays visible in it)
        game_chain = (
            f"[g]split=2[gb][gf];"
            f"[gb]scale={OUT_W}:{GAME_H}:force_original_aspect_ratio=increase,crop={OUT_W}:{GAME_H},"
            f"boxblur=25:5,eq=brightness=-0.08[gbb];"
            f"[gf]scale={OUT_W}:-2:flags=lanczos[gfs];"
            f"[gbb][gfs]overlay=(W-w)/2:(H-h)/2[gs];"
        )
    else:
        gx, gy, gw, gh = _game_crop(info, cam)
        game_chain = f"[g]crop={gw}:{gh}:{gx}:{gy},scale={OUT_W}:{GAME_H}:flags=lanczos[gs];"
    return (
        f"split=2[g][c];{game_chain}"
        f"[c]crop={cw}:{ch}:{cx}:{cy},scale={OUT_W}:{CAM_H}:flags=lanczos[cs];"
        f"[gs][cs]vstack=inputs=2,setsar=1"
    )


# ── ffmpeg filter builders ──────────────────────────────────────

def _even(n: float) -> int:
    return int(n) // 2 * 2


def _scale_tail() -> str:
    return f"scale={OUT_W}:{OUT_H}:flags=lanczos,setsar=1"


def blur_filter() -> str:
    """Whole frame, fitted to width over a blurred, zoomed copy of itself."""
    return (
        f"split=2[bg][fg];"
        f"[bg]scale={OUT_W}:{OUT_H}:force_original_aspect_ratio=increase,"
        f"crop={OUT_W}:{OUT_H},boxblur=25:5,eq=brightness=-0.08[bgb];"
        f"[fg]scale={OUT_W}:-2:flags=lanczos[fgs];"
        f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1"
    )


def crop_filter(src_w: int, src_h: int, x_expr: Optional[str] = None) -> str:
    crop_w = _even(src_h * 9 / 16)
    x = x_expr if x_expr is not None else f"{(src_w - crop_w) // 2}"
    return f"crop=w={crop_w}:h={src_h}:x='{x}':y=0,{_scale_tail()}"


# ── Public API ──────────────────────────────────────────────────

def plan_reframe(path: str, info: dict, mode: str = "auto", stack_game: str = "crop") -> dict:
    """
    Decide how to reframe. Returns {'mode_used', 'filter', 'note'} or
    {'mode_used': 'skip', ...} if the clip is already vertical / mode is off.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    w, h = info["width"], info["height"]

    if mode == "off":
        return {"mode_used": "skip", "filter": None, "note": "reframing disabled"}
    if w / h <= 9 / 16 + 0.01:
        return {"mode_used": "skip", "filter": None, "note": "already vertical"}
    if mode == "scene":
        return scene_plan(path,info,stack_game)
    if mode == "blur":
        return {"mode_used": "blur", "filter": blur_filter(), "note": "full frame on blurred background"}
    if mode == "center":
        return {"mode_used": "center", "filter": crop_filter(w, h), "note": "centre crop"}

    # auto / stack → gameplay + facecam?
    if mode in ("auto", "stack"):
        cam = detect_facecam(path, info)
        if cam:
            return {"mode_used": "stack", "filter": stack_filter(info, cam, stack_game),
                    "note": f"gameplay + facecam ({'edges found' if cam['refined'] else 'estimated box'})"}
        if mode == "stack":
            return {"mode_used": "blur", "filter": blur_filter(),
                    "note": "no facecam found → full frame on blurred background"}

    # auto / track → try the face
    samples = detect_face_samples(path)
    track = smooth_track(samples) if samples else None
    if track:
        crop_w = _even(h * 9 / 16)
        return {"mode_used": "track", "filter": crop_filter(w, h, crop_x_expression(track, w, crop_w)),
                "note": f"following face ({sum(1 for _, c in samples if c is not None)}/{len(samples)} samples)"}
    if mode == "track":
        return {"mode_used": "center", "filter": crop_filter(w, h), "note": "no face found → centre crop"}
    return {"mode_used": "blur", "filter": blur_filter(),
            "note": "no reliable face → full frame on blurred background"}


def reframe_clip(path: str, output_path: Optional[str] = None, mode: str = "auto",
                 ffmpeg: Optional[str] = None, stack_game: str = "crop", quality: str = "1080p") -> dict:
    """
    Convert a horizontal clip to 1080x1920. Returns
    {'path': <final file>, 'mode_used': str, 'note': str}.
    If nothing needs doing, `path` is the original file.
    """
    if ffmpeg is None:
        from downloader import get_ffmpeg_path
        ffmpeg = get_ffmpeg_path()

    info = probe_video(path, ffmpeg)
    plan = plan_reframe(path, info, mode, stack_game)
    if plan["filter"] is None:
        return {"path": path, "mode_used": plan["mode_used"], "note": plan["note"]}

    if output_path is None:
        base, _ = os.path.splitext(path)
        output_path = f"{base}_vertical.mp4"

    if quality in ("480p", "720p"):
        width = int(quality[:-1])
        plan["filter"] += f",scale={width}:{_even(width * 16 / 9)},setsar=1"
    is_graph = plan["mode_used"] in ("blur", "stack", "scene")
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", path]
    cmd += ["-filter_complex", plan["filter"]] if is_graph else ["-vf", plan["filter"]]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", output_path]

    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not os.path.exists(output_path):
        raise RuntimeError(f"ffmpeg reframe failed: {r.stderr[-400:]}")
    return {"path": output_path, "mode_used": plan["mode_used"], "note": plan["note"]}

def scene_plan(path, info, stack_game="fit"):
    """Sample shots and retain the full frame when a crop could discard context."""
    try:
        import cv2
    except ImportError:
        return plan_reframe(path, info, "blur")
    cascade = _load_cascade(cv2)
    if cascade is None:
        return plan_reframe(path, info, "blur")
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    stride = max(1, round(fps/3))
    shots, previous, frame_no = [[]], None, 0
    try:
        while cap.grab():
            frame_no += 1
            if (frame_no-1)%stride:
                continue
            ok, image = cap.retrieve()
            if not ok:
                continue
            gray = cv2.cvtColor(cv2.resize(image,(512,round(512*info["height"]/info["width"]))),cv2.COLOR_BGR2GRAY)
            h,w = gray.shape
            thumb = cv2.resize(gray,(64,36))
            if previous is not None and cv2.absdiff(thumb,previous).mean()>32 and cv2.compareHist(
                    cv2.calcHist([thumb],[0],None,[32],[0,256]),
                    cv2.calcHist([previous],[0],None,[32],[0,256]),cv2.HISTCMP_BHATTACHARYYA)>.19:
                shots.append([])
            previous = thumb
            faces = cascade.detectMultiScale(gray,1.1,6,minSize=(max(24,int(.14*h)),)*2)
            centers = sorted((x+fw/2)/w for x,y,fw,fh in faces if fw<=.52*h)
            # Lots of aligned text-sized components outside the subject suggest a slide.
            _,_,boxes,_ = cv2.connectedComponentsWithStats(cv2.Canny(gray,60,160))
            letters = sum(2<=bw<=22 and 4<=bh<=18 and area>7 and
                          all(abs(x/w-c)>.17 for c in centers) for x,y,bw,bh,area in boxes[1:])
            shots[-1].append(((frame_no-1)/fps,centers if letters<33 else [],thumb))
    finally:
        cap.release()
    solo,duo,track,pairs = [],[],[],[]
    for index,shot in enumerate(shots):
        if len(shot)<3:
            continue
        a = shot[0][0]
        b = shots[index+1][0][0] if index+1<len(shots) else info["duration"]
        if max(cv2.absdiff(shot[0][2],f).mean() for t,cs,f in shot)<.85:
            continue
        singles = [(t,cs[0]) for t,cs,f in shot if len(cs)==1]
        doubles = [(t,cs) for t,cs,f in shot if len(cs)==2 and cs[1]-cs[0]>.24]
        if len(doubles)>=.70*len(shot):
            duo.append((a,b))
            pairs.extend(doubles)
        elif len(singles)>=.70*len(shot):
            solo.append((a,b))
            track.extend(singles)
    if not duo and info["width"]/info["height"]>1.35 and len(shots)==1:
        cam = detect_facecam(path, info)
        if cam and cam.get("refined"):
            return dict(mode_used="stack",filter=stack_filter(info,cam,stack_game),note="facecam and gameplay")
    if not solo and not duo:
        return plan_reframe(path,info,"blur")
    w,h = info["width"],info["height"]
    if len(solo)+len(duo)>80:
        return plan_reframe(path,info,"blur")
    def active(ranges):
        return "+".join(f"between(t,{a:.3f},{b:.3f})" for a,b in ranges)
    labels = ["base"] + (["one"] if solo else []) + (["two"] if duo else [])
    filters = [f"split={len(labels)}"+"".join(f"[{x}]" for x in labels),
               "[base]"+blur_filter()+"[full]"]
    last = "full"
    if solo:
        expr = crop_x_expression(smooth_track(track) or track,w,_even(h*9/16))
        filters += ["[one]"+crop_filter(w,h,expr)+"[single]",
                    f"[full][single]overlay=enable='{active(solo)}'[solo]"]
        last = "solo"
    if duo:
        cw = _even(min(w,h*9/8))
        ch = _even(cw*8/9)
        filters.append("[two]split=2[left][right]")
        for i,side in enumerate(("left","right")):
            pts = [(t,cs[i]) for t,cs in pairs]
            expr = crop_x_expression(smooth_track(pts) or pts,w,cw)
            filters.append(f"[{side}]crop={cw}:{ch}:'{expr}':(ih-oh)/2,scale=1080:960,setsar=1[p{i}]")
        filters += ["[p0][p1]vstack=inputs=2[both]",
                    f"[{last}][both]overlay=enable='{active(duo)}'[duo]"]
        last = "duo"
    filters.append(f"[{last}]setsar=1")
    return dict(mode_used="scene",filter=";".join(filters),
                note=f"{len(shots)} shots, {len(solo)} tracked, {len(duo)} split, remaining full frame")
