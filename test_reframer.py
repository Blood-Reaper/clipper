"""Tests for vertical reframing (uses real ffmpeg + OpenCV on synthetic clips)."""
import os
import shutil
import subprocess

import pytest

import reframer
from reframer import (
    blur_filter, crop_filter, crop_x_expression, plan_reframe, probe_video,
    reframe_clip, smooth_track,
)

try:
    import cv2
    import numpy as np
    from skimage import data as skdata
    HAVE_CV = hasattr(cv2, "data")
except Exception:  # pragma: no cover
    HAVE_CV = False


def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


FFMPEG = _ffmpeg()
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not available")
needs_cv = pytest.mark.skipif(not HAVE_CV, reason="OpenCV 4.x with face data not available")


# ── pure logic ──────────────────────────────────────────────────

def test_crop_expression_clamped_and_piecewise():
    path = [(0.0, 0.0), (1.0, 0.5), (2.0, 1.0)]       # face goes far-left → centre → far-right
    expr = crop_x_expression(path, src_w=1280, crop_w=404)
    assert "if(lt(t," in expr
    assert "0.0" in expr and f"{1280 - 404:.1f}" in expr   # never outside the frame
    assert crop_x_expression([(0.0, 0.5)], 1280, 404) == f"{640 - 202:.1f}"
    # a perfectly still subject collapses to a constant (no needless expression)
    assert "if(" not in crop_x_expression([(i * 0.5, 0.4) for i in range(40)], 1280, 404)


@needs_ffmpeg
def test_long_wandering_clip_expression_is_accepted_by_ffmpeg():
    """Regression: 180 raw keypoints made ffmpeg reject the filter graph."""
    import math
    path = smooth_track([(i * 0.5, 0.5 + 0.3 * math.sin(i / 9)) for i in range(180)])
    expr = crop_x_expression(path, 1920, 606)
    assert expr.count("if(") <= reframer.MAX_KEYPOINTS + 1
    r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=1920x1080:rate=10:duration=3", "-vf",
                        crop_filter(1920, 1080, expr), "-f", "null", "-"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_smooth_track_rejects_sparse_detections_and_ignores_outliers():
    assert smooth_track([(i * 0.5, None) for i in range(20)]) is None
    assert smooth_track([(0.0, 0.5), (0.5, None), (1.0, None), (1.5, None), (2.0, None)]) is None  # 20% < 30%
    samples = [(i * 0.5, 0.5) for i in range(12)]
    samples[5] = (2.5, 0.95)                            # single false positive
    path = smooth_track(samples)
    assert max(abs(cx - 0.5) for _, cx in path) < 0.02  # median filter removed it


def test_smooth_track_follows_real_movement_without_jitter():
    samples = [(i * 0.5, 0.2 + 0.6 * i / 19) for i in range(20)]   # steady pan left→right
    path = smooth_track(samples)
    xs = [cx for _, cx in path]
    assert xs[-1] > xs[0] + 0.3                         # actually follows
    assert all(b >= a - 1e-9 for a, b in zip(xs, xs[1:]))  # monotonic, no wobble


def test_plan_skips_vertical_and_off():
    assert plan_reframe("x", {"width": 1080, "height": 1920}, "auto")["mode_used"] == "skip"
    assert plan_reframe("x", {"width": 1920, "height": 1080}, "off")["mode_used"] == "skip"
    assert plan_reframe("x", {"width": 1920, "height": 1080}, "blur")["mode_used"] == "blur"
    with pytest.raises(ValueError):
        plan_reframe("x", {"width": 1920, "height": 1080}, "bogus")


# ── real video ──────────────────────────────────────────────────

def _make_face_video(path, w=1280, h=720, secs=6, fps=15):
    """Astronaut's face slides from the far left to the far right of a 16:9 frame."""
    face = cv2.resize(cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR), (600, 600))
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = secs * fps
    for i in range(n):
        frame = np.full((h, w, 3), (40, 40, 40), np.uint8)
        x = int((w - 600) * i / (n - 1))
        frame[60:660, x:x + 600] = face
        vw.write(frame)
    vw.release()


def _make_testsrc(path):
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=1280x720:rate=15:duration=3", "-pix_fmt", "yuv420p", path], check=True)


def _face_cx_in(video, at_frac):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * at_frac))
    ok, frame = cap.read()
    cap.release()
    assert ok
    casc = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    faces = casc.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(40, 40))
    if len(faces) == 0:
        return None
    x, _, fw, _ = max(faces, key=lambda f: f[2] * f[3])
    return (x + fw / 2) / frame.shape[1]


@needs_ffmpeg
@needs_cv
def test_tracking_keeps_moving_face_in_frame_unlike_center_crop(tmp_path):
    src = str(tmp_path / "face.mp4")
    _make_face_video(src)

    tracked = reframe_clip(src, str(tmp_path / "t.mp4"), mode="auto", ffmpeg=FFMPEG)
    assert tracked["mode_used"] == "track"
    info = probe_video(tracked["path"], FFMPEG)
    assert (info["width"], info["height"]) == (1080, 1920)
    fracs = (0.1, 0.3, 0.5, 0.7, 0.9)
    centre = reframe_clip(src, str(tmp_path / "c.mp4"), mode="center", ffmpeg=FFMPEG)

    def offsets(video):
        out = []
        for f in fracs:
            cx = _face_cx_in(video, f)
            out.append(0.5 if cx is None else abs(cx - 0.5))   # lost face counts as the worst-ish case
        return out

    tracked_off, centre_off = offsets(tracked["path"]), offsets(centre["path"])
    assert all(_face_cx_in(tracked["path"], f) is not None for f in fracs)   # never lost
    assert max(tracked_off) < 0.2, tracked_off                  # stays near the middle throughout
    assert max(centre_off) > 0.3, centre_off                    # naive crop pushes it to the edge
    assert sum(tracked_off) < sum(centre_off) / 2


@needs_ffmpeg
def test_auto_falls_back_to_blur_when_no_face_and_shows_whole_frame(tmp_path):
    src = str(tmp_path / "game.mp4")
    _make_testsrc(src)
    res = reframe_clip(src, str(tmp_path / "o.mp4"), mode="auto", ffmpeg=FFMPEG)
    assert res["mode_used"] == "blur"
    info = probe_video(res["path"], FFMPEG)
    assert (info["width"], info["height"]) == (1080, 1920)

    if HAVE_CV:  # whole 16:9 picture must be present, centred: 1080x608 block in the middle of 1920
        cap = cv2.VideoCapture(res["path"]); cap.set(cv2.CAP_PROP_POS_FRAMES, 5)
        ok, f = cap.read(); cap.release(); assert ok
        top_edge = (1920 - 608) // 2
        centre_strip = f[top_edge + 20: top_edge + 588, :, :]
        assert centre_strip.std() > 20                   # sharp, detailed picture
        assert f[:200].std() < centre_strip.std()        # blurred bars above it


@needs_ffmpeg
def test_already_vertical_clip_is_left_alone(tmp_path):
    src = str(tmp_path / "v.mp4")
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=720x1280:rate=15:duration=1", "-pix_fmt", "yuv420p", src], check=True)
    res = reframe_clip(src, mode="auto", ffmpeg=FFMPEG)
    assert res["path"] == src and res["mode_used"] == "skip"


# ── Stacked layout: gameplay + facecam ──────────────────────────

def _make_cam_video(path, w=1280, h=720, secs=4, fps=15, cam_xy=(20, 408), border=6, cam_px=280, with_cam=True):
    """Fast-moving 'gameplay' blocks + (optionally) a bordered astronaut facecam in a corner."""
    img = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)[10:260, 100:350]
    cam = cv2.resize(img, (cam_px, cam_px))
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(1)
    for i in range(secs * fps):
        f = np.zeros((h, w, 3), np.uint8)
        for k in range(14):
            x = int((k * 97 + i * (11 + k)) % (w - 120)); y = int((k * 53 + i * (7 + k)) % (h - 90))
            f[y:y + 80, x:x + 110] = ((k * 40) % 255, (k * 90 + 60) % 255, (k * 150 + 20) % 255)
        f = cv2.add(f, rng.integers(0, 25, f.shape, dtype=np.uint8))
        if with_cam:
            cx, cy = cam_xy
            f[cy:cy + cam_px + 2 * border, cx:cx + cam_px + 2 * border] = (0, 220, 255)   # yellow border
            f[cy + border:cy + border + cam_px, cx + border:cx + border + cam_px] = cam
        vw.write(f)
    vw.release()


def _frame(video, idx=5):
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read(); cap.release(); assert ok
    return f


def _has_face(frame):
    casc = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    faces, _, w = casc.detectMultiScale3(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.1, 6,
                                         minSize=(40, 40), outputRejectLevels=True)
    good = [(f, c) for f, c in zip(faces, w) if c >= reframer.MIN_FACE_CONFIDENCE]
    if not good:
        return None
    (x, y, fw, fh), _ = max(good, key=lambda g: g[1])
    return (x + fw / 2) / frame.shape[1], (y + fh / 2) / frame.shape[0]


@needs_ffmpeg
@needs_cv
def test_facecam_found_with_accurate_overlay_box(tmp_path):
    src = str(tmp_path / "g.mp4"); _make_cam_video(src)
    cam = reframer.detect_facecam(src, probe_video(src, FFMPEG))
    assert cam is not None and cam["refined"]
    x, y, w, h = cam["box"]                       # true overlay content: x 26-306, y 414-694
    assert abs(x - 26) < 12 and abs(y - 414) < 12 and abs(w - 280) < 16 and abs(h - 280) < 16


@needs_ffmpeg
@needs_cv
def test_stack_layout_gameplay_on_top_facecam_below(tmp_path):
    src = str(tmp_path / "g.mp4"); _make_cam_video(src)
    res = reframe_clip(src, str(tmp_path / "s.mp4"), mode="auto", ffmpeg=FFMPEG)
    assert res["mode_used"] == "stack", res
    info = probe_video(res["path"], FFMPEG)
    assert (info["width"], info["height"]) == (1080, 1920)

    f = _frame(res["path"])
    top, bottom = f[:reframer.GAME_H], f[reframer.GAME_H:]
    assert _has_face(top) is None                         # facecam not duplicated in the game panel
    face = _has_face(bottom)
    assert face is not None and 0.35 < face[0] < 0.65     # face centred in the cam panel
    assert top.std() > 30                                 # real gameplay content
    top_border = (np.abs(top.astype(int) - (0, 220, 255)).sum(axis=2) < 60).mean()
    assert top_border < 0.0005                            # no sliver of the overlay's border in the game panel
    border = (np.abs(bottom.astype(int) - (0, 220, 255)).sum(axis=2) < 60).mean()
    assert border < 0.005                                 # overlay's yellow border was cropped away


@needs_ffmpeg
@needs_cv
def test_stack_fit_mode_shows_whole_game_frame(tmp_path):
    src = str(tmp_path / "g.mp4"); _make_cam_video(src)
    res = reframe_clip(src, str(tmp_path / "s.mp4"), mode="stack", ffmpeg=FFMPEG, stack_game="fit")
    assert res["mode_used"] == "stack"
    assert (probe_video(res["path"], FFMPEG)["width"], probe_video(res["path"], FFMPEG)["height"]) == (1080, 1920)
    top = _frame(res["path"])[:reframer.GAME_H]
    sharp = top[(reframer.GAME_H - 608) // 2 + 10:(reframer.GAME_H - 608) // 2 + 598]   # 1080x608 whole frame
    assert sharp.std() > top[:100].std()                  # detailed picture centred over a blurred fill


@needs_ffmpeg
@needs_cv
def test_explicit_stack_without_facecam_falls_back_to_blur(tmp_path):
    src = str(tmp_path / "nocam.mp4"); _make_cam_video(src, with_cam=False)
    for mode in ("stack", "auto"):
        assert reframe_clip(src, str(tmp_path / f"{mode}.mp4"), mode=mode, ffmpeg=FFMPEG)["mode_used"] == "blur"


@needs_ffmpeg
@needs_cv
def test_static_centred_talking_head_is_not_mistaken_for_facecam(tmp_path):
    src = str(tmp_path / "head.mp4")
    face = cv2.resize(cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR), (600, 600))
    vw = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 15, (1280, 720))
    for _ in range(60):
        fr = np.full((720, 1280, 3), 40, np.uint8); fr[60:660, 340:940] = face; vw.write(fr)
    vw.release()
    res = reframe_clip(src, str(tmp_path / "o.mp4"), mode="auto", ffmpeg=FFMPEG)
    assert res["mode_used"] == "track"                    # centred face → follow it, don't stack


@needs_cv
def test_facecam_on_the_right_pushes_game_crop_left():
    info = {"width": 1920, "height": 1080}
    cam = {"box": (1500, 700, 380, 340), "face": (1620, 760, 120, 120), "refined": True}
    gx, _, gw, _ = reframer._game_crop(info, cam)
    assert gx + gw <= 1500 + 2                            # game crop ends before the overlay starts
    cx, cy, cw, ch = reframer._cam_crop(cam)
    assert cx >= 1500 and cx + cw <= 1880 and cy >= 700 and cy + ch <= 1040   # stays inside the overlay
    assert abs(cw / ch - 1080 / reframer.CAM_H) < 0.05


@needs_ffmpeg
@needs_cv
def test_borderless_corner_facecam_still_stacks(tmp_path):
    src = str(tmp_path / "nb.mp4"); _make_cam_video(src, border=0, cam_xy=(960, 440))   # bottom-right, no border line
    res = reframe_clip(src, str(tmp_path / "s.mp4"), mode="auto", ffmpeg=FFMPEG)
    assert res["mode_used"] == "stack", res
    bottom = _frame(res["path"])[reframer.GAME_H:]
    face = _has_face(bottom)
    assert face is not None and 0.3 < face[0] < 0.7
    assert _has_face(_frame(res["path"])[:reframer.GAME_H]) is None
