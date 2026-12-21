"""
mayuri_ascii_eyes.py
Finds the eyes in a face video, crops a wide "eyes strip", and renders it as a
coloured ASCII-art video with a random draw-in intro, scanlines and a fade-out.

Needs:  pip install opencv-python numpy pillow     (+ ffmpeg installed)
Run:    python mayuri_ascii_eyes.py
"""
import os
import subprocess
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

# ------------------------------ SETTINGS ------------------------------
VIDEO     = "mayuri.mp4"          # your input video
OUT       = "mayuri_eyes_ascii.mp4"
START     = 0.0                   # seconds into the source to start from
LENGTH    = 10.0                  # output length in seconds (10-12)
EYES_ONLY = False                 # False = whole frame as ASCII, True = tracked eyes strip
FPS       = 24
ROTATE    = cv2.ROTATE_90_COUNTERCLOCKWISE   # phone video lying sideways? use None if upright
COLS      = 180                   # characters per row (more = finer detail)
CELL_W    = 4                     # pixels per character cell
CELL_H    = 6                     # (COLS * CELL_W = 720 px wide)
ASPECT    = 720 / 460             # width/height of the eyes strip (same as reference)
STRIP_W   = 0.80                  # strip width  = face width * this
EYE_LINE  = 0.40                  # eye height inside the face box (0 = top, 1 = chin)
SMOOTH    = 0.35                  # 0..1, lower = steadier crop, higher = follows faster
RAMP      = " .:-=+*#%@"          # dark -> bright
INTRO     = 4.0                   # seconds for the random "draw-in" effect
FADE_OUT  = 1.0                   # seconds of fade to black at the end
COLOR_GAIN = 1.7                  # brighten the character colours
CELL_BG   = 0.38                  # colour behind each character (0 = black, 0.4 = soft, 1 = solid)
SCANLINES = True
HIDE_BLACKOUTS = True             # hold last frame if the source flashes black
BG        = (20, 5, 5)            # background colour, BGR (very dark navy)
CANVAS    = (720, 1280)           # (width, height) of the final video, or None
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",   # Linux
    "C:/Windows/Fonts/consolab.ttf",                              # Windows
    "/System/Library/Fonts/Menlo.ttc",                            # macOS
]
# ----------------------------------------------------------------------


# ===== PHASE 1: read the wanted frames (resampled to FPS, rotated upright) =====
def load_frames(path):
    """Yield exactly LENGTH*FPS frames, picked by timestamp (phone videos
    often have a variable frame rate, so counting frames would drift)."""
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_POS_MSEC, START * 1000)
    total = int(LENGTH * FPS)
    n = 0                                        # output frames sent so far
    while n < total:
        ok, f = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0        # time of this source frame
        f = cv2.rotate(f, ROTATE) if ROTATE is not None else f
        while n < total and START + n / FPS <= t:
            yield f                                          # repeats a frame if source is slower
            n += 1
    cap.release()


# ===== PHASE 2: find the face, and from it the eyes strip, in every frame =====
def load_cascade(name):
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [os.path.join(here, name), os.path.join(here, "cascades", name)]
    if hasattr(cv2, "data"):
        candidates.insert(0, cv2.data.haarcascades + name)
    for p in candidates:
        if os.path.exists(p):
            return cv2.CascadeClassifier(p)
    raise SystemExit("Model %s not found. Put it next to this script "
                     "(OpenCV GitHub repo, data/haarcascades)." % name)


def track_eyes(path):
    """Return one (cx, cy, w, h) eye-strip box per output frame, smoothed."""
    if not EYES_ONLY:                           # whole frame: no detection needed
        return [(f.shape[1] / 2, f.shape[0] / 2, f.shape[1], f.shape[0])
                for f in load_frames(path)]
    face_det = load_cascade("haarcascade_frontalface_default.xml")
    eye_det = load_cascade("haarcascade_eye.xml")
    boxes = []
    cur = None                                  # smoothed box
    for f in load_frames(path):
        H, W = f.shape[:2]
        small = cv2.resize(f, (W // 2, H // 2))
        g = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        faces = face_det.detectMultiScale(g, 1.1, 5, minSize=(60, 60))
        if len(faces):
            fx, fy, fw, fh = max(faces, key=lambda r: r[2] * r[3])      # biggest face
            target = np.array([fx + fw / 2, fy + fh * EYE_LINE, fw * STRIP_W, 0]) * 2

            # refine: look for the two eyes in the upper part of the face box
            top = g[fy: fy + int(fh * 0.62), fx: fx + fw]
            eyes = eye_det.detectMultiScale(top, 1.1, 4, minSize=(fw // 10, fw // 10))
            if len(eyes) >= 2:
                eyes = sorted(eyes, key=lambda r: r[2] * r[3])[-2:]      # two biggest
                ex = np.mean([e[0] + e[2] / 2 for e in eyes]) + fx
                ey = np.mean([e[1] + e[3] / 2 for e in eyes]) + fy
                target[0], target[1] = ex * 2, ey * 2

            target[2] = min(target[2], W)
            target[3] = target[2] / ASPECT
            cur = target if cur is None else cur + SMOOTH * (target - cur)
            # keep the strip inside the picture (matters in extreme close-ups)
            cur[0] = min(max(cur[0], cur[2] / 2), W - cur[2] / 2)
            cur[1] = min(max(cur[1], cur[3] / 2), H - cur[3] / 2)
        if cur is None:                          # no face yet: use the frame centre
            cur = np.array([W / 2, H / 2, W * 0.8, W * 0.8 / ASPECT])
        boxes.append(tuple(cur))
    return boxes


def crop_strip(frame, box):
    cx, cy, w, h = box
    patch = cv2.getRectSubPix(frame, (int(w), int(h)), (cx, cy))
    return patch


# ===== PHASE 3: one small image per character (the "glyph atlas") =====
def make_atlas():
    font = None
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            font = ImageFont.truetype(p, CELL_H)
            break
    if font is None:
        font = ImageFont.load_default()
    atlas = np.zeros((len(RAMP), CELL_H, CELL_W), np.float32)
    for i, ch in enumerate(RAMP):
        img = Image.new("L", (CELL_W, CELL_H), 0)
        ImageDraw.Draw(img).text((0, -1), ch, fill=255, font=font)
        atlas[i] = np.asarray(img, np.float32) / 255.0
    atlas /= max(atlas.max(), 1e-6)
    return atlas


# ===== PHASE 4: one fixed contrast range for the whole clip =====
def find_contrast(path, boxes):
    vals = []
    for i, f in enumerate(load_frames(path)):
        if i % 6 == 0:
            g = cv2.cvtColor(crop_strip(f, boxes[i]), cv2.COLOR_BGR2GRAY)
            vals.append(g.ravel()[::13])
    vals = np.concatenate(vals)
    return np.percentile(vals, 3), np.percentile(vals, 99)


# ===== PHASE 5: turn ONE strip into ASCII pixels =====
def to_ascii(strip, atlas, rows, lo, hi, visible):
    small = cv2.resize(strip, (COLS, rows), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    level = np.clip((gray - lo) / max(hi - lo, 1), 0, 1)
    idx = (level * (len(RAMP) - 1)).astype(np.int32)

    glyphs = atlas[idx]                                   # (rows, COLS, H, W)
    colour = np.clip(small.astype(np.float32) * COLOR_GAIN, 0, 255)  # (rows, COLS, 3)

    # coloured background: every cell is filled with a dimmed copy of its own colour,
    # and the character itself is drawn on top in the full colour
    light = CELL_BG + (1 - CELL_BG) * glyphs                # 0..1 per pixel
    light = light * visible[:, :, None, None]               # draw-in mask hides both

    img = light[..., None] * colour[:, :, None, None, :]    # (rows, COLS, H, W, 3)
    return img.transpose(0, 2, 1, 3, 4).reshape(rows * CELL_H, COLS * CELL_W, 3)


# ===== PHASE 6: put it on the canvas, add scanlines + fade =====
def compose(ascii_img, fade):
    img = ascii_img
    if SCANLINES:
        img = img.copy()
        img[1::2] *= 0.72
    img = np.clip(img * fade, 0, 255).astype(np.uint8)
    if CANVAS is None:
        return img
    cw, ch = CANVAS
    canvas = np.zeros((ch, cw, 3), np.uint8)
    canvas[:] = BG
    h, w = img.shape[:2]
    if w != cw:
        img = cv2.resize(img, (cw, int(h * cw / w)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
    top = max((ch - h) // 2, 0)
    canvas[top:top + h, :w] = img[: ch - top]
    return canvas


# ===== PHASE 7: run everything, then add the audio =====
def main():
    print("tracking eyes ..." if EYES_ONLY else "reading frames ...")
    boxes = track_eyes(VIDEO)
    aspect = ASPECT if EYES_ONLY else boxes[0][2] / boxes[0][3]
    rows = int(round(COLS / aspect * CELL_W / CELL_H))
    print("frames:", len(boxes), "grid:", COLS, "x", rows)

    atlas = make_atlas()
    lo, hi = find_contrast(VIDEO, boxes)

    rng = np.random.default_rng(7)
    appear = rng.random((rows, COLS)).astype(np.float32) * INTRO   # per-cell reveal time

    out_w = CANVAS[0] if CANVAS else COLS * CELL_W
    out_h = CANVAS[1] if CANVAS else rows * CELL_H
    tmp = "_silent.mp4"
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (out_w, out_h))

    seconds = len(boxes) / FPS
    last = None
    for i, f in enumerate(load_frames(VIDEO)):
        if i >= len(boxes):
            break
        t = i / FPS
        strip = crop_strip(f, boxes[i])
        if HIDE_BLACKOUTS and last is not None and strip.mean() < 8:
            strip = last                                  # hold during black flashes
        last = strip

        visible = (appear <= t).astype(np.float32)
        a = to_ascii(strip, atlas, rows, lo, hi, visible)
        fade = min(1.0, max(0.0, (seconds - t) / FADE_OUT)) if FADE_OUT else 1.0
        writer.write(compose(a, fade))
    writer.release()

    # copy the matching slice of audio from the source, encode for Instagram
    cmd = ["ffmpeg", "-y", "-v", "error",
           "-i", tmp, "-ss", str(START), "-t", str(seconds), "-i", VIDEO,
           "-map", "0:v", "-map", "1:a:0?",
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
           "-c:a", "aac", "-shortest", OUT]
    subprocess.run(cmd, check=True)
    os.remove(tmp)
    print("saved", OUT)


if __name__ == "__main__":
    main()
