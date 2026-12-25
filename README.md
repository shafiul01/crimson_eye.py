# crimson_eye.py
# crimson_eye.py -- Crimson Ripple Eye (~30s Extended Story Edition & Synced Audio)
import argparse
import threading
import time
import wave
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import sounddevice as sd
except (ImportError, OSError):
    sd = None

try:
    RESAMPLE_BILINEAR = Image.Resampling.BILINEAR
    RESAMPLE_BICUBIC = Image.Resampling.BICUBIC
except AttributeError:
    RESAMPLE_BILINEAR = Image.BILINEAR
    RESAMPLE_BICUBIC = Image.BICUBIC

W, H = 648, 704
CW, CH = 9, 16
R, C = H // CH, W // CW  # 44 x 72 ASCII cell grid
EX, EY, ER = W / 2.0, H / 2.0, 360.0

RAMP = np.array([ord(c) for c in " .`:-=+*#%&@"], dtype=np.int32)
SCR = np.array([ord(c) for c in "01#$%&*@!?/\\|<>"], dtype=np.int32)
DEBRIS_CHARS = np.array([ord(c) for c in ".:-=+*#%@01/\\|!"], dtype=np.int32)

SR = 44100
MAX_ITD = 32  # ~0.72ms interaural time difference buffer

# Shared timeline specs (~30.35s extended story; audio and visual stay sample-locked)
FULL_SEQ = dict(
    name="full",
    duration=29.70,
    tail=1.15,
    wake_end=2.10,
    roll=(2.10, 4.05),
    glance=(4.05, 5.20),
    antic_lead=0.50,
    pushes=(6.45, 10.60),
    standoff=(11.45, 12.60),
    click=12.60,
    pull=(13.05, 17.30),
    mash=17.30,
    micro_silence=(17.72, 17.95),
    blast=17.95,
    twist=21.15,
    form=23.65,
    fall=24.75,
    crash=25.65,
    silence=(26.03, 26.95),
    final=26.98,
    shut=28.50,
    after_start=28.65,
    after_end=30.35,
    close_on_end=False,
)

FINALE_SEQ = dict(
    name="finale",
    duration=6.40,
    tail=0.30,
    wake_end=0.0,
    roll=None,
    glance=None,
    antic_lead=0.0,
    pushes=(),
    standoff=None,
    click=0.04,
    pull=(0.05, 0.55),
    mash=0.55,
    micro_silence=(0.60, 0.68),
    blast=0.68,
    twist=1.75,
    form=2.68,
    fall=3.02,
    crash=3.58,
    silence=(3.72, 4.22),
    final=4.25,
    shut=5.18,
    after_start=5.32,
    after_end=6.45,
    close_on_end=True,
)

DOUBLE_BLAST_DUR = 3.55
DOUBLE_BLAST_PULL_END = 0.62
DOUBLE_BLAST_MS_START = 0.62
DOUBLE_BLAST_AT = 0.72
DOUBLE_BLAST_REFORM = 2.25

# Classic retro pixelated arrow cursor (0=empty, 1=dark outline, 2=bone white)
_CURSOR_ART = [
    "100000000000",
    "110000000000",
    "121000000000",
    "122100000000",
    "122210000000",
    "122221000000",
    "122222100000",
    "122222210000",
    "122222221000",
    "122222222100",
    "122221111110",
    "122122100000",
    "121012210000",
    "110012210000",
    "000001210000",
    "000001100000",
]


def sm(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _get_font(ch_size):
    for name in ("DejaVuSansMono-Bold.ttf", "consolab.ttf", "courbd.ttf", "lucon.ttf"):
        try:
            return ImageFont.truetype(name, ch_size - 2)
        except Exception:
            continue
    return ImageFont.load_default()


def _build_lut(cw, ch):
    font = _get_font(ch)
    lut = np.zeros((128, ch, cw), dtype=np.float32)
    for code in range(33, 127):
        im = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(im).text((1, 0), chr(code), fill=255, font=font)
        lut[code] = np.asarray(im, dtype=np.float32) / 255.0
    return lut


def _build_cursor_sprites(scale=2):
    arr = np.array([[int(c) for c in row] for row in _CURSOR_ART], dtype=np.int32)
    arr = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
    mask = arr > 0

    normal = np.zeros((*arr.shape, 3), dtype=np.uint8)
    normal[arr == 1] = (12, 2, 4)
    normal[arr == 2] = (248, 242, 232)

    alert = np.zeros((*arr.shape, 3), dtype=np.uint8)
    alert[arr == 1] = (80, 4, 10)
    alert[arr == 2] = (255, 196, 196)
    return mask, normal, alert


def _veins(rng, n=56, size=360):
    im = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(im)
    for _ in range(n):
        ang = rng.uniform(0, 2 * np.pi)
        r = size * 0.5 * rng.uniform(0.92, 1.0)
        x = size / 2 + np.cos(ang) * r
        y = size / 2 + np.sin(ang) * r
        hd = ang + np.pi + rng.normal(0, 0.35)
        w = rng.uniform(1.5, 3.0)
        stack = [(x, y, hd, w, rng.integers(16, 34))]
        while stack:
            x, y, hd, w, k = stack.pop()
            for _ in range(int(k)):
                hd += rng.normal(0, 0.28)
                nx = x + np.cos(hd) * 4
                ny = y + np.sin(hd) * 4
                fill_val = int(255 * min(1.0, w / 2.2))
                d.line([(x, y), (nx, ny)], fill=fill_val, width=max(1, int(w)))
                x, y = nx, ny
                w *= 0.97
                if np.hypot(x - size / 2, y - size / 2) < size * 0.2:
                    break
                if rng.random() < 0.07 and w > 1.0:
                    branch_hd = hd + rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
                    stack.append((x, y, branch_hd, w * 0.75, k * 0.65))
    return np.asarray(im, np.float32) / 255.0


def _build_debris(rng, n=1500):
    """Map 1500 ASCII debris bits from the concentric ripple field onto a Fibonacci 3D sphere."""
    ang = rng.uniform(0.0, 2.0 * np.pi, size=n).astype(np.float32)
    rad_n = np.clip(0.32 + rng.beta(1.6, 2.1, size=n) * 1.45, 0.25, 1.85).astype(np.float32)
    bx0 = (EX + np.cos(ang) * rad_n * ER * 0.96).astype(np.float32)
    by0 = (EY + np.sin(ang) * rad_n * ER * 0.76).astype(np.float32)

    jitter = rng.normal(0.0, 0.16, size=n).astype(np.float32)
    bdir_x = np.cos(ang + jitter).astype(np.float32)
    bdir_y = np.sin(ang + jitter).astype(np.float32)
    bspeed = rng.uniform(210.0, 960.0, size=n).astype(np.float32)

    idx = np.arange(n, dtype=np.float32) + 0.5
    golden = np.pi * (3.0 - np.sqrt(5.0))
    sy = 1.0 - 2.0 * idx / n
    sr = np.sqrt(np.clip(1.0 - sy * sy, 0.0, 1.0))
    stheta = golden * idx
    sx = np.cos(stheta) * sr
    sz = np.sin(stheta) * sr

    bchar = DEBRIS_CHARS[rng.integers(0, len(DEBRIS_CHARS), size=n)]
    bcol_k = np.clip(rng.uniform(0.18, 1.0, size=n) ** 0.85, 0.15, 1.0).astype(np.float32)
    bphase = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
    bspark = rng.random(n) > 0.84

    return dict(
        n=n, bx0=bx0, by0=by0, bdir_x=bdir_x, bdir_y=bdir_y, bspeed=bspeed,
        sx=sx.astype(np.float32), sy=sy.astype(np.float32), sz=sz.astype(np.float32),
        bchar=bchar, bcol_k=bcol_k, bphase=bphase, bspark=bspark,
    )


def setup():
    rng = np.random.default_rng(13)
    veins = _veins(rng)
    lut = _build_lut(CW, CH)
    cur_mask, cur_normal, cur_alert = _build_cursor_sprites(scale=2)

    sy, sx = np.mgrid[0 : R * 2, 0 : C * 2].astype(np.float32)
    px = (sx + 0.5) * (CW / 2.0)
    py = (sy + 0.5) * (CH / 2.0)

    pores = rng.random((R * 2, C * 2)).astype(np.float32)
    n1 = rng.random((R * 2 // 6 + 2, C * 2 // 6 + 2)).astype(np.float32)
    n1_img = Image.fromarray((n1 * 255).astype(np.uint8)).resize((C * 2, R * 2), RESAMPLE_BILINEAR)
    big = np.asarray(n1_img, np.float32) / 255.0

    crease = np.zeros((R * 2, C * 2), np.float32)
    for k in range(9):
        up = k < 5
        off = (0.62 + 0.11 * k) if up else (0.6 + 0.12 * (k - 5))
        yy_ = EY + (-1 if up else 1) * ER * off * (1.0 - ((px - EX) / (ER * 1.05)) ** 2 * 0.35)
        dist_sq = ((py - yy_) / 4.5) ** 2
        crease += np.exp(-dist_sq) * (0.6 + 0.4 * np.sin(px * 0.02 + k))

    im = Image.new("L", (C * 2, R * 2), 0)
    d = ImageDraw.Draw(im)
    for _ in range(22):
        x = rng.uniform(0, C * 2)
        y = rng.uniform(0, R * 2)
        hd = rng.uniform(0, 2 * np.pi)
        w = rng.uniform(1.0, 2.5)
        for _ in range(int(rng.integers(15, 45))):
            hd += rng.normal(0, 0.55)
            nx = x + np.cos(hd) * 3
            ny = y + np.sin(hd) * 3
            d.line([(x, y), (nx, ny)], fill=255, width=max(1, int(w)))
            x, y = nx, ny
            if rng.random() < 0.06:
                hd += rng.choice([-1, 1]) * 1.2
    cracks = np.asarray(im, np.float32) / 255.0

    im = Image.new("L", (C * 2, R * 2), 0)
    d = ImageDraw.Draw(im)
    for _ in range(26):
        ang = rng.uniform(0, 2 * np.pi)
        x = (EX + np.cos(ang) * ER * 0.95) / (CW / 2.0)
        y = (EY + np.sin(ang) * ER * 0.95) / (CH / 2.0)
        hd = ang + rng.normal(0, 0.3)
        for _ in range(int(rng.integers(20, 45))):
            hd += rng.normal(0, 0.25)
            nx = x + np.cos(hd) * 4
            ny = y + np.sin(hd) * 4
            d.line([(x, y), (nx, ny)], fill=255, width=2)
            x, y = nx, ny
    sveins = np.asarray(im, np.float32) / 255.0

    skin_base = 0.5 + 0.25 * big + 0.12 * (pores > 0.86) - 0.18 * crease
    skin_base *= np.clip(1.35 - np.hypot((px - EX) / 540.0, (py - EY) / 460.0), 0.35, 1.0)
    skin_base = skin_base * (1.0 - 0.95 * cracks) * (1.0 - 0.5 * sveins) * 0.5

    n_drips = 72
    drip_x = np.linspace(-1.0, 1.0, n_drips, dtype=np.float32)
    drip_env = np.clip(1.0 - drip_x ** 2, 0.0, 1.0) ** 0.55
    wave_d = (0.5 + 0.5 * np.sin(drip_x * 19.0 + 0.7)) ** 2.2
    raw_len = 18.0 + 68.0 * wave_d + 44.0 * rng.random(n_drips).astype(np.float32)
    drip_len = (raw_len * (0.35 + 0.85 * drip_env)).astype(np.float32)
    drip_active = (rng.random(n_drips) > 0.28) & (np.abs(drip_x) < 0.94)
    drip_speed = rng.uniform(0.7, 1.9, size=n_drips).astype(np.float32)
    drip_phase = rng.uniform(0.0, 1.0, size=n_drips).astype(np.float32)

    dot_mask = rng.random((R * 2, C * 2)).astype(np.float32)

    return dict(
        lut=lut,
        veins=veins,
        px=px,
        py=py,
        grain=0.78 + 0.22 * pores,
        skin_base=skin_base,
        sveins=sveins,
        dot_mask=dot_mask,
        drip_len=drip_len,
        drip_active=drip_active,
        drip_speed=drip_speed,
        drip_phase=drip_phase,
        bits=_build_debris(rng, n=1500),
        cur_mask=cur_mask,
        cur_normal=cur_normal,
        cur_alert=cur_alert,
        ph=rng.random((R, C)).astype(np.float32),
        rnd=rng.random((64, R)).astype(np.float32),
        gx=EX,
        gy=EY,
        last_op=1.0,
    )


def _stamp_cursor(canvas, x, y, s, alert=False):
    sprite = s["cur_alert"] if alert else s["cur_normal"]
    smask = s["cur_mask"]
    h_sp, w_sp = sprite.shape[:2]
    ix = int(round(x)) - 2
    iy = int(round(y)) - 2
    x0 = max(0, ix)
    y0 = max(0, iy)
    x1 = min(W, ix + w_sp)
    y1 = min(H, iy + h_sp)
    if x1 > x0 and y1 > y0:
        sub = sprite[y0 - iy : y1 - iy, x0 - ix : x1 - ix]
        sub_m = smask[y0 - iy : y1 - iy, x0 - ix : x1 - ix]
        canvas[y0:y1, x0:x1] = np.where(sub_m[..., None], sub, canvas[y0:y1, x0:x1])


def _eye_roll_offset(u):
    """Smooth suspicious circular eye-roll path for normalized progress u in [0, 1]."""
    u = float(np.clip(u, 0.0, 1.0))
    ang = np.pi * 0.25 + u * (2.0 * np.pi)
    env = float(np.sin(np.pi * u)) ** 0.55
    ox = np.cos(ang) * 245.0 * env
    oy = np.sin(ang) * 172.0 * env
    tilt = float(np.sin(ang)) * 0.14 * env
    bend = float(np.cos(ang)) * 0.58 * env
    return EX + ox, EY + oy, tilt, bend


def _compute_debris(t, s, fx, ecy):
    b = s["bits"]
    blast_age = fx.get("blast_age", None)
    if blast_age is None or blast_age < 0.0:
        return None

    twist_u = float(np.clip(fx.get("twist_u", 0.0), 0.0, 1.0))
    fall_u = float(np.clip(fx.get("fall_u", 0.0), 0.0, 1.0))
    crash_age = fx.get("crash_age", None)
    reform_u = float(np.clip(fx.get("reform_u", 0.0), 0.0, 1.0))
    sph_cy_target = float(fx.get("sph_cy", 185.0))
    sph_cx = float(fx.get("sph_cx", EX))
    sph_rad = float(fx.get("sph_rad", 112.0))

    drag = 1.0 - np.exp(-blast_age * 1.85)
    age_clip = min(blast_age, 2.8)
    drift_x = np.sin(t * 1.8 + b["bphase"] * 6.0) * 20.0 * age_clip
    drift_y = np.cos(t * 1.5 + b["bphase"] * 5.0) * 15.0 * age_clip + 14.0 * (min(blast_age, 3.0) ** 1.3)
    fly_x = b["bx0"] + b["bdir_x"] * b["bspeed"] * drag * 0.62 + drift_x
    fly_y = b["by0"] + b["bdir_y"] * b["bspeed"] * drag * 0.62 + drift_y

    if reform_u > 0.0:
        re = float(sm(reform_u))
        swirl = (1.0 - re) * re * 3.4
        dx0, dy0 = fly_x - EX, fly_y - EY
        cs, sn = np.cos(swirl), np.sin(swirl)
        px_b = dx0 * cs - dy0 * sn + EX
        py_b = dx0 * sn + dy0 * cs + EY
        px_b = px_b * (1.0 - re) + b["bx0"] * re
        py_b = py_b * (1.0 - re) + b["by0"] * re
        bri = np.clip((1.0 - 0.85 * re) * (0.45 + 0.55 * b["bcol_k"]), 0.0, 1.0)
        red_k = np.clip(0.35 + 0.65 * b["bcol_k"], 0.0, 1.0)
        return px_b, py_b, b["bchar"], bri, red_k, b["bspark"]

    fade_fly = float(np.exp(-max(0.0, blast_age - 0.8) * 0.11))
    bri = np.clip((0.36 + 0.64 * b["bcol_k"]) * fade_fly, 0.0, 1.0)
    red_k = np.clip(0.28 + 0.72 * b["bcol_k"], 0.0, 1.0)
    px_b, py_b = fly_x, fly_y
    chars = b["bchar"].copy()

    if twist_u > 0.0:
        te = float(sm(twist_u))
        spin_rate = 1.85 + 3.0 * (fall_u ** 1.6)
        ay = t * spin_rate + (1.0 - te) * 4.6
        ax = 0.28 + 0.20 * np.sin(t * 1.2)
        cy_, sy_ = np.cos(ay), np.sin(ay)
        cx_, sx_ = np.cos(ax), np.sin(ax)

        x1 = b["sx"] * cy_ + b["sz"] * sy_
        z1 = -b["sx"] * sy_ + b["sz"] * cy_
        y2 = b["sy"] * cx_ - z1 * sx_
        z2 = b["sy"] * sx_ + z1 * cx_

        fe = fall_u ** 2.3
        cur_cy = sph_cy_target * (1.0 - fe) + ecy * fe
        cur_rad = sph_rad * (1.0 + 0.58 * (1.0 - te)) * (1.0 + 1.15 * (fall_u ** 2.0))

        sph_x = sph_cx + x1 * cur_rad
        sph_y = cur_cy + y2 * cur_rad * 0.94

        sw_ang = ((1.0 - te) ** 1.35) * 4.1 * (0.55 + 0.45 * b["bphase"])
        csw, ssw = np.cos(sw_ang), np.sin(sw_ang)
        fdx, fdy = fly_x - sph_cx, fly_y - cur_cy
        sw_x = sph_cx + fdx * csw - fdy * ssw
        sw_y = cur_cy + fdx * ssw + fdy * csw

        px_b = sw_x * (1.0 - te) + sph_x * te
        py_b = sw_y * (1.0 - te) + sph_y * te

        if fall_u > 0.0:
            trail_mask = b["bphase"] > 0.40
            streak_len = (fall_u ** 1.4) * (46.0 + 108.0 * (b["bphase"] - 0.40))
            py_b = np.where(trail_mask, py_b - streak_len, py_b)

        ribs = 0.72 + 0.28 * np.cos(y2 * 16.0 + t * 2.2)
        dir_lit = z2 * 0.76 - y2 * 0.44 - x1 * 0.30
        light = np.clip(0.32 + 0.72 * dir_lit, 0.10, 1.0) * ribs
        sph_bri = np.clip(light * (0.65 + 0.55 * (z2 > 0.0)) + 0.28 * (fall_u ** 1.6), 0.08, 1.0)
        bri = bri * (1.0 - te) + sph_bri * te

        hi_core = np.clip(light - 0.28, 0.0, 1.0) ** 1.25
        sph_red = np.clip(0.95 - 0.78 * hi_core, 0.10, 1.0)
        red_k = red_k * (1.0 - te) + sph_red * te

        sph_idx = np.clip((sph_bri * (len(RAMP) - 1)).astype(np.int32), 1, len(RAMP) - 1)
        chars = np.where(te > 0.35, RAMP[sph_idx], chars)

    if crash_age is not None and crash_age >= 0.0:
        shatter = 1.0 - np.exp(-crash_age * 5.2)
        px_b = px_b + b["bdir_x"] * b["bspeed"] * shatter * 0.85
        py_b = py_b + b["bdir_y"] * b["bspeed"] * shatter * 0.85
        bri *= float(np.exp(-crash_age * 5.2))
        red_k = np.clip(red_k * 0.5 + 0.5 * (crash_age > 0.05), 0.0, 1.0)

    return px_b, py_b, chars, bri, red_k, b["bspark"]


def _cursor_path(t, spec):
    """Smooth, continuous automated cursor path across the full ~30s story."""
    if spec["name"] == "finale":
        if t < spec["blast"]:
            return EX + 16.0 * np.sin(t * 28.0), EY + 10.0 * np.cos(t * 31.0), True
        if t < spec["final"]:
            u = min((t - spec["blast"]) / 0.34, 1.0)
            ue = 1.0 - (1.0 - u) ** 3
            jit = 0.3 if t > spec["silence"][0] else 1.0
            cx = EX + (126.0 - EX) * ue + 3.0 * jit * np.sin(t * 17.0)
            cy = EY + (540.0 - EY) * ue + 2.5 * jit * np.cos(t * 13.0)
            return cx, cy, True
        return EX, EY, False

    p1, p2 = spec["pushes"]
    clk = spec["click"]
    pull0, pull1 = spec["pull"]
    blast = spec["blast"]
    final = spec["final"]

    if t < 2.10:
        # Enters quietly from lower-right while the eye wakes up
        u = t / 2.10
        e = u * u * (3.0 - 2.0 * u)
        return 575.0 + (505.0 - 575.0) * e, 575.0 + (505.0 - 575.0) * e, True
    if t < 5.20:
        # Wanders slowly inward while the eye rolls 360 and double-glances
        u = (t - 2.10) / 3.10
        e = u * u * (3.0 - 2.0 * u)
        cx = 505.0 + (412.0 - 505.0) * e + 28.0 * np.sin(u * 4.6)
        cy = 505.0 + (405.0 - 505.0) * e - 22.0 * np.sin(u * 3.4)
        return cx, cy, True
    if t < p1:
        # Creeps past boundary -> triggers first warning bend & PUSH 1
        u = (t - 5.20) / max(p1 - 5.20, 1e-3)
        e = u * u * (3.0 - 2.0 * u)
        return 412.0 + (358.0 - 412.0) * e, 405.0 + (362.0 - 405.0) * e, True
    if t < p1 + 0.85:
        u = (t - p1) / 0.85
        e = 1.0 - (1.0 - u) ** 3
        return 358.0 + (82.0 - 358.0) * e, 362.0 + (108.0 - 362.0) * e, True
    if t < p2:
        # Sneaks overhead along a sweeping arc -> eye tilts following it
        u = (t - (p1 + 0.85)) / max(p2 - (p1 + 0.85), 1e-3)
        e = u * u * (3.0 - 2.0 * u)
        cx = 82.0 + (322.0 - 82.0) * e + 54.0 * np.sin(u * np.pi)
        cy = 108.0 + (326.0 - 108.0) * e - 42.0 * np.sin(u * np.pi)
        return cx, cy, True
    if t < p2 + 0.85:
        u = (t - p2) / 0.85
        e = 1.0 - (1.0 - u) ** 3
        return 322.0 + (495.0 - 322.0) * e, 326.0 + (210.0 - 326.0) * e, True
    if t < clk:
        # Recovers and holds eerie trembling standoff inches from pupil before CLICK
        u = (t - (p2 + 0.85)) / max(clk - (p2 + 0.85), 1e-3)
        e = 1.0 - (1.0 - u) ** 2.6
        jit = 2.4 * np.sin(t * 29.0) * u
        return 495.0 + (325.0 - 495.0) * e + jit, 210.0 + (352.0 - 210.0) * e - jit * 0.7, True
    if t < pull1:
        # 5 desperate outward tug spasms while dragged steadily inward
        u = (t - clk) / max(pull1 - clk, 1e-3)
        tug = max(0.0, np.sin((t - clk) * 6.8)) ** 3
        reach = 16.0 + 96.0 * tug * (1.0 - 0.65 * u)
        cx = EX + reach * np.cos(t * 2.4)
        cy = EY + reach * 0.72 * np.sin(t * 3.1)
        return cx, cy, True
    if t < blast:
        return EX + 20.0 * np.sin(t * 88.0), EY + 15.0 * np.cos(t * 97.0), True
    if t < final:
        u = min((t - blast) / 0.44, 1.0)
        e = 1.0 - (1.0 - u) ** 3
        jit = 1.2 if spec["silence"][0] <= t <= spec["silence"][1] else 3.0
        return EX + (124.0 - EX) * e + jit * np.sin(t * 21.0), EY + (536.0 - EY) * e + jit * np.cos(t * 17.0), True
    return EX, EY, False


def render_live(t, mx, my, speed, clicks, s, shut=0.0, fx=None):
    """Render one RGB frame (H, W, 3) uint8 keeping the mandatory Crimson Red Eye palette."""
    fx = fx or {}
    cam_dx = float(fx.get("cam_dx", 0.0))
    cam_dy = float(fx.get("cam_dy", 0.0))
    eye_y_off = float(fx.get("eye_y_off", 0.0))
    eye_er = float(fx.get("eye_er", ER))
    eye_tilt = float(fx.get("eye_tilt", 0.0))
    eye_bend = float(fx.get("eye_bend", 0.0))
    field_vis = float(np.clip(fx.get("field_vis", 1.0), 0.0, 1.0))
    pull_s = float(np.clip(fx.get("pull_s", 0.0), 0.0, 1.0))
    antic_s = float(np.clip(fx.get("antic_s", 0.0), 0.0, 1.0))
    blast_age = fx.get("blast_age", None)
    crash_age = fx.get("crash_age", None)
    drip_amt = float(np.clip(fx.get("drip_amt", 0.0), 0.0, 1.0))
    pushes = fx.get("pushes", ())
    silence = bool(fx.get("silence", False))
    after_age = fx.get("after_age", None)
    show_cursor = bool(fx.get("show_cursor", True))
    cur_x = float(fx.get("cur_x", mx))
    cur_y = float(fx.get("cur_y", my))
    cur_alert = bool(fx.get("cur_alert", False))
    override_op = fx.get("override_op", None)
    gaze_target = fx.get("gaze_target", None)
    standoff_s = float(np.clip(fx.get("standoff_s", 0.0), 0.0, 1.0))
    extra_glitch = float(fx.get("glitch", 0.0))
    chrom_shift = int(fx.get("chrom_shift", 0))

    crimson = np.array([1.0, 0.07, 0.12], dtype=np.float32)
    bone = np.array([0.97, 0.94, 0.88], dtype=np.float32)
    deep_red = np.array([0.62, 0.03, 0.06], dtype=np.float32)

    if silence:
        canvas = np.zeros((H, W, 3), dtype=np.uint8)
        if show_cursor:
            _stamp_cursor(canvas, cur_x, cur_y, s, alert=False)
        return canvas

    # Post-SHUT 6 outward concentric crimson-and-bone rings looping gracefully to frame 0
    if after_age is not None and after_age >= 0.0:
        px_a = s["px"] - cam_dx
        py_a = s["py"] - cam_dy
        rx_a = (px_a - EX) / (ER * 0.96)
        ry_a = (py_a - EY) / (ER * 0.72)
        d_ell = np.sqrt(rx_a * rx_a + ry_a * ry_a + 1e-6)
        L_ring = np.zeros_like(d_ell)
        R_ring = np.ones_like(d_ell) * 0.85
        for k in range(6):
            r_center = 0.22 + after_age * (0.78 + 0.14 * k) + k * 0.24
            width = 0.055 + 0.024 * after_age
            fade = float(np.exp(-max(0.0, after_age - 0.18) * 0.72))
            ring_v = np.exp(-((d_ell - r_center) / width) ** 2) * fade
            L_ring = np.maximum(L_ring, ring_v)
            R_ring = np.where(ring_v > 0.45, 0.36, R_ring)
        dot_t = np.clip((d_ell - 1.20) * 0.72, 0.0, 0.86)
        dot_keep = np.where(d_ell > 1.25, (s["dot_mask"] > dot_t).astype(np.float32), 1.0)
        L_ring *= dot_keep
        Lc = np.clip(L_ring.reshape(R, 2, C, 2).mean((1, 3)), 0.0, 1.0) ** 0.82
        Rc = np.clip(R_ring.reshape(R, 2, C, 2).mean((1, 3)), 0.0, 1.0)
        idx_c = np.clip((Lc * len(RAMP)).astype(np.int32), 0, len(RAMP) - 1)
        G = np.where(Lc > 0.06, RAMP[idx_c], 32)
        k_c = Rc[..., None]
        col = (bone * (1.0 - k_c) + crimson * k_c) * np.clip(0.42 + 0.92 * Lc, 0.0, 1.0)[..., None]
        glyphs = s["lut"][G].transpose(0, 2, 1, 3).reshape(R * CH, C * CW)
        rgb = np.repeat(np.repeat(col * 255.0, CH, axis=0), CW, axis=1)
        return np.clip(glyphs[..., None] * rgb, 0, 255).astype(np.uint8)

    px = s["px"] - cam_dx
    py = s["py"] - cam_dy
    ecx = EX
    ecy = EY + eye_y_off
    eer = max(eye_er, 60.0)
    dx_e = px - ecx
    dy_e = py - ecy

    beat_phase = t % 0.85
    p1_b = np.exp(-((beat_phase - 0.10) / 0.06) ** 2)
    p2_b = 0.6 * np.exp(-((beat_phase - 0.26) / 0.05) ** 2)
    pu = float(min(p1_b + p2_b, 1.2))

    blink_t = t % 4.3
    op = 1.0 - 0.97 * np.exp(-((blink_t - 4.0) / 0.06) ** 2)
    for tc in clicks:
        flinch_d = (t - (tc + 0.04)) / 0.05
        op *= 1.0 - 0.78 * np.exp(-(flinch_d ** 2))
    if override_op is not None:
        op = float(override_op)
    op = float(np.clip(op, 0.0, 1.15))

    tx, ty = (mx, my) if gaze_target is None else gaze_target
    lag = 0.42 if gaze_target is not None else 0.28
    s["gx"] += (tx - s["gx"]) * lag
    s["gy"] += (ty - s["gy"]) * lag
    if fx.get("lock_stare", False):
        yaw, pitch = 0.0, 0.0
    else:
        yaw = float(np.clip(np.arctan2(s["gx"] - ecx, 510.0) * 1.32, -0.68, 0.68))
        pitch = float(np.clip(np.arctan2(s["gy"] - ecy, 510.0) * 1.32, -0.56, 0.56))
    sac = 0.018 * np.sin(t * 2.1) * (np.sin(t * 11.7) > 0.82)
    yaw += 0.012 * np.sin(t * 37.0) * np.sin(t * 3.1) + sac

    d_mouse = np.hypot(tx - ecx, ty - ecy) / eer
    near = np.clip(1.25 - d_mouse, 0.0, 1.0)
    pr = 0.36 + 0.08 * np.sin(t * 0.9) - 0.15 * near + 0.05 * pu
    pr += 0.12 * float(np.clip((speed - 200.0) / 1500.0, 0.0, 1.0))
    pr += 0.36 * pull_s - 0.10 * antic_s - 0.12 * standoff_s
    if fx.get("lock_stare", False):
        pr = max(pr, 0.44 + 0.04 * pu)
    for tc in clicks:
        dil_d = (t - (tc + 0.20)) / 0.22
        pr += 0.22 * np.exp(-(dil_d ** 2))
    pr = float(np.clip(pr, 0.18, 0.92))

    ux = dx_e / eer
    uy = dy_e / eer
    rr = ux * ux + uy * uy
    inball = rr < 1.0
    nz = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0))
    scl = 0.98 * (0.55 + 0.45 * (nz ** 0.5))

    cyw, syw, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    x1 = ux * cyw - nz * syw
    z1 = ux * syw + nz * cyw
    y2 = uy * cp - z1 * sp
    z2 = uy * sp + z1 * cp
    th = np.arccos(np.clip(z2, -1.0, 1.0))
    phi = np.arctan2(y2, x1)

    IRIS, LIMB = 0.40, 0.05
    pup = pr * IRIS
    tw_ = (0.25 * np.sin(t * 1.7) + 0.9 * (pr - 0.36) + 1.15 * eye_bend * (0.4 + 0.6 * pull_s)) * np.clip(1.0 - th / IRIS, 0.0, 1.0)
    fib = 0.5 + 0.5 * np.sin((phi + tw_) * 70.0 + 3.0 * np.sin(phi * 9.0) + th * 8.0 - pr * 6.0)
    q = np.clip((th - pup) / max(IRIS - pup, 1e-4), 0.0, 1.0)
    q_glow = np.exp(-((q - 0.35) / 0.25) ** 2)
    iris_l = (0.38 + 0.62 * fib) * (0.65 + 0.5 * q_glow)
    iris_l *= 1.0 - 0.75 * sm((th - (IRIS - LIMB)) / LIMB)
    iris_red = 0.72 + 0.28 * fib

    vmap = s["veins"]
    n_ = vmap.shape[0]
    sth = np.sin(th)
    vu = np.clip((sth * np.cos(phi) * 0.5 + 0.5) * (n_ - 1), 0, n_ - 1).astype(np.int32)
    vv = np.clip((sth * np.sin(phi) * 0.5 + 0.5) * (n_ - 1), 0, n_ - 1).astype(np.int32)
    vein = vmap[vv, vu] * sm((th - 0.46) / 0.35) * (0.6 + 0.55 * pu + 0.35 * antic_s + 0.25 * standoff_s)

    pr_ = max(float(np.sin(pup)), 1e-4)
    wob = 1.0 + 0.07 * np.sin(phi * 5.0 + t * 6.3) + 0.045 * np.sin(phi * 9.0 - t * 9.1)
    rn = (sth / pr_) / wob
    inpup = rn < 1.0

    sclera_l = scl * s["grain"] * (1.0 - 0.45 * vein)
    lum = np.where(inpup, 0.0, np.where(th < IRIS, iris_l, sclera_l))
    red = np.where(inpup, 0.0, np.where(th < IRIS, iris_red, np.clip(vein * 1.85 + 0.10, 0.0, 1.0)))
    rim_boost = 0.7 + 0.55 * pu + 0.65 * pull_s + 0.75 * antic_s + 0.45 * standoff_s
    rim = np.exp(-((rn - 1.16) / 0.16) ** 2) * (th < IRIS) * rim_boost
    lum = np.where(inpup, lum, np.clip(lum + 0.95 * rim, 0.0, 1.0))
    red = np.where(inpup, red, np.clip(red + 0.95 * rim, 0.0, 1.0))

    zs = eer / ER
    hl1 = np.exp(-(((px - (ecx - 72.0 * zs)) / (20.0 * zs)) ** 2 + ((py - (ecy - 56.0 * zs)) / (16.0 * zs)) ** 2))
    hl2 = 0.75 * np.exp(-(((px - (ecx + (tx - ecx) * 0.18)) / (7.5 * zs)) ** 2 + ((py - (ecy + (ty - ecy) * 0.18)) / (7.5 * zs)) ** 2))
    hl = hl1 + hl2
    lum = np.clip(lum + hl * 0.95, 0.0, 1.0)
    red = red * (1.0 - np.clip(hl, 0.0, 1.0))

    # Tilted & S-bent eyelid socket
    ct, st_ = np.cos(eye_tilt), np.sin(eye_tilt)
    lx = dx_e * ct + dy_e * st_
    ly = -dx_e * st_ + dy_e * ct
    hw = eer * 0.86
    xr = np.clip(lx / hw, -1.0, 1.0)
    shape = np.clip(1.0 - xr * xr, 0.0, 1.0) ** 0.85
    in_hw = np.abs(lx) < hw
    ly_bent = ly - eye_bend * eer * 0.085 * xr * (1.0 - 0.35 * xr * xr)

    up_open = -eer * 0.50 * shape * (0.06 + 0.94 * op) - 4.0
    lo_base = eer * 0.36 * shape * (0.20 + 0.80 * op) + 3.0
    if shut == 0.0:
        s["last_op"] = op
        shut_e = 0.0
        up_y = up_open
        lo_y = np.maximum(lo_base, up_y + 1.0)
    else:
        op_start = s.get("last_op", 1.0)
        up_start = -eer * 0.50 * shape * (0.06 + 0.94 * op_start) - 4.0
        lo_start = eer * 0.36 * shape * (0.20 + 0.80 * op_start) + 3.0
        lo_shut = eer * 0.36 * shape + 3.0
        shut_e = float(sm(shut))
        up_y = up_start + (lo_shut - up_start) * shut_e
        lo_y = np.maximum(lo_start + (lo_shut - lo_start) * shut_e, up_y)

    opening = (ly_bent > up_y) & (ly_bent < lo_y) & in_hw
    shadow = np.clip(1.0 - (ly_bent - up_y) / (65.0 * zs), 0.0, 1.0) ** 1.6
    lum *= 1.0 - 0.75 * shadow
    dist_lid = np.minimum(np.abs(ly_bent - up_y), np.abs(ly_bent - lo_y))

    # 6 Concentric gaze-warped crimson ripple rings
    dx_n = dx_e / eer
    dy_n = dy_e / eer
    gw_x = float(np.clip((s["gx"] - ecx) / eer, -1.0, 1.0))
    gw_y = float(np.clip((s["gy"] - ecy) / eer, -1.0, 1.0))
    warp_str = 0.14 + 0.16 * abs(eye_bend)
    rx_f = (dx_n - warp_str * gw_x * (dy_n ** 2) * 0.55) / 0.96
    ry_f = (dy_n - warp_str * gw_y * (dx_n ** 2) * 0.55) / 0.72
    d_ell = np.sqrt(rx_f * rx_f + ry_f * ry_f + 1e-6)
    ang_f = np.arctan2(ry_f, rx_f)

    d_warp = d_ell.copy()
    shock_glow = np.zeros_like(d_ell)
    for t_p, ox, oy in pushes:
        age = t - t_p
        if 0.0 <= age < 1.9:
            front = age * 920.0
            dp = np.hypot(px - ox, py - oy)
            band = np.exp(-((dp - front) / 68.0) ** 2) * np.exp(-age * 2.2)
            spring = np.sin(age * 21.0) * np.exp(-age * 3.6) * np.clip(1.0 - dp / 540.0, 0.0, 1.0)
            d_warp = d_warp - 0.28 * band - 0.14 * spring
            shock_glow += 1.35 * band

    streaks = np.zeros_like(d_ell)
    if pull_s > 0.01:
        swirl_phase = t * 5.2 * pull_s - d_ell * 8.5
        d_warp = d_warp + t * 0.34 * pull_s - 0.24 * pull_s * np.exp(-d_ell * 0.6)
        radial_s = (0.5 + 0.5 * np.sin(ang_f * 26.0 + swirl_phase)) ** 4.0
        streaks = radial_s * pull_s * np.clip(1.55 - d_ell * 0.55, 0.0, 1.0)

    ring_phase = d_warp * 25.0 - t * 4.0 + 0.6 * np.sin(ang_f * 2.0 + t * 0.8 + eye_tilt * 3.0)
    ring_crest = (0.5 + 0.5 * np.cos(ring_phase)) ** 2.3
    ring_env = np.clip(1.22 - 0.52 * d_ell, 0.0, 1.0)
    dot_thresh = np.clip((d_ell - 1.15) * 0.72, 0.0, 0.86)
    dot_keep = np.where(d_ell > 1.18, (s["dot_mask"] > dot_thresh).astype(np.float32), 1.0)
    ripple_l = (0.14 + 0.72 * ring_crest) * ring_env * dot_keep + streaks * 0.68

    base_skin = s["skin_base"] * np.clip(0.45 + dist_lid / 90.0, 0.0, 1.0)
    skin_l = (0.34 * base_skin + 0.74 * ripple_l) * field_vis
    crest_cool = 0.42 * (ring_crest > 0.72) * (d_ell < 1.28)
    skin_red = np.clip(0.58 + 0.34 * np.exp(-dist_lid / 26.0) + s["sveins"] * (0.45 + 0.4 * pu) - crest_cool, 0.22, 1.0)

    if antic_s > 0.01:
        charge_ring = np.exp(-((d_ell - 0.86) / 0.14) ** 2) * antic_s
        skin_l = np.clip(skin_l + charge_ring * 0.65, 0.0, 1.0)
        skin_red = np.clip(skin_red - charge_ring * 0.30, 0.20, 1.0)

    blast_ring_l = np.zeros_like(d_ell)
    blast_ring_r = np.ones_like(d_ell)
    if blast_age is not None and blast_age >= 0.0:
        dist_e = np.hypot(dx_e, dy_e)
        front_b = blast_age * 1350.0
        wipe_mask = sm((dist_e - (front_b - 25.0)) / 55.0)
        skin_l *= wipe_mask
        ring_w = 56.0 + 42.0 * np.exp(-blast_age * 5.0)
        ring_b = np.exp(-((dist_e - front_b) / ring_w) ** 2) * np.exp(-blast_age * 1.65)
        fw_cos = 0.45 + 0.55 * np.cos(d_ell * 34.0 - blast_age * 42.0)
        fw_sin = 0.65 + 0.35 * np.sin(py * 0.28 + blast_age * 20.0)
        flash_w = fw_cos * fw_sin * float(np.exp(-blast_age / 0.14))
        blast_ring_l = np.clip(1.45 * ring_b + 1.15 * flash_w, 0.0, 1.5)
        blast_ring_r = np.clip(0.88 - 0.62 * np.clip(blast_ring_l, 0.0, 1.0), 0.18, 1.0)

    drip_l = np.zeros_like(d_ell)
    if drip_amt > 0.01:
        n_d = len(s["drip_len"])
        xr_w = np.clip(dx_e / hw, -1.0, 1.0)
        shape_w = np.clip(1.0 - xr_w * xr_w, 0.0, 1.0) ** 0.85
        in_hw_w = np.abs(dx_e) < hw
        dc = np.clip(((dx_e + hw) / max(2.0 * hw, 1.0) * n_d).astype(np.int32), 0, n_d - 1)
        rim_y = ecy + eer * 0.35 * shape_w + 2.0
        cur_len = s["drip_len"][dc] * drip_amt * (0.85 + 0.15 * np.sin(t * 2.2 + s["drip_phase"][dc] * 6.28))
        dy_d = py - rim_y
        in_drip = (dy_d >= -1.0) & (dy_d <= cur_len) & in_hw_w & s["drip_active"][dc]
        taper = np.clip(1.0 - dy_d / np.maximum(cur_len, 1.0), 0.0, 1.0)
        drop_pos = ((t * s["drip_speed"][dc] * 0.45 + s["drip_phase"][dc]) % 1.0) * cur_len
        droplet = np.exp(-((dy_d - drop_pos) / 7.0) ** 2)
        val_d = np.clip(0.28 + 0.58 * taper + 0.45 * droplet, 0.0, 1.0) * drip_amt
        drip_l = np.where(in_drip, val_d, 0.0)

    L = np.where(opening & inball, lum, skin_l)
    Rd = np.where(opening & inball, red, skin_red)

    L = np.where(drip_l > 0.02, np.maximum(L, drip_l), L)
    Rd = np.where(drip_l > 0.02, np.maximum(Rd, 0.96), Rd)

    rim_lid = (np.abs(ly_bent - up_y) < 3.5 + 7.0 * shut_e) | (np.abs(ly_bent - lo_y) < 3.0 + 7.0 * shut_e)
    lid_glow = 0.06 + 0.38 * (1.0 - field_vis) * (1.0 - shut_e) + 0.35 * antic_s
    L = np.where(rim_lid & in_hw, np.clip(lid_glow, 0.0, 1.0), L)
    Rd = np.where(rim_lid & in_hw, 0.95, Rd)

    if np.any(shock_glow > 0.01):
        L = np.clip(L + shock_glow * 0.95, 0.0, 1.0)
        Rd = np.clip(Rd - shock_glow * 0.48, 0.15, 1.0)
    if np.any(blast_ring_l > 0.01):
        L = np.clip(L + blast_ring_l, 0.0, 1.0)
        Rd = np.where(blast_ring_l > 0.15, np.minimum(Rd, blast_ring_r), Rd)

    if crash_age is not None and 0.0 <= crash_age < 0.25:
        cf = float(np.exp(-crash_age / 0.09))
        L = np.clip(L + cf * (0.55 + 0.45 * np.cos(d_ell * 22.0)), 0.0, 1.0)
        Rd = np.clip(Rd * (1.0 - 0.55 * cf), 0.15, 1.0)

    Lc = np.clip(L.reshape(R, 2, C, 2).mean((1, 3)), 0.0, 1.0) ** 0.85
    Rc = np.clip(Rd.reshape(R, 2, C, 2).mean((1, 3)), 0.0, 1.0)
    g_idx = np.clip((Lc * len(RAMP)).astype(np.int32), 0, len(RAMP) - 1)
    G = np.where(Lc > 0.06, RAMP[g_idx], 32)
    k = Rc[..., None]
    col = (bone * (1.0 - k) + crimson * k) * np.clip(0.45 + 0.92 * Lc, 0.0, 1.0)[..., None]

    sparks_xy = None
    debris = _compute_debris(t, s, fx, ecy)
    if debris is not None:
        px_b, py_b, chars_b, bri_b, red_b, is_spark = debris
        gr = np.rint(py_b / CH - 0.5).astype(np.int32)
        gc = np.rint(px_b / CW - 0.5).astype(np.int32)
        inb = (gr >= 0) & (gr < R) & (gc >= 0) & (gc < C) & (bri_b > 0.06)
        if np.any(inb):
            gi_r, gi_c = gr[inb], gc[inb]
            br, rk, ch_v = bri_b[inb], red_b[inb], chars_b[inb]
            order = np.argsort(br)
            gi_r, gi_c, br, rk, ch_v = gi_r[order], gi_c[order], br[order], rk[order], ch_v[order]
            G[gi_r, gi_c] = ch_v
            tint = bone[None, :] * (1.0 - rk[:, None]) + crimson[None, :] * rk[:, None]
            col[gi_r, gi_c] = tint * np.clip(0.35 + 0.95 * br, 0.0, 1.0)[:, None]

        sp_mask = is_spark & (bri_b > 0.28) & (px_b >= 2) & (px_b < W - 2) & (py_b >= 2) & (py_b < H - 2)
        if np.any(sp_mask):
            sparks_xy = (px_b[sp_mask].astype(np.int32), py_b[sp_mask].astype(np.int32), bri_b[sp_mask], red_b[sp_mask])

    g = extra_glitch
    for tc in clicks:
        c_d = (t - (tc + 0.05)) / 0.09
        g = max(g, 0.85 * float(np.exp(-(c_d ** 2))))
    for t_p, _, _ in pushes:
        age_p = t - t_p
        if 0.0 <= age_p < 0.25:
            p_d = age_p / 0.09
            g = max(g, 0.82 * float(np.exp(-(p_d ** 2))))
    if pull_s > 0.55:
        g = max(g, (pull_s - 0.55) * 1.45)
    if blast_age is not None and 0.0 <= blast_age < 0.35:
        g = max(g, float(np.exp(-blast_age / 0.11)))
    if crash_age is not None and 0.0 <= crash_age < 0.28:
        g = max(g, float(np.exp(-crash_age / 0.10)))

    if g > 0.05:
        g_cl = min(g, 1.2)
        rnd = s["rnd"][int(t * 23) % 64]
        band = rnd > 1.0 - 0.35 * g_cl
        shift = ((rnd * 97).astype(np.int32) % 15 - 7) * band * (1.0 + 2.0 * g_cl)
        for r_idx in range(R):
            sh = int(shift[r_idx])
            if sh:
                G[r_idx] = np.roll(G[r_idx], sh)
                col[r_idx] = np.roll(col[r_idx], sh, axis=0)
        scr = (s["ph"] > 1.0 - 0.24 * g_cl) & band[:, None]
        scr_idx = (s["ph"] * 91 + t * 30).astype(np.int32) % len(SCR)
        G = np.where(scr, SCR[scr_idx], G)

    glyphs = s["lut"][G].transpose(0, 2, 1, 3).reshape(R * CH, C * CW)
    rgb = np.repeat(np.repeat(col * 255.0, CH, axis=0), CW, axis=1)
    canvas = np.clip(glyphs[..., None] * rgb, 0, 255).astype(np.uint8)

    if sparks_xy is not None:
        spx, spy, sbri, srk = sparks_xy
        rr_c = np.clip((bone[0] * (1.0 - srk) + crimson[0] * srk) * sbri * 255.0, 0, 255).astype(np.uint8)
        gg_c = np.clip((bone[1] * (1.0 - srk) + deep_red[1] * srk) * sbri * 255.0, 0, 255).astype(np.uint8)
        bb_c = np.clip((bone[2] * (1.0 - srk) + deep_red[2] * srk) * sbri * 255.0, 0, 255).astype(np.uint8)
        canvas[spy, spx, 0] = np.maximum(canvas[spy, spx, 0], rr_c)
        canvas[spy, spx, 1] = np.maximum(canvas[spy, spx, 1], gg_c)
        canvas[spy, spx, 2] = np.maximum(canvas[spy, spx, 2], bb_c)
        nx_c = np.minimum(spx + 1, W - 1)
        canvas[spy, nx_c, 0] = np.maximum(canvas[spy, nx_c, 0], rr_c)

    c_sh = chrom_shift or (int(round(g * 4.5)) if g > 0.35 else 0)
    if c_sh > 0:
        shifted_r = (np.roll(canvas[..., 0], c_sh, axis=1) * 0.65).astype(np.uint8)
        canvas[..., 0] = np.maximum(canvas[..., 0], shifted_r)

    if show_cursor:
        _stamp_cursor(canvas, cur_x, cur_y, s, alert=cur_alert)

    return canvas


# ---------------- Synchronized Procedural DSP Sound Engine ----------------

_sfx_rng = np.random.default_rng(7)


def _t(sec):
    return np.arange(max(int(SR * sec), 0), dtype=np.float64) / SR


def _noise(n, lo, hi, rng_obj=None):
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    r = _sfx_rng if rng_obj is None else rng_obj
    spec = np.fft.rfft(r.standard_normal(n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    spec[(f < lo) | (f > hi)] = 0.0
    y = np.fft.irfft(spec, n)
    return y / (np.abs(y).max() + 1e-9)


def _lowpass_fft(x, fc):
    n = len(x)
    if n == 0:
        return x
    f = np.fft.rfftfreq(n, 1.0 / SR)
    gain = 1.0 / np.sqrt(1.0 + (f / max(fc, 40.0)) ** 4)
    return np.fft.irfft(np.fft.rfft(x) * gain, n)


def _bandpass_fft(x, lo, hi):
    n = len(x)
    if n == 0:
        return x
    f = np.fft.rfftfreq(n, 1.0 / SR)
    mid = max(np.sqrt(lo * hi), 2.0)
    z = (np.log(np.maximum(f, 1.0)) - np.log(mid)) / 0.55
    mask = np.exp(-0.5 * (z ** 2))
    mask[0] = 0.0
    return np.fft.irfft(np.fft.rfft(x) * mask, n)


def _sweep(t, f0, f1):
    if len(t) == 0:
        return np.zeros(0, dtype=np.float64)
    f_start = max(f0, 1.0)
    f_end = max(f1, 1.0)
    f = f_start * (f_end / f_start) ** (t / (t[-1] + 1e-9))
    return np.sin(2.0 * np.pi * np.cumsum(f) / SR)


def _sweep_curve(t, pts):
    if len(t) == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    u = t / (t[-1] + 1e-9)
    xp = [p[0] for p in pts]
    fp = [np.log(max(p[1], 1.0)) for p in pts]
    f = np.exp(np.interp(u, xp, fp))
    return np.sin(2.0 * np.pi * np.cumsum(f) / SR), f


def _finish(x, peak=0.85, a_sec=0.003, r_sec=0.015):
    if len(x) == 0:
        return x.astype(np.float32)
    x = x / (np.abs(x).max() + 1e-9) * peak
    a = min(int(SR * a_sec), len(x) // 4)
    r = min(int(SR * r_sec), len(x) // 4)
    if a > 0:
        x[:a] *= np.linspace(0.0, 1.0, a)
    if r > 0:
        x[-r:] *= np.linspace(1.0, 0.0, r)
    return x.astype(np.float32)


def _reverb_stereo(x, sec=1.0, mix=0.3):
    n_in = len(x)
    if n_in == 0:
        return np.zeros((0, 2), dtype=np.float32)
    n = max(int(SR * sec), 64)
    size = 1 << int(np.ceil(np.log2(n_in + n)))
    dry = np.pad(x, (0, n))
    dry_n = dry / (np.abs(dry).max() + 1e-9)
    out = np.zeros((n_in + n, 2), dtype=np.float32)
    fx_fft = np.fft.rfft(x, size)
    for ch in range(2):
        ir = _noise(n, 140, 5200) * np.exp(-np.arange(n) / n * 5.2)
        wet = np.fft.irfft(fx_fft * np.fft.rfft(ir, size), size)[: n_in + n]
        wet_n = wet / (np.abs(wet).max() + 1e-9)
        out[:, ch] = ((1.0 - mix) * dry_n + mix * wet_n).astype(np.float32)
    return out


def _formant(x, peaks):
    n = len(x)
    if n == 0:
        return x
    f = np.fft.rfftfreq(n, 1.0 / SR)
    gain = np.zeros_like(f)
    for fc, bw, g in peaks:
        gain += g * np.exp(-((f - fc) / bw) ** 2)
    y = np.fft.irfft(np.fft.rfft(x) * gain, n)
    return y / (np.abs(y).max() + 1e-9)


def _elev_filter(x, elev):
    if abs(elev) < 0.05 or len(x) == 0:
        return x
    n = len(x)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    if elev > 0:
        lo_cut = 1.0 - 0.72 * elev * np.exp(-((f / 220.0) ** 2))
        hi_boost = 1.0 + 1.05 * elev * np.exp(-((f - 6500.0) / 3200.0) ** 2)
        gain = lo_cut * hi_boost
    else:
        e = -elev
        hi_cut = np.where(f > 2200.0, np.exp(-((f - 2200.0) / (2300.0 - 700.0 * e)) ** 2), 1.0)
        lo_boost = 1.0 + 1.25 * e * np.exp(-((f - 130.0) / 110.0) ** 2)
        gain = lo_boost * ((1.0 - e) + e * hi_cut)
    return np.fft.irfft(np.fft.rfft(x) * gain, n)


def _head_shadow(x, amount):
    if amount < 0.05 or len(x) == 0:
        return x
    n = len(x)
    f = np.fft.rfftfreq(n, 1.0 / SR)
    fc = 5600.0 - 3800.0 * amount
    gain = 1.0 / np.sqrt(1.0 + (f / max(fc, 600.0)) ** 2)
    return np.fft.irfft(np.fft.rfft(x) * gain, n)


def _spatialize(x, pan=0.0, elev=0.0, peak=0.75):
    pan = float(np.clip(pan, -1.0, 1.0))
    elev = float(np.clip(elev, -1.0, 1.0))
    if x.ndim == 2:
        l = _elev_filter(x[:, 0], elev)
        r = _elev_filter(x[:, 1], elev)
    else:
        shaped = _elev_filter(x, elev)
        l, r = shaped, shaped
    amt = abs(pan)
    delay = int(amt * 30)
    gl = 1.0 - 0.86 * max(pan, 0.0)
    gr = 1.0 + 0.86 * min(pan, 0.0)
    if pan < -0.05:
        r = _head_shadow(r, amt)
    elif pan > 0.05:
        l = _head_shadow(l, amt)
    out = np.zeros((len(l) + delay, 2), dtype=np.float32)
    if pan < 0:
        out[: len(l), 0] = l * gl
        out[delay : delay + len(r), 1] = r * gr
    else:
        out[delay : delay + len(l), 0] = l * gl
        out[: len(r), 1] = r * gr
    mx = np.abs(out).max() + 1e-9
    out = out / mx * peak
    a = min(int(SR * 0.004), len(out) // 4)
    rel = min(int(SR * 0.02), len(out) // 4)
    if a > 0:
        out[:a] *= np.linspace(0.0, 1.0, a)[:, None]
    if rel > 0:
        out[-rel:] *= np.linspace(1.0, 0.0, rel)[:, None]
    return out.astype(np.float32)


def _pan_mono_fast(x, pan):
    pan = float(np.clip(pan, -1.0, 1.0))
    delay = int(abs(pan) * 28)
    gl = 1.0 - 0.85 * max(pan, 0.0)
    gr = 1.0 + 0.85 * min(pan, 0.0)
    out = np.zeros((len(x) + delay, 2), dtype=np.float32)
    if pan < 0:
        out[: len(x), 0] = x * gl
        out[delay : delay + len(x), 1] = x * gr
    else:
        out[delay : delay + len(x), 0] = x * gl
        out[: len(x), 1] = x * gr
    return out


def _mix_at(buf, clip, start_s, gain=1.0):
    if len(clip) == 0:
        return
    if clip.ndim == 1:
        clip = np.stack((clip, clip), axis=1)
    i0 = int(round(start_s * SR))
    c0 = max(0, -i0)
    b0 = max(0, i0)
    k = min(len(buf) - b0, len(clip) - c0)
    if k > 0:
        buf[b0 : b0 + k] += clip[c0 : c0 + k] * gain


# ---------------- SFX Builders ----------------

def _sfx_wake_breath(dur=2.10):
    t = _t(dur)
    if len(t) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    u = t / (t[-1] + 1e-9)
    # Two-phase breath mirroring the drowsy twitch followed by full awakening
    env = np.where(u < 0.45, np.sin(np.pi * u / 0.45) * 0.45, np.sin(np.pi * (u - 0.45) / 0.55) ** 0.9)
    air = _bandpass_fft(_noise(len(t), 220, 2600), 420, 1650) * env
    sub = _sweep(t, 40.0, 92.0) * (u ** 1.4) * env
    mono = np.tanh(1.6 * (0.65 * air + 0.72 * sub))
    return _spatialize(_reverb_stereo(mono, 0.55, 0.28)[: len(t)], pan=0.0, elev=0.1, peak=0.58)


def _sfx_roll_orbit(dur=1.95):
    t = _t(dur)
    n = len(t)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    u = t / (t[-1] + 1e-9)
    env = np.sin(np.pi * u) ** 0.8
    tone, _ = _sweep_curve(t, [(0.0, 165), (0.35, 340), (0.70, 520), (1.0, 200)])
    tex = _bandpass_fft(_noise(n, 380, 4600), 650, 2800) * 0.65
    mono = (0.48 * tone + tex) * env
    st = _reverb_stereo(mono, 0.45, 0.26)[:n]
    ang = np.pi * 0.25 + u * (2.0 * np.pi)
    pan_curve = -np.cos(ang) * 0.88
    st[:, 0] *= (1.0 - 0.65 * np.maximum(pan_curve, 0.0)).astype(np.float32)
    st[:, 1] *= (1.0 + 0.65 * np.minimum(pan_curve, 0.0)).astype(np.float32)
    return _spatialize(st, pan=0.0, elev=0.2, peak=0.54)


def _sfx_antic_charge(dur=0.50):
    t = _t(dur)
    n = len(t)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    u = t / (t[-1] + 1e-9)
    tone = _sweep(t, 110.0, 960.0) * (u ** 1.6)
    hiss = _noise(n, 1100, 7400) * (u ** 2.1) * 0.72
    mono = np.tanh(1.8 * (tone * 0.6 + hiss))
    return _spatialize(mono, pan=0.0, elev=0.25, peak=0.60)


def _sfx_heart(intensity=1.0):
    t = _t(0.46)

    def thump(start, f0, amp):
        u = np.clip(t - start, 0.0, None)
        ph = 2.0 * np.pi * (f0 * u + 2.8 * (1.0 - np.exp(-u / 0.032)))
        env = (1.0 - np.exp(-u / 0.003)) * np.exp(-u / 0.072) * (t >= start)
        body = np.tanh(2.4 * np.sin(ph) * env)
        click = 0.18 * _noise(len(t), 120, 420) * env
        return (body + click) * amp

    sig = thump(0.0, 44.0, 1.0) + thump(0.145, 39.0, 0.65)
    return _finish(sig, min(0.92, 0.78 * intensity))


def _sfx_glitch_tick(rng_obj=None):
    r = _sfx_rng if rng_obj is None else rng_obj
    dur = float(r.uniform(0.045, 0.095))
    t = _t(dur)
    burst = _noise(len(t), 1400, 9500, r) * np.exp(-t / 0.014)
    ping = np.sin(2.0 * np.pi * r.uniform(900, 2600) * t) * np.exp(-t / 0.018) * 0.45
    chop = (np.sin(2.0 * np.pi * r.uniform(45, 95) * t) > -0.2).astype(np.float64)
    return _finish((burst + ping) * chop, 0.55, a_sec=0.001, r_sec=0.008)


def _sfx_click_snap():
    t = _t(0.24)
    snap = _noise(len(t), 1800, 10500) * np.exp(-t / 0.008) * 1.15
    thud = _sweep(t, 260.0, 46.0) * np.exp(-t / 0.055)
    mod = 1.8 * np.sin(2.0 * np.pi * 390.0 * t)
    tear = np.sin(2.0 * np.pi * 1680.0 * t + mod) * np.exp(-t / 0.022) * 0.4
    st = _reverb_stereo(np.tanh(2.0 * (snap + thud + tear)), 0.35, 0.22)
    return _spatialize(st, pan=0.0, elev=0.0, peak=0.84)


def _sfx_push_boom():
    t = _t(0.72)
    n = len(t)
    crack = _noise(n, 1600, 9800) * np.exp(-t / 0.012) * 1.2
    sub = np.tanh(2.5 * _sweep(t, 165.0, 34.0) * np.exp(-t / 0.26))
    whip_tone, _ = _sweep_curve(t, [(0.0, 1750), (0.28, 280), (0.68, 920), (1.0, 420)])
    whip_n = _bandpass_fft(_noise(n, 300, 6500), 380, 4200)
    whip = (0.55 * whip_tone + 0.85 * whip_n) * np.exp(-t / 0.30)
    mono = np.tanh(1.9 * (crack + 1.15 * sub + 0.72 * whip))
    st = _reverb_stereo(mono, 0.60, 0.24)[:n]
    width = 1.0 - np.exp(-t / 0.08)
    d = np.sin(2.0 * np.pi * 19.0 * t) * width * 0.28
    st[:, 0] *= 1.0 + d
    st[:, 1] *= 1.0 - d
    return _spatialize(st, pan=0.0, elev=0.0, peak=0.95)


def _sfx_blink_pulse():
    t = _t(0.16)
    env = np.sin(np.pi * t / (t[-1] + 1e-9)) ** 1.5
    f = _sweep(t, 340.0, 90.0) * env
    air = _noise(len(t), 350, 1900) * (env ** 1.3) * 0.45
    return _finish(f + air, 0.36, a_sec=0.004, r_sec=0.02)


def _sfx_pull_vortex(dur=4.67):
    t = _t(dur)
    n = len(t)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    u = t / (t[-1] + 1e-9)
    f1 = 52.0 * (660.0 / 52.0) ** (u ** 1.35)
    f2 = f1 * (1.015 + 0.05 * u)
    ph1 = 2.0 * np.pi * np.cumsum(f1) / SR
    ph2 = 2.0 * np.pi * np.cumsum(f2) / SR
    saw1 = 2.0 * ((ph1 / (2.0 * np.pi)) % 1.0) - 1.0
    fm = np.sin(ph2 + (1.1 + 2.8 * u) * np.sin(ph1 * 1.414))

    air = _noise(n, 280, 6800) * (0.20 + 0.80 * u)
    chop_rate = 3.0 + 21.0 * (u ** 2.2)
    chop_ph = 2.0 * np.pi * np.cumsum(chop_rate) / SR
    chop_depth = 0.14 + 0.74 * (u ** 1.8)
    gate = (1.0 - chop_depth) + chop_depth * ((0.5 + 0.5 * np.sin(chop_ph)) ** 1.4)

    arc_mask = np.abs(_noise(n, 10, 45)) > 0.35
    arcs = _noise(n, 2400, 10500) * (u ** 2.2) * arc_mask * 0.9

    core = (0.55 * saw1 + 0.65 * fm + 0.85 * air) * gate + arcs
    mono = np.tanh(1.8 * core) * (0.20 + 0.90 * (u ** 1.15))
    st = _reverb_stereo(mono, 0.38, 0.18)[:n]

    sw_rate = 1.0 + 5.8 * u
    sw = np.sin(2.0 * np.pi * np.cumsum(sw_rate) / SR) * (0.38 * (1.0 - 0.5 * u))
    st[:, 0] *= 1.0 - sw
    st[:, 1] *= 1.0 + sw

    hb = _sfx_heart(0.9)
    pos, step = 0.05, 0.72
    while pos < dur - 0.15:
        _mix_at(st, hb, pos, gain=0.40 + 0.50 * (pos / dur))
        pos += step
        step = max(0.21, step * 0.86)

    cut = min(int(SR * 0.025), n // 6)
    if cut > 0:
        st[-cut:] *= np.linspace(1.0, 0.0, cut)[:, None]
    return _spatialize(st, pan=0.0, elev=0.0, peak=0.92)


def _sfx_blast_shockwave():
    t = _t(2.2)
    n = len(t)
    crack = _noise(n, 2200, 11500) * np.exp(-t / 0.015) * 1.45
    sub = np.tanh(3.2 * _sweep(t, 195.0, 24.0) * np.exp(-t / 0.62)) * 1.3
    rush_raw = _noise(n, 80, 9500)
    r1 = rush_raw * np.exp(-t / 0.14) * 0.9
    r2 = _lowpass_fft(rush_raw, 1600.0) * np.exp(-t / 0.48) * 0.75
    r3 = _lowpass_fft(rush_raw, 280.0) * np.exp(-t / 1.35) * 0.95
    body = np.tanh(2.1 * (crack + sub + r1 + r2 + r3))
    st = _reverb_stereo(body, 1.55, 0.30)[:n]

    for _ in range(20):
        s_t = float(_sfx_rng.uniform(0.01, 0.52))
        tick = _sfx_glitch_tick()
        pan_k = float(_sfx_rng.choice([-1.0, 1.0]) * _sfx_rng.uniform(0.35, 1.0))
        el_k = float(_sfx_rng.uniform(-0.8, 0.8))
        _mix_at(st, _spatialize(tick, pan=pan_k, elev=el_k, peak=0.42), s_t, gain=0.72)
    return _spatialize(st, pan=0.0, elev=0.0, peak=0.98)


def _sfx_debris_rain(dur=3.35):
    t = _t(dur)
    n = len(t)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    env_r = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) ** 0.35
    rumble = _lowpass_fft(_noise(n, 35, 280), 190.0) * 0.44 * env_r
    st = np.stack((rumble, rumble * 0.95), axis=1).astype(np.float32)

    for _ in range(int(24 * dur)):
        pos = float(_sfx_rng.uniform(0.0, max(dur - 0.08, 0.05)))
        sp_t = _t(0.04)
        spk = _noise(len(sp_t), 3200, 10800) * np.exp(-sp_t / 0.008)
        pan_k = float(_sfx_rng.uniform(-0.98, 0.98))
        _mix_at(st, _pan_mono_fast(spk * 0.28, pan_k), pos, gain=float(_sfx_rng.uniform(0.25, 0.72)))

    for _ in range(int(6 * dur)):
        pos = float(_sfx_rng.uniform(0.05, max(dur - 0.14, 0.1)))
        dt_ = _t(0.09)
        f0 = float(_sfx_rng.uniform(520.0, 1180.0))
        drop = _sweep(dt_, f0, f0 * 0.42) * np.exp(-dt_ / 0.024) * 0.25
        _mix_at(st, _pan_mono_fast(drop, float(_sfx_rng.uniform(-0.55, 0.55))), pos, gain=0.68)
    return _spatialize(st, pan=0.0, elev=0.0, peak=0.52)


def _sfx_twist_form_sphere(dur=3.65):
    t = _t(dur)
    n = len(t)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    u = t / (t[-1] + 1e-9)
    pack_u = np.clip(u / 0.72, 0.0, 1.0)
    f_core = 78.0 * (460.0 / 78.0) ** (pack_u ** 1.25)
    ph = 2.0 * np.pi * np.cumsum(f_core) / SR
    orb_mod = np.sin(ph) + 0.55 * np.sin(ph * 1.414 + 0.8 * np.sin(ph * 0.5)) + 0.35 * np.sin(ph * 2.76) * pack_u
    sh_ph = 2.0 * np.pi * np.cumsum(2.0 + 7.2 * pack_u) / SR
    shimmer = _noise(n, 900, 6800) * (0.2 + 0.8 * pack_u) * (0.55 + 0.45 * np.sin(sh_ph))
    hover_trem = 0.78 + 0.22 * np.sin(2.0 * np.pi * 17.0 * t) * (u > 0.70)

    mono = np.tanh(1.5 * (orb_mod * 0.58 + shimmer * 0.35)) * (0.26 + 0.74 * pack_u) * hover_trem
    st = _reverb_stereo(mono, 0.95, 0.30)[:n]
    orbit_rate = 1.0 + 5.8 * pack_u
    orb_pan = np.sin(2.0 * np.pi * np.cumsum(orbit_rate) / SR) * (1.0 - 0.82 * (pack_u ** 1.5))
    st[:, 0] *= 1.0 - 0.65 * orb_pan
    st[:, 1] *= 1.0 + 0.65 * orb_pan
    return _spatialize(st, pan=0.0, elev=0.55, peak=0.80)


def _sfx_fall_and_crash(fall_dur=0.90, tail_dur=0.42):
    tf = _t(fall_dur)
    nf = len(tf)
    uf = tf / (tf[-1] + 1e-9) if nf else np.zeros(0)
    f_drop = 1040.0 * (60.0 / 1040.0) ** (uf ** 2.15)
    whistle = np.sin(2.0 * np.pi * np.cumsum(f_drop) / SR) * (0.24 + 0.76 * uf)
    wind = _bandpass_fft(_noise(nf, 180, 6200), 260, 2900) * (0.18 + 1.15 * (uf ** 2.0))
    fall_st = _spatialize(np.tanh(1.5 * (whistle + wind)), pan=0.0, elev=0.25, peak=0.82)

    tc = _t(tail_dur)
    nc = len(tc)
    anvil = np.tanh(3.4 * _sweep(tc, 185.0, 22.0) * np.exp(-tc / 0.24)) * 1.35
    crunch = _noise(nc, 120, 9200) * np.exp(-tc / 0.085) * 1.35
    shat = _noise(nc, 2600, 11500) * np.exp(-tc / 0.018) * 1.25
    crash_st = _reverb_stereo(np.tanh(2.4 * (anvil + crunch + shat)), 0.7, 0.24)[:nc]
    fade_n = min(int(SR * 0.20), nc // 2)
    if fade_n > 0:
        crash_st[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]
    crash_st = _spatialize(crash_st, pan=0.0, elev=-0.45, peak=0.98)
    return np.concatenate((fall_st, crash_st), axis=0).astype(np.float32)


def _sfx_final_eye_and_shut(shriek_dur=1.52, shut_tail=2.35):
    total = shriek_dur + shut_tail
    t = _t(total)
    n = len(t)
    wob = 1.0 + 0.025 * np.sin(2.0 * np.pi * 17.0 * t) + 0.016 * _noise(n, 6, 40)
    bow = np.zeros(n, dtype=np.float64)
    for f_base in (1108.0, 1175.0, 1661.0, 2349.0):
        bow += 2.0 * ((np.cumsum(f_base * wob) / SR) % 1.0) - 1.0
    screech = _formant(bow + 0.65 * _noise(n, 1600, 9800), [(1350, 320, 1.0), (2650, 480, 1.2), (4200, 720, 0.85)])
    # Alive adrenaline pulse during extended 1.52s stare
    stare_pulse = 0.86 + 0.14 * np.sin(2.0 * np.pi * 6.5 * t)
    impact = _sweep(t, 160.0, 28.0) * np.exp(-t / 0.24) * 1.15
    env_sh = np.minimum(t / 0.018, 1.0) * np.where(t < shriek_dur, stare_pulse, np.exp(-(t - shriek_dur) / 0.05))

    raw = np.tanh(2.8 * (screech * env_sh + impact * (t < 0.55)))
    muffled = _lowpass_fft(raw, 540.0)
    muff_mix = np.clip((t - shriek_dur) / 0.09, 0.0, 1.0)
    body = (1.0 - muff_mix) * raw + muff_mix * muffled * 0.45

    ring_env = np.clip(t / 0.04, 0.0, 1.0) * np.exp(-np.clip(t - shriek_dur, 0.0, None) / 0.62)
    ring = 0.20 * (np.sin(2.0 * np.pi * 3880.0 * t) + 0.45 * np.sin(2.0 * np.pi * 4120.0 * t)) * ring_env

    u_sh = np.clip(t - shriek_dur, 0.0, None)
    thud_ph = 2.0 * np.pi * (92.0 * u_sh - 18.0 * u_sh * u_sh)
    shut_thud = (t >= shriek_dur) * np.tanh(2.6 * np.sin(thud_ph) * np.exp(-u_sh / 0.08)) * 1.15

    st = _reverb_stereo(body + shut_thud, 1.0, 0.22)[:n]
    st[:, 0] += (ring * 0.72).astype(np.float32)
    st[:, 1] += (ring * 0.72).astype(np.float32)

    for k in range(6):
        rt = shriek_dur + 0.16 + k * 0.22
        dt_r = _t(0.38)
        f_r = 220.0 * (0.86 ** k)
        ping = (np.sin(2.0 * np.pi * f_r * dt_r) + 0.35 * np.sin(2.0 * np.pi * f_r * 2.02 * dt_r)) * np.exp(-dt_r / 0.13)
        pan_r = (-1.0 if k % 2 == 0 else 1.0) * (0.25 + 0.12 * k)
        _mix_at(st, _spatialize(ping, pan=pan_r, elev=0.0, peak=0.38 * (0.86 ** k)), rt, gain=0.88)

    return _spatialize(st, pan=0.0, elev=0.0, peak=0.98)


def _ambient_bed():
    t = _t(16.0)
    drone = sum(np.sin(2.0 * np.pi * f * t) for f in (38.0, 38.3125, 57.0, 76.125)) / 4.0
    drone = np.tanh(2.2 * drone) * (0.68 + 0.32 * np.sin(2.0 * np.pi * 0.125 * t))
    orbit = np.sin(2.0 * np.pi * 0.0625 * t)
    air = _noise(len(t), 1200, 3200) * ((0.5 + 0.5 * np.sin(2.0 * np.pi * 0.1875 * t)) ** 2)
    sub_pulse = np.sin(2.0 * np.pi * 114.0 * t) * ((0.5 + 0.5 * np.cos(2.0 * np.pi * 0.25 * t)) ** 3) * 0.08
    left = drone * 0.72 + sub_pulse + air * 0.16 * (0.6 - 0.4 * orbit)
    right = drone * 0.72 + sub_pulse + air * 0.16 * (0.6 + 0.4 * orbit)
    return np.stack((left, right), axis=1).astype(np.float32)


def _motion_ripple_loop():
    t = _t(2.0)
    wave = 0.5 - 0.5 * np.cos(2.0 * np.pi * 0.5 * t)
    f = 240.0 + 380.0 * wave
    hum = np.sin(2.0 * np.pi * np.cumsum(f) / SR) * 0.42
    tex = _bandpass_fft(_noise(len(t), 700, 4200), 900, 3100) * (0.35 + 0.65 * wave) * 0.65
    y = hum + tex
    return (y / (np.abs(y).max() + 1e-9) * 0.75).astype(np.float32)


def _build_timeline_audio(spec):
    total_sec = float(spec["duration"] + spec["tail"])
    n_total = int(round(total_sec * SR))
    mix = np.zeros((n_total, 2), dtype=np.float32)

    amb = _ambient_bed()
    pre_end = int(min(n_total, round(spec["blast"] * SR)))
    idx = np.arange(pre_end)
    mix[:pre_end] += amb[idx % len(amb)] * 0.16

    if spec["wake_end"] > 0.0:
        _mix_at(mix, _sfx_wake_breath(spec["wake_end"]), 0.0, gain=0.82)

    if spec["roll"] is not None:
        r0, r1 = spec["roll"]
        _mix_at(mix, _sfx_roll_orbit(r1 - r0), r0, gain=0.72)

    if spec.get("glance") is not None:
        g0, g1 = spec["glance"]
        _mix_at(mix, _pan_mono_fast(_sfx_glitch_tick(), 0.78), g0 + 0.05, gain=0.55)
        _mix_at(mix, _pan_mono_fast(_sfx_glitch_tick(), -0.68), g0 + 0.50, gain=0.62)

    hb = _sfx_heart(0.85)
    t_hb = 0.10
    while t_hb < spec["pull"][0]:
        _mix_at(mix, _spatialize(hb, pan=0.0, elev=-0.5, peak=0.58), t_hb, gain=0.70)
        t_hb += 0.85

    if spec["name"] == "full":
        for gt in (1.25, 2.35, 3.85, 4.72, 5.55, 7.90, 9.25, 11.75):
            tick = _sfx_glitch_tick()
            pan_t = float(_sfx_rng.uniform(-0.8, 0.8))
            _mix_at(mix, _pan_mono_fast(tick, pan_t), gt, gain=0.38)

    antic_d = spec["antic_lead"]
    antic_clip = _sfx_antic_charge(antic_d) if antic_d > 0.0 else None
    push_st = _sfx_push_boom()
    for tp in spec["pushes"]:
        if antic_clip is not None:
            _mix_at(mix, antic_clip, tp - antic_d, gain=0.78)
        _mix_at(mix, push_st, tp, gain=0.95)

    # Low taut silence breath during standoff right before click
    if spec.get("standoff") is not None:
        s0_t, s1_t = spec["standoff"]
        _mix_at(mix, _sfx_antic_charge(s1_t - s0_t), s0_t, gain=0.34)

    _mix_at(mix, _sfx_click_snap(), spec["click"], gain=0.82)

    p0, _ = spec["pull"]
    _mix_at(mix, _sfx_pull_vortex(max(0.25, spec["micro_silence"][0] - p0)), p0, gain=0.90)

    if spec["micro_silence"][0] > spec["mash"]:
        for dt_m in np.linspace(0.0, spec["micro_silence"][0] - spec["mash"] - 0.02, 5):
            pan_m = float(_sfx_rng.uniform(-0.6, 0.6))
            _mix_at(mix, _pan_mono_fast(_sfx_glitch_tick(), pan_m), spec["mash"] + float(dt_m), gain=0.70)

    _mix_at(mix, _sfx_blast_shockwave(), spec["blast"], gain=1.0)
    debris_dur = max(0.35, spec["twist"] - spec["blast"] + 0.15)
    _mix_at(mix, _sfx_debris_rain(debris_dur), spec["blast"] + 0.12, gain=0.68)

    dt_up = _t(0.30)
    up_ping = _sweep(dt_up, 620.0, 1520.0) * np.exp(-dt_up / 0.12)
    _mix_at(mix, _spatialize(up_ping, pan=0.0, elev=0.9, peak=0.38), spec["twist"], gain=0.78)

    sphere_dur = max(0.35, spec["fall"] - spec["twist"] + 0.05)
    _mix_at(mix, _sfx_twist_form_sphere(sphere_dur), spec["twist"], gain=0.88)

    fall_dur = max(0.25, spec["crash"] - spec["fall"])
    crash_tail = max(0.15, spec["silence"][0] - spec["crash"] + 0.04)
    _mix_at(mix, _sfx_fall_and_crash(fall_dur, crash_tail), spec["fall"], gain=1.0)

    s0 = max(0, min(n_total, int(round(spec["silence"][0] * SR))))
    s1 = max(0, min(n_total, int(round(spec["silence"][1] * SR))))
    if s1 > s0:
        mix[s0:s1] *= 0.032
        ts = np.arange(s1 - s0, dtype=np.float64) / SR
        air_t = (0.014 * np.sin(2.0 * np.pi * 4120.0 * ts)).astype(np.float32)
        mix[s0:s1, 0] += air_t
        mix[s0:s1, 1] += air_t

    shriek_dur = max(0.25, spec["shut"] - spec["final"])
    shut_tail = max(0.4, total_sec - spec["shut"])
    _mix_at(mix, _sfx_final_eye_and_shut(shriek_dur, shut_tail), spec["final"], gain=1.0)

    mix = np.tanh(mix * 1.08) * 0.96
    return mix.astype(np.float32)


def _build_double_blast_audio():
    n_total = int(round(DOUBLE_BLAST_DUR * SR))
    mix = np.zeros((n_total, 2), dtype=np.float32)
    _mix_at(mix, _sfx_pull_vortex(DOUBLE_BLAST_MS_START), 0.0, gain=0.88)
    _mix_at(mix, _sfx_blast_shockwave(), DOUBLE_BLAST_AT, gain=0.96)
    _mix_at(mix, _sfx_debris_rain(1.65), DOUBLE_BLAST_AT + 0.14, gain=0.58)
    _mix_at(mix, _sfx_twist_form_sphere(1.15), DOUBLE_BLAST_REFORM, gain=0.45)
    fade = int(SR * 0.35)
    mix[-fade:] *= np.linspace(1.0, 0.0, fade)[:, None]
    return (np.tanh(mix * 1.05) * 0.94).astype(np.float32)


def _crossed(t0, t1, period, offset):
    return (t1 - offset) // period > (t0 - offset) // period


class EyeSound:
    AMBIENT_VOL = 0.16
    MOVE_VOL = 0.26
    MASTER_VOL = 0.86

    def __init__(self, build_async=True):
        self.ok, self.muted = False, False
        self.voices, self.lock = [], threading.Lock()
        self.pos = 0
        self.pan, self.pan_now = 0.0, 0.0
        self.elev, self.elev_now = 0.0, 0.0
        self.move_now, self.move_target = 0.0, 0.0
        self.itd_l = np.zeros(MAX_ITD, dtype=np.float32)
        self.itd_r = np.zeros(MAX_ITD, dtype=np.float32)
        self.prev = None
        self.last_swipe = -1.0
        self.last_tick = -1.0
        self.live_duck = 1.0

        self.seq_track = None
        self.seq_pos = 0
        self.seq_wall_t0 = None
        self.tracks = {}
        self.tracks_ready = threading.Event()

        if build_async:
            self._builder = threading.Thread(target=self._prebuild_tracks, daemon=True)
            self._builder.start()
        else:
            self._prebuild_tracks()

        if sd is None:
            print("Sound off. Install sounddevice with: python -m pip install sounddevice")
            return

        self.fx = dict(
            heart=_sfx_heart(1.0),
            blink=_sfx_blink_pulse(),
            click=_sfx_click_snap(),
            push=_sfx_push_boom(),
            antic=_sfx_antic_charge(0.28),
            roll=_sfx_roll_orbit(1.50),
            tick=_sfx_glitch_tick(),
        )
        self.amb = _ambient_bed()
        self.move_loop = _motion_ripple_loop()
        try:
            self.stream = sd.OutputStream(
                samplerate=SR, channels=2, blocksize=1024, latency=0.08, callback=self._callback
            )
            self.stream.start()
            self.ok = True
        except Exception as err:
            print("Sound off, no audio device:", err)

    def _prebuild_tracks(self):
        self.tracks["full"] = _build_timeline_audio(FULL_SEQ)
        self.tracks["finale"] = _build_timeline_audio(FINALE_SEQ)
        self.tracks["double_blast"] = _build_double_blast_audio()
        self.tracks_ready.set()

    def ensure_ready(self):
        if not self.tracks_ready.is_set():
            self.tracks_ready.wait()

    def start_track(self, name):
        self.ensure_ready()
        track = self.tracks[name]
        with self.lock:
            self.voices.clear()
            self.seq_track = track
            self.seq_pos = 0
            self.seq_wall_t0 = time.perf_counter()
            self.live_duck = 0.0

    def stop_track(self):
        with self.lock:
            self.seq_track = None
            self.seq_pos = 0
            self.seq_wall_t0 = None
            self.live_duck = 1.0

    def seq_elapsed(self):
        with self.lock:
            if self.ok and self.seq_track is not None:
                return self.seq_pos / float(SR)
            if self.seq_wall_t0 is not None:
                return time.perf_counter() - self.seq_wall_t0
        return 0.0

    def _callback(self, out, frames, time_info, status):
        n = np.arange(self.pos, self.pos + frames)
        self.pos += frames

        self.pan_now += (self.pan - self.pan_now) * 0.35
        self.elev_now += (self.elev - self.elev_now) * 0.30
        pan = self.pan_now

        left = np.zeros(frames, dtype=np.float32)
        right = np.zeros(frames, dtype=np.float32)

        with self.lock:
            seq_tr = self.seq_track
            if seq_tr is not None:
                p0 = self.seq_pos
                chunk = seq_tr[p0 : p0 + frames]
                k = len(chunk)
                if k > 0:
                    left[:k] += chunk[:, 0]
                    right[:k] += chunk[:, 1]
                self.seq_pos += frames
            duck = self.live_duck

        if duck > 0.01:
            amb = self.amb[n % len(self.amb)] * (self.AMBIENT_VOL * duck)
            left += amb[:, 0] * (1.0 - 0.32 * max(pan, 0.0))
            right += amb[:, 1] * (1.0 + 0.32 * min(pan, 0.0))

            mv_raw = self.move_loop[n % len(self.move_loop)]
            ramp = np.linspace(self.move_now, self.move_target, frames, dtype=np.float32)
            self.move_now = self.move_target
            mv = mv_raw * ramp * (self.MOVE_VOL * duck)

            d_l = int(max(pan, 0.0) * (MAX_ITD - 1))
            d_r = int(max(-pan, 0.0) * (MAX_ITD - 1))
            buf_l = np.concatenate((self.itd_l, mv))
            buf_r = np.concatenate((self.itd_r, mv))
            self.itd_l = buf_l[-MAX_ITD:]
            self.itd_r = buf_r[-MAX_ITD:]
            left += buf_l[MAX_ITD - d_l : MAX_ITD - d_l + frames] * (1.0 - 0.85 * max(pan, 0.0))
            right += buf_r[MAX_ITD - d_r : MAX_ITD - d_r + frames] * (1.0 + 0.85 * min(pan, 0.0))

        with self.lock:
            for v in self.voices:
                stereo, p, vvol = v
                chunk = stereo[p : p + frames]
                k = len(chunk)
                left[:k] += chunk[:, 0] * vvol
                right[:k] += chunk[:, 1] * vvol
                v[1] += frames
            self.voices = [v for v in self.voices if v[1] < len(v[0])]

        vol = 0.0 if self.muted else self.MASTER_VOL
        out[:, 0] = np.tanh(left) * vol
        out[:, 1] = np.tanh(right) * vol

    def play(self, name, vol=1.0, pan=None, elev=None):
        if not self.ok:
            return
        data = self.tracks[name] if name in self.tracks else self.fx[name]
        if data.ndim == 2:
            stereo = data
        else:
            p = self.pan if pan is None else pan
            el = self.elev if elev is None else elev
            src_peak = float(np.abs(data).max()) + 1e-9
            stereo = _spatialize(data, pan=p, elev=el, peak=src_peak) if abs(el) >= 0.15 else _pan_mono_fast(data, p)
        with self.lock:
            self.voices.append([stereo, 0, float(vol)])
            del self.voices[:-12]

    def update(self, t, gx, gy, mx, my, cx, cy, er):
        if self.prev is None:
            self.prev = (t, gx, gy, mx, my)
        t0, gx0, gy0, mx0, my0 = self.prev
        self.prev = (t, gx, gy, mx, my)
        dt = max(t - t0, 1e-3)

        nx = float(np.clip((gx - cx) / max(cx, 1.0), -1.0, 1.0))
        ny = float(np.clip((gy - cy) / max(cy, 1.0), -1.0, 1.0))
        self.pan = float(np.clip(-nx * 1.15, -1.0, 1.0))
        self.elev = float(np.clip(-ny * 1.2, -1.0, 1.0))
        self.move_target = float(np.clip(np.hypot(gx - gx0, gy - gy0) / dt / 520.0, 0.0, 1.0))

        dist = np.hypot(mx - cx, my - cy) / max(er, 1.0)
        if _crossed(t0, t, 0.85, 0.10):
            self.play("heart", 0.38 + 0.56 * float(np.clip(1.25 - dist, 0.0, 1.0)), pan=0.0, elev=-0.55)
        if _crossed(t0, t, 4.30, 4.00):
            self.play("blink", 0.65)

        if np.hypot(mx - mx0, my - my0) / dt > 1250.0 and t - self.last_swipe > 0.38:
            self.last_swipe = t
            self.play("tick", 0.52, pan=self.pan, elev=self.elev)
        elif t - self.last_tick > 3.2 and _sfx_rng.random() < 0.03:
            self.last_tick = t
            self.play("tick", 0.30, pan=float(_sfx_rng.uniform(-0.8, 0.8)), elev=0.0)

    def toggle_mute(self):
        self.muted = not self.muted

    def close(self):
        if self.ok:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass


def _export_wav(path, spec=FULL_SEQ):
    audio = _build_timeline_audio(spec)
    pcm = np.clip(audio * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"Saved synchronized stereo audio ({len(audio) / SR:.2f}s) -> {path}")


def _eval_timeline_fx(t_seq, spec):
    """~30s story beat controller with breathing wake, 360 roll, double-glance, bends, standoff, sphere, close-up."""
    cx, cy, show_cur = _cursor_path(t_seq, spec)
    beat_phase = t_seq % 0.85
    pulse = float(np.exp(-((beat_phase - 0.10) / 0.06) ** 2))
    cam_dx = pulse * 2.2 * np.sin(t_seq * 41.0)
    cam_dy = pulse * 2.2 * np.cos(t_seq * 37.0)

    eye_tilt = 0.0
    eye_bend = 0.0
    antic_s = 0.0
    standoff_s = 0.0
    override_op = None
    gaze_target = None

    # 1) Two-phase wake-up slit (drowsy twitch -> wide open)
    if spec["wake_end"] > 0.0 and t_seq < spec["wake_end"]:
        wu = t_seq / spec["wake_end"]
        if wu < 0.45:
            sub = wu / 0.45
            override_op = 0.08 + 0.28 * float(np.sin(np.pi * sub))
        else:
            sub = (wu - 0.45) / 0.55
            override_op = 0.14 + 0.86 * float(sm(sub))
        gaze_target = (EX + 55.0 * (1.0 - wu), EY + 75.0 * (1.0 - wu))

    # 2) Wide 360 suspicious eye-roll
    if spec["roll"] is not None:
        r0, r1 = spec["roll"]
        if r0 <= t_seq < r1:
            ru = (t_seq - r0) / max(r1 - r0, 1e-3)
            gx_r, gy_r, tilt_r, bend_r = _eye_roll_offset(ru)
            gaze_target = (gx_r, gy_r)
            eye_tilt += tilt_r
            eye_bend += bend_r

    # 3) Sharp double-glance: flick far left, then lock straight onto approaching cursor
    if spec.get("glance") is not None:
        g0, g1 = spec["glance"]
        if g0 <= t_seq < g1:
            gu = (t_seq - g0) / max(g1 - g0, 1e-3)
            if gu < 0.42:
                gaze_target = (EX - 215.0, EY - 18.0)
                eye_tilt -= 0.09
                eye_bend -= 0.35
            else:
                gaze_target = (cx, cy)
                eye_tilt += 0.08
                eye_bend += 0.38
                override_op = 0.84

    if spec["name"] == "full" and t_seq < spec["click"]:
        nx_c = float(np.clip((cx - EX) / ER, -1.0, 1.0))
        eye_tilt += nx_c * 0.065

    # 4) Longer anticipation tilt/bend warning before Push 1 & Push 2
    antic_d = spec["antic_lead"]
    for i, tp in enumerate(spec["pushes"]):
        if antic_d > 0.0 and tp - antic_d <= t_seq < tp:
            au = (t_seq - (tp - antic_d)) / antic_d
            antic_s = max(antic_s, float(sm(au)))
            sign = -1.0 if i % 2 == 0 else 1.0
            eye_tilt += sign * 0.175 * antic_s
            eye_bend += -sign * 0.95 * antic_s
            override_op = 1.0 - 0.36 * antic_s
            cam_dx += 2.8 * antic_s * np.sin(t_seq * 85.0)
            cam_dy += 2.8 * antic_s * np.cos(t_seq * 79.0)

    pushes = [(tp, EX, EY) for tp in spec["pushes"] if t_seq >= tp]
    for tp in spec["pushes"]:
        age_p = t_seq - tp
        if 0.0 <= age_p < 0.38:
            amp = 9.5 * float(np.exp(-age_p / 0.13))
            cam_dx += amp * np.sin(t_seq * 93.0)
            cam_dy += amp * np.cos(t_seq * 79.0)

    # 5) Standoff right before Click: pupil pinpoints & eye trembles taut
    if spec.get("standoff") is not None:
        st0, st1 = spec["standoff"]
        if st0 <= t_seq < st1:
            standoff_s = float(sm((t_seq - st0) / max(st1 - st0, 1e-3)))
            cam_dx += 1.6 * standoff_s * np.sin(t_seq * 53.0)
            cam_dy += 1.6 * standoff_s * np.cos(t_seq * 47.0)

    # 6) Extended Pull Vortex (4.25s) with twisting/bending eye socket
    pull0, pull1 = spec["pull"]
    pull_s = 0.0
    if pull0 <= t_seq < pull1:
        pull_s = float(sm((t_seq - pull0) / max(pull1 - pull0, 1e-3)))
        eye_tilt += 0.15 * pull_s * np.sin(t_seq * 3.4)
        eye_bend += 1.0 * pull_s * np.cos(t_seq * 2.6)
        cam_dx += 4.8 * pull_s * np.sin(t_seq * 65.0)
        cam_dy += 4.8 * pull_s * np.cos(t_seq * 59.0)
    elif pull1 <= t_seq < spec["micro_silence"][0]:
        pull_s = 1.0
        eye_tilt += 0.18 * np.sin(t_seq * 24.0)
        eye_bend += 1.08 * np.cos(t_seq * 21.0)
        cam_dx += 10.0 * np.sin(t_seq * 110.0)
        cam_dy += 10.0 * np.cos(t_seq * 103.0)

    silence = (spec["micro_silence"][0] <= t_seq < spec["micro_silence"][1]) or (
        spec["silence"][0] <= t_seq < spec["silence"][1]
    )

    blast_age = None
    field_vis = 1.0
    drip_amt = 0.0
    if t_seq >= spec["blast"]:
        blast_age = t_seq - spec["blast"]
        drip_amt = float(sm(blast_age / 0.55))
        if blast_age < 0.36:
            amp = 23.0 * float(np.exp(-blast_age / 0.12))
            cam_dx += amp * np.sin(t_seq * 105.0)
            cam_dy += amp * np.cos(t_seq * 89.0)
        if blast_age > 0.30:
            field_vis = 0.0

    # 7) Sphere Twist / Form / 1.1s Tense Hover / Heavy Fall / Crash
    twist_u = 0.0
    fall_u = 0.0
    crash_age = None
    eye_y_off = 0.0
    if t_seq >= spec["twist"]:
        twist_u = float(np.clip((t_seq - spec["twist"]) / max(spec["form"] - spec["twist"], 1e-3), 0.0, 1.0))
        eye_y_off = 82.0 * float(sm(twist_u * 1.25))
        gaze_target = (EX, 185.0)
        eye_tilt += 0.065 * float(np.sin(t_seq * 2.0)) * twist_u
        eye_bend += 0.42 * twist_u
    if t_seq >= spec["fall"]:
        fall_u = float(np.clip((t_seq - spec["fall"]) / max(spec["crash"] - spec["fall"], 1e-3), 0.0, 1.0))
        sph_y_now = 185.0 * (1.0 - fall_u ** 2.3) + (EY + eye_y_off) * (fall_u ** 2.3)
        gaze_target = (EX, sph_y_now)
        eye_bend += 0.55 * fall_u
    if t_seq >= spec["crash"]:
        crash_age = t_seq - spec["crash"]
        drip_amt *= float(np.exp(-crash_age * 4.5))
        if crash_age < 0.32:
            amp = 28.0 * float(np.exp(-crash_age / 0.10))
            cam_dx += amp * np.sin(t_seq * 127.0)
            cam_dy += amp * np.cos(t_seq * 113.0)

    # 8) Extended Final Close-up (1.52s) -> Slam Shut -> 6 Outward Looping Rings
    eye_er = ER
    lock_stare = False
    shut = 0.0
    after_age = None
    if t_seq >= spec["final"]:
        eye_y_off = 0.0
        eye_er = 760.0
        field_vis = 0.36
        drip_amt = 0.0
        lock_stare = True
        show_cur = False
        gaze_target = (EX, EY)
        eye_tilt = 0.06 * float(np.sin(t_seq * 9.0))
        eye_bend = 0.40 * float(np.cos(t_seq * 6.5))
        override_op = 0.08 + 0.92 * float(sm((t_seq - spec["final"]) / 0.18))
        cam_dx += 3.8 * np.sin(t_seq * 87.0)
        cam_dy += 3.8 * np.cos(t_seq * 73.0)
        blast_age = None
        crash_age = None
    if t_seq >= spec["shut"]:
        shut = float(np.clip((t_seq - spec["shut"]) / 0.30, 0.0, 1.0))
    if t_seq >= spec["after_start"]:
        after_age = t_seq - spec["after_start"]

    extra_glitch = 0.0
    if spec["mash"] <= t_seq < spec["blast"]:
        extra_glitch = 1.0
    elif spec["final"] <= t_seq < spec["final"] + 0.25:
        extra_glitch = 0.72 * float(np.exp(-(t_seq - spec["final"]) / 0.12))

    clicks = [spec["click"]] if t_seq >= spec["click"] else []
    fx = dict(
        cam_dx=cam_dx,
        cam_dy=cam_dy,
        eye_y_off=eye_y_off,
        eye_er=eye_er,
        eye_tilt=eye_tilt,
        eye_bend=eye_bend,
        field_vis=field_vis,
        pull_s=pull_s,
        antic_s=antic_s,
        standoff_s=standoff_s,
        blast_age=blast_age,
        crash_age=crash_age,
        drip_amt=drip_amt,
        pushes=pushes,
        silence=silence,
        after_age=after_age,
        show_cursor=show_cur,
        cur_x=cx,
        cur_y=cy,
        cur_alert=pull_s > 0.25 or antic_s > 0.3 or any(0.0 <= t_seq - tp < 0.25 for tp in spec["pushes"]),
        override_op=override_op,
        gaze_target=gaze_target,
        lock_stare=lock_stare,
        twist_u=twist_u,
        fall_u=fall_u,
        sph_cx=EX,
        sph_cy=185.0,
        sph_rad=112.0,
        glitch=extra_glitch,
    )
    return cx, cy, clicks, shut, fx


def main():
    parser = argparse.ArgumentParser(description="Crimson Ripple Eye — ~30s Extended Story Edition")
    parser.add_argument("--demo", action="store_true", help="Auto-start the ~30s story sequence on launch")
    parser.add_argument("--wav", type=str, default=None, help="Export the synchronized ~30.85s stereo WAV track and exit")
    args = parser.parse_args()

    if args.wav:
        _export_wav(args.wav, FULL_SEQ)
        return

    import tkinter as tk
    from PIL import ImageTk

    s = setup()
    sound = EyeSound(build_async=True)
    root = tk.Tk()
    root.title("Crimson Ripple Eye (~30s Story) — Space = Play | T = Roll & Bend | P = Push | M = Mute | R = Reset")
    root.configure(bg="black")

    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    SCALE = min(1.15, (sw - 40) / W, (sh - 90) / H)
    win_w, win_h = int(W * SCALE), int(H * SCALE)
    root.geometry(f"+{max((sw - win_w) // 2, 0)}+{max((sh - win_h - 60) // 2, 0)}")

    lbl = tk.Label(root, bg="black", cursor="none")
    lbl.pack()

    state = {
        "mx": EX + 170.0,
        "my": EY + 140.0,
        "prev_mx": EX + 170.0,
        "prev_my": EY + 140.0,
        "prev_t": time.perf_counter(),
        "last_move_t": 0.0,
        "speed": 0.0,
        "has_moved": False,
        "clicks": [],
        "pushes": [],
        "taps": [],
        "last_push_t": -10.0,
        "antic_t0": None,
        "roll_t0": None,
        "last_idle_roll_t": -10.0,
        "cur_ox": 0.0,
        "cur_oy": 0.0,
        "cur_vx": 0.0,
        "cur_vy": 0.0,
        "double_blast_t0": None,
        "active_spec": None,
        "closing": False,
        "after_id": None,
    }

    t0 = time.perf_counter()

    def trigger_push(t_now, ox=EX, oy=EY):
        state["last_push_t"] = t_now
        state["antic_t0"] = None
        state["pushes"] = [p for p in state["pushes"] if t_now - p[0] < 2.0] + [(t_now, ox, oy)]
        dx = state["mx"] - ox
        dy = state["my"] - oy
        d = max(float(np.hypot(dx, dy)), 1.0)
        state["cur_vx"] += (dx / d) * 1450.0
        state["cur_vy"] += (dy / d) * 1450.0
        sound.play("push", vol=0.95)

    def start_roll(t_now):
        state["roll_t0"] = t_now
        state["last_idle_roll_t"] = t_now
        sound.play("roll", vol=0.72)

    def start_sequence(spec):
        if state["closing"]:
            return
        state["active_spec"] = spec
        state["double_blast_t0"] = None
        state["antic_t0"] = None
        state["roll_t0"] = None
        state["clicks"].clear()
        state["pushes"].clear()
        state["cur_ox"] = state["cur_oy"] = state["cur_vx"] = state["cur_vy"] = 0.0
        sound.start_track(spec["name"])

    def reset_live():
        if state["closing"]:
            return
        state["active_spec"] = None
        state["double_blast_t0"] = None
        state["antic_t0"] = None
        state["roll_t0"] = None
        state["clicks"].clear()
        state["pushes"].clear()
        state["cur_ox"] = state["cur_oy"] = state["cur_vx"] = state["cur_vy"] = 0.0
        sound.stop_track()

    def on_close():
        if state["after_id"] is not None:
            try:
                root.after_cancel(state["after_id"])
            except Exception:
                pass
            state["after_id"] = None
        sound.close()
        root.destroy()

    def on_move(e):
        now = time.perf_counter()
        dt = max(now - state["prev_t"], 1e-3)
        x, y = e.x / SCALE, e.y / SCALE
        state["speed"] = float(np.hypot(x - state["prev_mx"], y - state["prev_my"]) / dt)
        state["mx"], state["my"] = x, y
        state["prev_mx"], state["prev_my"], state["prev_t"] = x, y, now
        state["last_move_t"] = now - t0
        state["has_moved"] = True

    def add_click(t_now):
        state["clicks"] = [c for c in state["clicks"] if t_now - c < 1.5] + [t_now]

    def register_tap(t_now):
        state["taps"] = [c for c in state["taps"] if t_now - c < 1.2] + [t_now]
        return len(state["taps"]) >= 3

    def trigger_close():
        if state["closing"]:
            return
        state["closing"] = True
        state["active_spec"] = FINALE_SEQ
        state["double_blast_t0"] = None
        state["antic_t0"] = None
        state["roll_t0"] = None
        sound.start_track("finale")

    def on_click(e):
        if state["closing"] or state["active_spec"] is not None:
            return
        t_now = time.perf_counter() - t0
        if register_tap(t_now):
            trigger_close()
            return
        add_click(t_now)
        state["pushes"] = [p for p in state["pushes"] if t_now - p[0] < 2.0] + [(t_now, state["mx"], state["my"])]
        sound.play("click", vol=0.88)

    def on_double(e):
        if state["closing"] or state["active_spec"] is not None:
            return
        t_now = time.perf_counter() - t0
        if register_tap(t_now):
            trigger_close()
            return
        add_click(t_now)
        state["double_blast_t0"] = t_now
        state["antic_t0"] = None
        state["roll_t0"] = None
        sound.ensure_ready()
        with sound.lock:
            sound.voices.clear()
        sound.play("double_blast", vol=0.95)

    def on_triple(e):
        trigger_close()

    def on_key(e):
        k = e.keysym.lower()
        t_now = time.perf_counter() - t0
        if k == "m":
            sound.toggle_mute()
        elif k in ("space", "s"):
            start_sequence(FULL_SEQ)
        elif k == "r":
            reset_live()
        elif k == "t" and state["active_spec"] is None and state["double_blast_t0"] is None:
            start_roll(t_now)
        elif k == "p" and state["active_spec"] is None:
            state["antic_t0"] = t_now
            sound.play("antic", vol=0.80)
        elif k == "escape":
            on_close()

    lbl.bind("<Motion>", on_move)
    lbl.bind("<Button-1>", on_click)
    lbl.bind("<Double-Button-1>", on_double)
    lbl.bind("<Triple-Button-1>", on_triple)
    root.bind("<Key>", on_key)
    root.protocol("WM_DELETE_WINDOW", on_close)

    if args.demo:
        root.after(80, lambda: start_sequence(FULL_SEQ))

    def tick():
        t_now = time.perf_counter() - t0
        state["speed"] *= 0.85

        spec = state["active_spec"]
        if spec is not None:
            t_seq = sound.seq_elapsed()
            if t_seq >= spec["after_end"]:
                if spec["close_on_end"]:
                    on_close()
                    return
                reset_live()
            else:
                cx, cy, seq_clicks, shut, fx = _eval_timeline_fx(t_seq, spec)
                frame = render_live(t_seq, cx, cy, 350.0, seq_clicks, s, shut=shut, fx=fx)
                img = Image.fromarray(frame).resize((win_w, win_h), RESAMPLE_BICUBIC)
                tk_img = ImageTk.PhotoImage(img)
                lbl.configure(image=tk_img)
                lbl.image = tk_img
                state["after_id"] = root.after(16, tick)
                return

        dt_f = 0.016
        state["cur_vx"] += (-state["cur_ox"] * 38.0 - state["cur_vx"] * 7.2) * dt_f
        state["cur_vy"] += (-state["cur_oy"] * 38.0 - state["cur_vy"] * 7.2) * dt_f
        state["cur_ox"] += state["cur_vx"] * dt_f
        state["cur_oy"] += state["cur_vy"] * dt_f
        cur_x = state["mx"] + state["cur_ox"]
        cur_y = state["my"] + state["cur_oy"]

        nx_m = float(np.clip((state["mx"] - EX) / ER, -1.0, 1.0))
        ny_m = float(np.clip((state["my"] - EY) / ER, -1.0, 1.0))
        eye_tilt = nx_m * 0.095
        eye_bend = ny_m * 0.32

        gaze_target = None
        antic_s = 0.0
        override_op = None
        db_t0 = state["double_blast_t0"]
        pull_s = 0.0
        blast_age = None
        reform_u = 0.0
        field_vis = 1.0
        drip_amt = 0.0
        silence = False
        cur_alert = False

        if (
            db_t0 is None
            and state["antic_t0"] is None
            and state["roll_t0"] is None
            and t_now > 3.5
            and t_now - state["last_move_t"] > 3.5
            and t_now - state["last_idle_roll_t"] > 6.5
        ):
            start_roll(t_now)

        if state["roll_t0"] is not None:
            ru = (t_now - state["roll_t0"]) / 1.50
            if ru >= 1.0:
                state["roll_t0"] = None
            else:
                gx_r, gy_r, tilt_r, bend_r = _eye_roll_offset(ru)
                gaze_target = (gx_r, gy_r)
                eye_tilt += tilt_r
                eye_bend += bend_r

        if db_t0 is not None:
            db_age = t_now - db_t0
            if db_age >= DOUBLE_BLAST_DUR:
                state["double_blast_t0"] = None
            elif db_age < DOUBLE_BLAST_PULL_END:
                pull_s = float(sm(db_age / DOUBLE_BLAST_PULL_END))
                eye_tilt += 0.14 * pull_s * np.sin(t_now * 16.0)
                eye_bend += 0.90 * pull_s
                cur_alert = True
            elif db_age < DOUBLE_BLAST_AT:
                silence = True
            elif db_age < DOUBLE_BLAST_REFORM:
                blast_age = db_age - DOUBLE_BLAST_AT
                drip_amt = float(sm(blast_age / 0.45))
                if blast_age > 0.28:
                    field_vis = 0.0
            else:
                blast_age = db_age - DOUBLE_BLAST_AT
                reform_u = float((db_age - DOUBLE_BLAST_REFORM) / (DOUBLE_BLAST_DUR - DOUBLE_BLAST_REFORM))
                field_vis = float(sm(reform_u))
                drip_amt = float(1.0 - sm(reform_u * 1.4))
        elif state["antic_t0"] is not None:
            au = (t_now - state["antic_t0"]) / 0.28
            if au >= 1.0:
                trigger_push(t_now, EX, EY)
                cur_alert = True
            else:
                antic_s = float(sm(au))
                eye_tilt += -0.15 * antic_s if nx_m >= 0 else 0.15 * antic_s
                eye_bend += 0.88 * antic_s if nx_m >= 0 else -0.88 * antic_s
                override_op = 1.0 - 0.34 * antic_s
                cur_alert = True
        elif (
            state["has_moved"]
            and t_now > 1.2
            and t_now - state["last_push_t"] > 2.2
            and np.hypot(state["mx"] - EX, state["my"] - EY) < ER * 0.27
        ):
            state["antic_t0"] = t_now
            sound.play("antic", vol=0.80)

        active_pushes = [p for p in state["pushes"] if t_now - p[0] < 2.0]
        state["pushes"] = active_pushes
        beat_phase = t_now % 0.85
        hb_p = float(np.exp(-((beat_phase - 0.10) / 0.06) ** 2))
        cam_dx = hb_p * 1.8 * np.sin(t_now * 37.0)
        cam_dy = hb_p * 1.8 * np.cos(t_now * 29.0)
        for tp, _, _ in active_pushes:
            age_p = t_now - tp
            if 0.0 <= age_p < 0.32:
                amp = 8.5 * float(np.exp(-age_p / 0.11))
                cam_dx += amp * np.sin(t_now * 91.0)
                cam_dy += amp * np.cos(t_now * 83.0)

        fx = dict(
            cam_dx=cam_dx,
            cam_dy=cam_dy,
            eye_tilt=eye_tilt,
            eye_bend=eye_bend,
            antic_s=antic_s,
            override_op=override_op,
            gaze_target=gaze_target,
            field_vis=field_vis,
            pull_s=pull_s,
            blast_age=blast_age,
            reform_u=reform_u,
            drip_amt=drip_amt,
            pushes=active_pushes,
            silence=silence,
            show_cursor=True,
            cur_x=cur_x,
            cur_y=cur_y,
            cur_alert=cur_alert or any(0.0 <= t_now - tp < 0.25 for tp, _, _ in active_pushes),
        )
        frame = render_live(t_now, state["mx"], state["my"], state["speed"], state["clicks"], s, shut=0.0, fx=fx)
        img = Image.fromarray(frame).resize((win_w, win_h), RESAMPLE_BICUBIC)
        tk_img = ImageTk.PhotoImage(img)
        lbl.configure(image=tk_img)
        lbl.image = tk_img
        if db_t0 is None:
            sound.update(t_now, s["gx"], s["gy"], state["mx"], state["my"], EX, EY, ER)
        state["after_id"] = root.after(16, tick)

    tick()
    root.mainloop()
    sound.close()


if __name__ == "__main__":
    main()
