"""YouTube thumbnail for the three-body video — sim-real, from shot05's data.

Concept (locked in script SEO notes): split screen, two near-identical starts
wildly diverged, text "SAME START. / 0.001 APART." Dark bg, blue-vs-red framing.

python3 thumbnail.py   -> out/thumb-v1.png (split A|B) + out/thumb-v2.png (overlay)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import engine, presets

W, H, DPI = 1280, 720, 100
BG = "#0B0E1A"
COLORS = ["#FFC94D", "#FF5D8F", "#4DC9FF"]      # per-body (matches renders)
A_TINT = ["#5DD6FF", "#8FB8FF", "#C4E6FF"]      # universe A = blue family
B_TINT = ["#FF6B5D", "#FF9E5D", "#FFD1C4"]      # universe B = red family
OUT = "out"

pos, vel, m, _, _ = presets.chaotic_seed()
tA, tB, sep = engine.simulate_pair_adaptive(pos, vel, m, 70.0, 3000,
                                            nudge_body=2, nudge=1e-3)
T = len(tA)


def glow_trail(ax, traj, color, lw=5.0, span=650):
    seg = traj[-span:] if len(traj) > span else traj
    n = len(seg)
    if n < 2:
        return
    fade = np.linspace(0.06, 1.0, n)
    for w, a in ((lw * 3.2, 0.10), (lw * 1.8, 0.22), (lw, 0.95)):
        for k in range(0, n - 8, 8):
            ax.plot(seg[k:k + 9, 0], seg[k:k + 9, 1], color=color,
                    lw=w, alpha=a * fade[k], solid_capstyle="round", zorder=3)


def body(ax, p, color, ms=26):
    ax.plot(*p, "o", ms=ms * 2.2, color=color, alpha=0.18, zorder=4)
    ax.plot(*p, "o", ms=ms * 1.4, color=color, alpha=0.35, zorder=4)
    ax.plot(*p, "o", ms=ms, color="white", mec=color, mew=3.5, zorder=5)


def frame_axes(ax, trajs, i, pad=1.35):
    pts = np.concatenate([t[max(0, i - 650):i + 1].reshape(-1, 2) for t in trajs])
    cx, cy = pts.mean(0)
    half = max(np.abs(pts - [cx, cy]).max() * pad, 2.5)
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half * H / W / 2 * 2, cy + half * H / W)
    ax.set_ylim(cy - half * 0.62, cy + half * 0.62)
    ax.set_facecolor(BG)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    rng = np.random.default_rng(7)
    xs = rng.uniform(*ax.get_xlim(), 90); ys = rng.uniform(*ax.get_ylim(), 90)
    ax.scatter(xs, ys, s=rng.uniform(1, 6, 90), c="white",
               alpha=rng.uniform(0.08, 0.4, 90), zorder=1)


def pick_moment():
    """Latest moment where BOTH universes still fit a tight frame but differ hugely."""
    for i in range(T - 1, T // 2, -20):
        spreadA = np.abs(tA[i] - tA[i].mean(0)).max()
        spreadB = np.abs(tB[i] - tB[i].mean(0)).max()
        if spreadA < 6 and spreadB < 6 and sep[i] > 3:
            return i
    return int(T * 0.82)


def render_panel(traj, i, tint, fname):
    fig = plt.figure(figsize=(W / 2 / DPI, H / DPI), dpi=DPI)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    frame_axes(ax, [traj], i)
    for b in range(3):
        glow_trail(ax, traj[:i, b], tint[b])
        body(ax, traj[i, b], tint[b])
    fig.savefig(fname, dpi=DPI, facecolor=BG)
    plt.close(fig)


def render_overlay(i, fname):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    frame_axes(ax, [tA, tB], i)
    for b in range(3):
        glow_trail(ax, tA[:i, b], A_TINT[0], lw=4.5)
        glow_trail(ax, tB[:i, b], B_TINT[0], lw=4.5)
    for b in range(3):
        body(ax, tA[i, b], A_TINT[0], ms=20)
        body(ax, tB[i, b], B_TINT[0], ms=20)
    fig.savefig(fname, dpi=DPI, facecolor=BG)
    plt.close(fig)


def text(draw, xy, s, size, fill, anchor="la", stroke=8):
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Black.ttf", size)
    draw.text(xy, s, font=font, fill=fill, anchor=anchor,
              stroke_width=stroke, stroke_fill="#000000")


def compose_v1(i):
    left = Image.open(f"{OUT}/_thumbL.png").resize((W // 2, H))
    right = Image.open(f"{OUT}/_thumbR.png").resize((W // 2, H))
    img = Image.new("RGB", (W, H), BG)
    img.paste(left, (0, 0)); img.paste(right, (W // 2, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([W // 2 - 3, 0, W // 2 + 3, H], fill="#FFFFFF")
    text(d, (W // 4, 40), "SAME START", 64, "#5DD6FF", anchor="ma")
    text(d, (3 * W // 4, 40), "0.001 APART", 64, "#FF6B5D", anchor="ma")
    text(d, (W // 2, H - 60), "NO FORMULA CAN PREDICT THIS", 52, "#FFE14D", anchor="mm")
    img.save(f"{OUT}/thumb-v1.png")


def compose_v2(i):
    img = Image.open(f"{OUT}/_thumbO.png").convert("RGB")
    d = ImageDraw.Draw(img)
    text(d, (40, 30), "SAME START.", 88, "#FFFFFF")
    text(d, (40, 140), "0.001 APART.", 88, "#FFE14D")
    text(d, (W - 40, H - 96), "UNSOLVABLE", 72, "#FF6B5D", anchor="ra")
    img.save(f"{OUT}/thumb-v2.png")


i = pick_moment()
print("moment index", i, "of", T, " sep =", round(float(sep[i]), 2))
render_panel(tA, i, A_TINT, f"{OUT}/_thumbL.png")
render_panel(tB, i, B_TINT, f"{OUT}/_thumbR.png")
render_overlay(i, f"{OUT}/_thumbO.png")
compose_v1(i)
compose_v2(i)
print("wrote out/thumb-v1.png + out/thumb-v2.png")
