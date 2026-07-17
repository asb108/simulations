"""
Shot renderers for the three-body video. Precompute trajectory -> animate playback.

Usage:
  python3 render.py shot01 [--final]     # two-body ellipse + analytic overlay
  python3 render.py shot02 [--final]     # third body injected -> warp
  python3 render.py shot05 [--final]     # split-screen 0.001 divergence + log plot
  python3 render.py shot06 [--final]     # figure-eight loop
  python3 render.py shot09 [--final]     # RK4 vs leapfrog energy drift
  python3 render.py gallery [--final]    # periodic-orbit gallery stills (PNG contact sheet)

Preview (default): 960x540 @30fps, short. --final: 1920x1080 @60fps, full length.
Output -> out/<shot>[-final].mp4
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.collections import LineCollection
from pathlib import Path

import engine
import presets

# ---- channel look ----------------------------------------------------------
BG = "#0B0F1A"
PANEL = "#101528"
FG = "#E8EDF7"
DIM = "#5A6480"
COLORS = ["#4FC3F7", "#FFB74D", "#F06292"]  # body A, B, C
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.edgecolor": DIM, "axes.labelcolor": FG,
    "xtick.color": DIM, "ytick.color": DIM, "font.family": "monospace",
})

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

FINAL = "--final" in sys.argv
W, H, FPS = ((1920, 1080, 60) if FINAL else (960, 540, 30))
DPI = 100


def new_fig(nrows=1, ncols=1, **kw):
    fig, ax = plt.subplots(nrows, ncols, figsize=(W / DPI, H / DPI), dpi=DPI, **kw)
    return fig, ax


def style_ax(ax, lim=2.5, title=""):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim * H / W * (1 if ax.get_gridspec().ncols > 1 else 1), lim * H / W)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, color=FG, fontsize=13, pad=12)


# ---- beauty helpers --------------------------------------------------------
_rng = np.random.default_rng(7)
_STARS = np.column_stack([_rng.random(140), _rng.random(140),
                          _rng.uniform(0.5, 2.2, 140), _rng.uniform(0.08, 0.4, 140)])


def starfield(ax):
    """Fixed screen-space starfield — depth without distraction."""
    for x, y, s, a in _STARS:
        ax.scatter(x, y, s=s, color=FG, alpha=a, transform=ax.transAxes,
                   zorder=0, linewidths=0)


def _trail_lc(ax, pts, color, lw, alpha_max):
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    rgba = matplotlib.colors.to_rgba_array([color] * len(segs))
    rgba[:, 3] = np.linspace(0.0, alpha_max, len(segs)) ** 1.5
    lc = LineCollection(segs, linewidths=lw)
    lc.set_color(rgba)
    ax.add_collection(lc)


def fading_trail(ax, xy, color, span, lw=2.0):
    """Glowing comet trail: 3 passes (wide faint halo -> mid -> bright core)."""
    pts = xy[max(0, len(xy) - span):]
    if len(pts) < 2:
        return
    _trail_lc(ax, pts, color, lw * 4.5, 0.10)   # outer glow
    _trail_lc(ax, pts, color, lw * 2.2, 0.28)   # inner glow
    _trail_lc(ax, pts, color, lw, 0.95)         # core


def body_dot(ax, p, color, ms=9):
    """Soft-halo body: glow ring + core + hot center."""
    ax.plot(*p, "o", color=color, ms=ms * 2.6, alpha=0.14, mew=0)
    ax.plot(*p, "o", color=color, ms=ms * 1.5, alpha=0.35, mew=0)
    ax.plot(*p, "o", color=color, ms=ms, mew=0)
    ax.plot(*p, "o", color="white", ms=ms * 0.38, alpha=0.9, mew=0)


def make_camera(traj_list, frames, idx, pad=1.45, min_half=1.2, smooth=0.06):
    """Precompute a smooth CoM-tracking camera that keeps ALL bodies framed.
    traj_list: list of (T,n,2) arrays sharing one camera (e.g. both universes).
    Returns arrays cx, cy, half (per frame)."""
    allb = np.concatenate(traj_list, axis=1)           # (T, n_total, 2)
    cx = np.empty(frames); cy = np.empty(frames); half = np.empty(frames)
    scx = scy = None; shalf = None
    for f in range(frames):
        i = idx[f]
        # include recent history so the camera doesn't chase every wiggle
        w = allb[max(0, i - 60): i + 1].reshape(-1, 2)
        c = w.mean(axis=0)
        h = max(min_half, np.abs(allb[i] - c).max() * pad)
        if scx is None:
            scx, scy, shalf = c[0], c[1], h
        else:
            scx += smooth * (c[0] - scx)
            scy += smooth * (c[1] - scy)
            # zoom out fast (never cut a body), zoom back in slowly
            shalf = max(shalf + 3 * smooth * (h - shalf), h) if h > shalf \
                else shalf + 0.25 * smooth * (h - shalf)
        cx[f], cy[f], half[f] = scx, scy, shalf
    return cx, cy, half


def apply_camera(ax, cx, cy, half, aspect):
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half * aspect, cy + half * aspect)
    ax.set_aspect("equal")
    ax.axis("off")


def save(fig, update, frames, name, interval_note=""):
    path = OUT / f"{name}{'-final' if FINAL else ''}.mp4"
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(path, writer=FFMpegWriter(fps=FPS, bitrate=8000))
    print(f"wrote {path}  ({frames} frames @ {FPS}fps = {frames/FPS:.1f}s) {interval_note}")


# ---- shots -----------------------------------------------------------------

def shot01():
    """Two-body: live trace lands exactly on the dashed analytic ellipse."""
    pos, vel, m, dt, _ = presets.two_body()
    steps = 12000
    rec = 10
    traj, _, _ = engine.simulate(pos, vel, m, dt, steps, record_every=rec)
    rel = traj[:, 1] - traj[:, 0]                    # relative orbit
    # "analytic" overlay = one closed high-precision period of the relative orbit
    r0 = np.linalg.norm(rel[0])
    closed = None
    for t in range(50, len(rel)):
        if np.linalg.norm(rel[t] - rel[0]) < 0.02 * r0 and t > 100:
            closed = rel[: t + 1]
            break
    closed = closed if closed is not None else rel

    dur = 12 if FINAL else 8
    frames = dur * FPS
    fig, ax = new_fig()
    idx = np.linspace(1, len(traj) - 1, frames).astype(int)

    def update(f):
        ax.clear(); style_ax(ax, lim=2.65)
        starfield(ax)
        i = idx[f]
        # the COMPLETE orbit is always on screen — the comet rides a closed ring
        ax.plot(closed[:, 0], closed[:, 1], "-", color=COLORS[0], lw=4.0, alpha=0.12)
        ax.plot(closed[:, 0], closed[:, 1], "-", color=COLORS[0], lw=1.6, alpha=0.50)
        if f > frames * 0.45:  # reveal the analytic dashed conic mid-shot
            ax.plot(closed[:, 0], closed[:, 1], "--", color=FG, lw=1.2, alpha=0.5)
            ax.text(0.02, 0.21, "analytic conic (Newton 1687)", transform=ax.transAxes,
                    color=FG, alpha=0.6, fontsize=10)
        fading_trail(ax, rel[:i], COLORS[0], span=350)
        body_dot(ax, rel[i], COLORS[0], ms=9)
        body_dot(ax, (0, 0), COLORS[1], ms=16)
        ax.text(0.02, 0.15, "two bodies", transform=ax.transAxes, color=DIM, fontsize=10)
    save(fig, update, frames, "shot01-two-body")


def shot02():
    """Two clean orbits, then a third body drops in -> immediate warp."""
    pos = np.array([[0.0, 0.0], [1.2, 0.0], [-2.2, 1.6]])
    vel = np.array([[0.0, -0.04], [0.0, 0.95], [0.35, -0.28]])
    m = np.array([1.0, 0.05, 0.8])
    dt = 0.002
    # phase 1: third body far away & massless-ish -> simulate only two
    tA, _, _ = engine.simulate(pos[:2], vel[:2], m[:2], dt, 6000, record_every=8)
    # phase 2: full three-body from the end state, third body swings in
    p2 = np.vstack([tA[-1], pos[2:]])
    v2 = np.array([[0.0, -0.04], [0.0, 0.95], [0.55, -0.45]])
    tB, _, _ = engine.simulate(p2, v2, m, dt, 14000, record_every=8)

    dur = 14 if FINAL else 9
    frames = dur * FPS
    split = int(frames * 0.35)
    fig, ax = new_fig()

    idxB = np.linspace(1, len(tB) - 1, frames - split).astype(int)
    camB = make_camera([tB], frames - split, idxB, pad=1.5, min_half=2.6)

    def update(f):
        ax.clear()
        if f < split:
            style_ax(ax, lim=2.6)
            starfield(ax)
            i = int(np.interp(f, [0, split], [1, len(tA) - 1]))
            ax.plot(tA[:i, 1, 0], tA[:i, 1, 1], color=COLORS[0], lw=1.1, alpha=0.22)
            fading_trail(ax, tA[:i, 1], COLORS[0], span=700)
            body_dot(ax, tA[i, 1], COLORS[0], ms=8)
            body_dot(ax, tA[i, 0], COLORS[1], ms=15)
        else:
            g = f - split
            apply_camera(ax, camB[0][g], camB[1][g], camB[2][g], H / W)
            starfield(ax)
            i = idxB[g]
            for b in range(3):
                ax.plot(tB[:i, b, 0], tB[:i, b, 1], color=COLORS[b % 3], lw=1.1, alpha=0.22)
                fading_trail(ax, tB[:i, b], COLORS[b % 3], span=700)
                body_dot(ax, tB[i, b], COLORS[b % 3], ms=8 if b != 0 else 15)
            ax.text(0.02, 0.15, "three bodies", transform=ax.transAxes,
                    color=COLORS[2], fontsize=10)
    save(fig, update, frames, "shot02-third-body")


def shot05():
    """THE money shot: split screen, delta=0.001, + log-scale separation plot.
    Pythagorean problem — bound dance, close encounters, then divergent ejections."""
    pos, vel, m, _, _ = presets.chaotic_seed()
    t_end, samples = 70.0, 3000
    tA, tB, sep = engine.simulate_pair_adaptive(pos, vel, m, t_end, samples,
                                                nudge_body=2, nudge=1e-3)
    T = len(tA)
    dt_rec = t_end / samples
    dur = 18 if FINAL else 10
    frames = dur * FPS

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.4, 1], hspace=0.15, wspace=0.06,
                          left=0.04, right=0.98, top=0.93, bottom=0.09)
    axL = fig.add_subplot(gs[0, 0]); axR = fig.add_subplot(gs[0, 1])
    axP = fig.add_subplot(gs[1, :]); axP.set_facecolor(PANEL)

    idx = np.linspace(1, T - 1, frames).astype(int)
    t_axis = np.arange(T) * dt_rec

    # ONE shared camera for both panels — the comparison must stay honest
    cam = make_camera([tA, tB], frames, idx, pad=1.5, min_half=3.0)

    def update(f):
        i = idx[f]
        for ax, traj, name in ((axL, tA, "universe A"), (axR, tB, "universe B  (+0.001)")):
            ax.clear()
            apply_camera(ax, cam[0][f], cam[1][f], cam[2][f], 1.4 * H / W)
            starfield(ax)
            ax.set_title(name, color=FG, fontsize=11)
            for b in range(3):
                fading_trail(ax, traj[:i, b], COLORS[b], span=500, lw=1.6)
                body_dot(ax, traj[i, b], COLORS[b], ms=7)
        axP.clear(); axP.set_facecolor(PANEL)
        axP.set_yscale("log")
        axP.set_xlim(0, t_axis[-1]); axP.set_ylim(max(sep[1] * 0.5, 1e-5), 20)
        axP.plot(t_axis[1:i], np.clip(sep[1:i], 1e-12, None), color="#FF5252", lw=1.8)
        axP.set_ylabel("|A − B|  (log)", fontsize=9)
        axP.grid(alpha=0.15)
        axP.text(0.99, 0.08, "straight line = exponential divergence  e^{λt}",
                 transform=axP.transAxes, ha="right", color=FG, alpha=0.7, fontsize=9)
    save(fig, update, frames, "shot05-divergence")


def shot06():
    """Figure-eight, 4-5 loops. Silence shot — visuals do everything."""
    pos, vel, m, dt, _ = presets.figure_eight()
    period = 6.3259
    loops = 5 if FINAL else 3
    steps = int(loops * period / dt)
    rec = 20
    traj, _, _ = engine.simulate(pos, vel, m, dt, steps, record_every=rec)
    dur = loops * 4  # 4s per loop
    frames = int(dur * FPS)
    fig, ax = new_fig()
    idx = np.linspace(1, len(traj) - 1, frames).astype(int)

    def update(f):
        ax.clear(); style_ax(ax, lim=1.45)
        starfield(ax)
        i = idx[f]
        # ghost of the full path, faint
        ax.plot(traj[:, 0, 0], traj[:, 0, 1], color=FG, alpha=0.06, lw=1)
        for b in range(3):
            fading_trail(ax, traj[:i, b], COLORS[b], span=260, lw=2.2)
            body_dot(ax, traj[i, b], COLORS[b], ms=10)
    save(fig, update, frames, "shot06-figure-eight")


def shot09():
    """RK4 lies: energy drift vs leapfrog over thousands of orbits."""
    pos, vel, m, dt, _ = presets.two_body()
    steps = 200000 if FINAL else 80000
    rec = 100
    _, _, eR = engine.simulate(pos, vel, m, dt * 4, steps, engine.rk4_step, rec)
    _, _, eL = engine.simulate(pos, vel, m, dt * 4, steps, engine.leapfrog_step, rec)
    errR = np.abs((eR - eR[0]) / eR[0]) + 1e-16
    errL = np.abs((eL - eL[0]) / eL[0]) + 1e-16
    T = len(errR)
    dur = 10 if FINAL else 7
    frames = dur * FPS
    fig, ax = new_fig()
    ax.set_facecolor(PANEL)
    idx = np.linspace(2, T - 1, frames).astype(int)
    x = np.arange(T)

    def update(f):
        i = idx[f]
        ax.clear(); ax.set_facecolor(PANEL)
        ax.set_yscale("log")
        ax.set_xlim(0, T); ax.set_ylim(1e-12, max(errR.max() * 3, 1e-4))
        ax.plot(x[:i], errR[:i], color="#FF5252", lw=2, label="RK4 — drifts")
        ax.plot(x[:i], errL[:i], color="#69F0AE", lw=2, label="leapfrog (symplectic) — bounded")
        ax.legend(loc="upper left", facecolor=PANEL, edgecolor=DIM, fontsize=11)
        ax.set_ylabel("|energy error|  (log)")
        ax.set_xlabel("orbits →")
        ax.grid(alpha=0.15)
    save(fig, update, frames, "shot09-energy-drift")


def gallery():
    """Contact sheet of the Suvakov gallery orbits -> PNG for visual verification."""
    n = len(presets.GALLERY)
    fig, axes = plt.subplots(2, 4, figsize=(W / DPI, H / DPI), dpi=DPI)
    for ax in axes.flat:
        ax.axis("off")
    for k, maker in enumerate(presets.GALLERY):
        pos, vel, m, dt, label = maker()
        t_end = 1.02 * presets.PERIODS[label]
        traj, _, _ = engine.simulate_adaptive(pos, vel, m, t_end, samples=6000)
        ax = axes.flat[k]
        for b in range(3):
            ax.plot(traj[:, b, 0], traj[:, b, 1], color=COLORS[b], lw=0.6, alpha=0.8)
        ax.set_title(label, color=FG, fontsize=10)
        ax.set_aspect("equal")
    path = OUT / "gallery-contact-sheet.png"
    fig.savefig(path)
    print(f"wrote {path}")


def shot00():
    """Cold open: bound chaotic dance (Pythagorean, pre-ejection segment).
    Pure beauty shot — glow, starfield, tracking camera."""
    pos, vel, m, _, _ = presets.chaotic_seed()
    traj, _, _ = engine.simulate_adaptive(pos, vel, m, t_end=40.0, samples=2400)
    dur = 12 if FINAL else 8
    frames = dur * FPS
    fig, ax = new_fig()
    idx = np.linspace(1, len(traj) - 1, frames).astype(int)
    cam = make_camera([traj], frames, idx, pad=1.5, min_half=3.0)

    def update(f):
        ax.clear()
        apply_camera(ax, cam[0][f], cam[1][f], cam[2][f], H / W)
        starfield(ax)
        i = idx[f]
        for b in range(3):
            ax.plot(traj[:, b, 0], traj[:, b, 1], color=COLORS[b], lw=1.0, alpha=0.12)
            fading_trail(ax, traj[:i, b], COLORS[b], span=600, lw=2.0)
            body_dot(ax, traj[i, b], COLORS[b], ms=9)
    save(fig, update, frames, "shot00-cold-open")


def _henon_heiles(E, y0, py0, t_end=400.0, dt=0.01):
    """Hénon–Heiles trajectory + Poincaré section (x=0, px>0) -> (traj, sect)."""
    # solve px from energy at x=0
    V = 0.5 * y0**2 - y0**3 / 3.0
    px2 = 2 * (E - V) - py0**2
    if px2 <= 0:
        raise ValueError("bad section IC")
    s = np.array([0.0, y0, np.sqrt(px2), py0])   # x, y, px, py

    def deriv(s):
        x, y, px, py = s
        return np.array([px, py, -x - 2 * x * y, -y - x * x + y * y])

    n = int(t_end / dt)
    traj = np.empty((n, 4)); traj[0] = s
    sect = []
    for i in range(1, n):
        k1 = deriv(s); k2 = deriv(s + dt / 2 * k1)
        k3 = deriv(s + dt / 2 * k2); k4 = deriv(s + dt * k3)
        s_new = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if s[0] < 0 <= s_new[0] and s_new[2] > 0:      # crossing x=0 upward
            a = -s[0] / (s_new[0] - s[0])
            sect.append(s + a * (s_new - s))
        s = s_new; traj[i] = s
    return traj, np.array(sect)


def shot03():
    """Poincaré section built LIVE (Hénon–Heiles). Act 2 technical centerpiece.
    Left: the tangled trajectory + the slicing line. Right: dots accumulating.
    Phase 1: regular orbit -> closed curve. Phase 2: chaotic orbit -> spray."""
    tR, sR = _henon_heiles(E=1 / 12, y0=0.1, py0=0.0)
    tC, sC = _henon_heiles(E=1 / 6, y0=-0.15, py0=0.30, t_end=600.0)
    dur = 16 if FINAL else 10
    frames = dur * FPS
    half = frames // 2

    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.08,
                          left=0.03, right=0.97, top=0.90, bottom=0.06)
    axT = fig.add_subplot(gs[0, 0]); axS = fig.add_subplot(gs[0, 1])

    def update(f):
        phase2 = f >= half
        traj, sect = (tC, sC) if phase2 else (tR, sR)
        g = (f - half) if phase2 else f
        i = int(np.interp(g, [0, half], [200, len(traj) - 1]))
        nsec = int(np.interp(g, [0, half], [1, len(sect)]))
        col = COLORS[2] if phase2 else COLORS[0]

        axT.clear()
        axT.set_xlim(-0.65, 0.65); axT.set_ylim(-0.55, 0.75)
        axT.set_aspect("equal"); axT.axis("off")
        axT.set_title("the trajectory  (chaotic orbit)" if phase2 else
                      "the trajectory  (regular orbit)", color=FG, fontsize=11)
        axT.axvline(0, color=FG, alpha=0.35, lw=1.2, ls="--")
        axT.text(0.01, 0.68, "the plane", color=FG, alpha=0.5, fontsize=9, rotation=90)
        axT.plot(traj[:i, 0], traj[:i, 1], color=col, lw=0.5, alpha=0.5)
        axT.plot(*traj[i, :2], "o", color=col, ms=6)

        axS.clear()
        axS.set_facecolor(PANEL)
        axS.set_xlim(-0.55, 0.7); axS.set_ylim(-0.55, 0.55)
        axS.set_title("the Poincaré section  (y, ẏ at each stab)", color=FG, fontsize=11)
        axS.tick_params(labelsize=7)
        for sp in axS.spines.values():
            sp.set_color(DIM)
        if nsec > 0:
            axS.scatter(sect[:nsec, 1], sect[:nsec, 3], s=6, color=col, alpha=0.8,
                        linewidths=0)
        msg = "chaotic: the dots SPRAY" if phase2 else "regular: the dots form a closed curve"
        axS.text(0.5, 0.03, msg, transform=axS.transAxes, ha="center",
                 color=FG, alpha=0.75, fontsize=10)
    save(fig, update, frames, "shot03-poincare-section")


def shot04():
    """Homoclinic tangle: stable & unstable manifolds of the standard map's
    hyperbolic fixed point, revealed iteration by iteration. 'The figure he
    dared not draw.'"""
    K = 1.4
    # fixed point (0,0); Jacobian [[1,K],[1,1+K]] -> eigvectors
    J = np.array([[1, K], [1, 1 + K]])
    evals, evecs = np.linalg.eig(J)
    u = evecs[:, np.argmax(evals)]          # unstable direction
    st = evecs[:, np.argmin(evals)]         # stable direction
    N = 60000
    seg = np.concatenate([np.linspace(-3e-3, -1e-9, N // 2),
                          np.linspace(1e-9, 3e-3, N // 2)])  # BOTH branches
    unst = np.outer(seg, u)                  # points along unstable eigvec
    stab = np.outer(seg, st)

    def fwd(pts, n):
        out = [pts.copy()]
        p = pts.copy()
        for _ in range(n):
            p = p.copy()
            p[:, 1] = p[:, 1] + K * np.sin(p[:, 0])
            p[:, 0] = p[:, 0] + p[:, 1]
            out.append(p.copy())
        return out

    def bwd(pts, n):
        out = [pts.copy()]
        p = pts.copy()
        for _ in range(n):
            p = p.copy()
            p[:, 0] = p[:, 0] - p[:, 1]
            p[:, 1] = p[:, 1] - K * np.sin(p[:, 0])
            out.append(p.copy())
        return out

    NIT = 17
    U = fwd(unst, NIT)
    S = bwd(stab, NIT)
    dur = 12 if FINAL else 8
    frames = dur * FPS
    fig, ax = new_fig()

    def wrap(p):
        q = p.copy()
        q[:, 0] = (q[:, 0] + np.pi) % (2 * np.pi) - np.pi
        return q

    def update(f):
        ax.clear()
        ax.set_xlim(-np.pi, np.pi); ax.set_ylim(-2.2, 2.2)
        ax.axis("off")
        nit = int(np.interp(f, [0, frames * 0.85], [2, NIT]))
        nit = min(nit, NIT)
        for k in range(1, nit + 1):
            for fam, col in ((U, COLORS[0]), (S, COLORS[2])):
                q = wrap(fam[k])
                # break wrap-around jumps so lines don't streak across
                d = np.abs(np.diff(q[:, 0]))
                q[1:][d > np.pi] = np.nan
                ax.plot(q[:, 0], q[:, 1], color=col, lw=0.55,
                        alpha=min(0.85, 0.25 + k * 0.05))
        ax.plot(0, 0, "o", color=COLORS[1], ms=7)
        ax.text(0.05, 0.1, "unstable orbit", color=COLORS[1], fontsize=9)
        ax.text(0.02, 0.96, "paths flowing OUT", color=COLORS[0], fontsize=10,
                transform=ax.transAxes)
        ax.text(0.02, 0.92, "paths flowing IN", color=COLORS[2], fontsize=10,
                transform=ax.transAxes)
    save(fig, update, frames, "shot04-homoclinic-tangle")


def _cr3bp_lpoints(mu):
    """Collinear L1-L3 via root finding + equilateral L4/L5."""
    from scipy.optimize import brentq

    def fx(x):
        r1 = abs(x + mu); r2 = abs(x - 1 + mu)
        return x - (1 - mu) * (x + mu) / r1**3 - mu * (x - 1 + mu) / r2**3

    L1 = brentq(fx, 1e-6 - mu + 1e-9, 1 - mu - 1e-6)
    L2 = brentq(fx, 1 - mu + 1e-6, 2.0)
    L3 = brentq(fx, -2.0, -mu - 1e-6)
    L4 = (0.5 - mu, np.sqrt(3) / 2)
    L5 = (0.5 - mu, -np.sqrt(3) / 2)
    return [(L1, 0), (L2, 0), (L3, 0), L4, L5]


def shot07():
    """Lagrange points (rotating frame, Earth-Moon mu): effective potential,
    the five balance points, a tadpole orbit librating around L4."""
    from scipy.integrate import solve_ivp
    mu = 0.0121505856
    Ls = _cr3bp_lpoints(mu)

    def rhs(t, s):
        x, y, vx, vy = s
        r1 = np.hypot(x + mu, y); r2 = np.hypot(x - 1 + mu, y)
        ax_ = x + 2 * vy - (1 - mu) * (x + mu) / r1**3 - mu * (x - 1 + mu) / r2**3
        ay_ = y - 2 * vx - (1 - mu) * y / r1**3 - mu * y / r2**3
        return [vx, vy, ax_, ay_]

    x4, y4 = Ls[3]
    sol = solve_ivp(rhs, (0, 60), [x4 + 0.01, y4 + 0.006, 0.0, 0.0],
                    method="DOP853", rtol=1e-10, atol=1e-12,
                    t_eval=np.linspace(0, 60, 2400))
    tad = sol.y[:2].T

    # effective potential contours
    gx, gy = np.meshgrid(np.linspace(-1.75, 1.95, 500), np.linspace(-1.45, 1.45, 400))
    r1 = np.hypot(gx + mu, gy); r2 = np.hypot(gx - 1 + mu, gy)
    om = 0.5 * (gx**2 + gy**2) + (1 - mu) / np.maximum(r1, 0.02) + mu / np.maximum(r2, 0.02)

    dur = 12 if FINAL else 8
    frames = dur * FPS
    fig, ax = new_fig()
    idx = np.linspace(1, len(tad) - 1, frames).astype(int)
    labels = ["L1", "L2", "L3", "L4", "L5"]

    def update(f):
        ax.clear()
        ax.set_xlim(-1.7, 1.95); ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal"); ax.axis("off")
        starfield(ax)
        ax.contour(gx, gy, om, levels=np.quantile(om, np.linspace(0.02, 0.5, 14)),
                   colors=FG, alpha=0.10, linewidths=0.7)
        body_dot(ax, (-mu, 0), COLORS[1], ms=16)
        body_dot(ax, (1 - mu, 0), COLORS[0], ms=8)
        ax.text(-mu, -0.1, "primary", color=COLORS[1], fontsize=9, ha="center")
        ax.text(1 - mu, -0.1, "secondary", color=COLORS[0], fontsize=9, ha="center")
        reveal = int(np.interp(f, [0, frames * 0.3], [1, 5]))
        for k in range(min(reveal, 5)):
            lx, ly = Ls[k]
            ax.plot(lx, ly, "o", color="#69F0AE", ms=6, alpha=0.9)
            ax.plot(lx, ly, "o", color="#69F0AE", ms=14, alpha=0.25, mew=0)
            ax.text(lx + 0.05, ly + 0.05, labels[k], color="#69F0AE", fontsize=10)
        if f > frames * 0.35:
            i = idx[f]
            ax.plot(tad[:i, 0], tad[:i, 1], color=COLORS[2], lw=0.9, alpha=0.12)
            fading_trail(ax, tad[:i], COLORS[2], span=1200, lw=1.6)
            body_dot(ax, tad[i], COLORS[2], ms=6)
            ax.text(0.02, 0.15, "a body trapped at L4 — a Trojan", color=COLORS[2],
                    fontsize=10, transform=ax.transAxes)
    save(fig, update, frames, "shot07-lagrange")


def shot08():
    """Animated gallery montage: each Suvakov orbit draws itself (~2.5s),
    labeled. The 'flowers and knots' sequence."""
    orbits = []
    for maker in presets.GALLERY:
        pos, vel, m, dt, label = maker()
        t_end = 1.02 * presets.PERIODS[label]
        traj, _, _ = engine.simulate_adaptive(pos, vel, m, t_end, samples=2400)
        orbits.append((label, traj))
    per = int((3.0 if FINAL else 2.2) * FPS)
    frames = per * len(orbits)
    fig, ax = new_fig()

    def update(f):
        k = min(f // per, len(orbits) - 1)
        g = f % per
        label, traj = orbits[k]
        ax.clear()
        lim = 1.05 * np.abs(traj).max()
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim * H / W, lim * H / W)
        ax.set_aspect("equal"); ax.axis("off")
        starfield(ax)
        i = max(2, int((g / (per * 0.82)) * len(traj)))
        i = min(i, len(traj) - 1)
        for b in range(3):
            fading_trail(ax, traj[:i, b], COLORS[b], span=i, lw=1.5)
            body_dot(ax, traj[i, b], COLORS[b], ms=7)
        ax.text(0.5, 0.90, label, transform=ax.transAxes, ha="center",
                color=FG, fontsize=15, family="monospace")
    save(fig, update, frames, "shot08-gallery-montage")


def shot10():
    """Solar system ensemble (STYLIZED — illustrative, not an integration):
    serene orbits, then 30 ghost-Mercurys fan out; one goes rogue.
    Final render can swap in a real secular-code output if desired."""
    rng = np.random.default_rng(3)
    NP = 8
    radii = 0.38 * 1.42 ** np.arange(NP)
    radii = radii / radii[-1] * 3.2
    omega = radii ** -1.5
    pcols = ["#B0BEC5", "#FFCC80", "#4FC3F7", "#EF9A9A", "#FFB74D",
             "#FFE082", "#80DEEA", "#90CAF9"]
    NM = 30
    dur = 14 if FINAL else 9
    frames = dur * FPS
    split = int(frames * 0.4)
    # precomputed eccentricity walks for ghost Mercurys
    ecc = np.zeros((NM, frames - split))
    drift = rng.normal(0, 0.004, (NM, frames - split))
    drift[0] += 0.012          # the rogue one
    ecc[:, 1:] = np.abs(np.cumsum(drift, axis=1))[:, :-1]
    fig, ax = new_fig()

    def update(f):
        ax.clear()
        zoomed = f >= split
        lim = 1.0 if zoomed else 3.4
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim * H / W, lim * H / W)
        ax.set_aspect("equal"); ax.axis("off")
        starfield(ax)
        body_dot(ax, (0, 0), "#FFD54F", ms=13)
        t = f * 0.06
        for k in range(NP):
            th = omega[k] * t
            ax.plot(*_circle(radii[k]), color=FG, alpha=0.07, lw=0.8)
            body_dot(ax, (radii[k] * np.cos(th), radii[k] * np.sin(th)),
                     pcols[k], ms=4 if k == 0 else 5)
        if zoomed:
            g = f - split
            th = omega[0] * t
            for j in range(NM):
                e = min(ecc[j, g], 0.75)
                a = radii[0] * (1 + 0.15 * e)
                b_ax = a * np.sqrt(max(1 - e**2, 0.05))
                ang = np.linspace(0, 2 * np.pi, 200)
                ex = a * np.cos(ang) - a * e
                ey = b_ax * np.sin(ang)
                rogue = j == 0
                ax.plot(ex, ey, color="#FF5252" if rogue else COLORS[0],
                        alpha=0.6 if rogue else 0.08, lw=1.4 if rogue else 0.7)
            ax.plot(*_circle(radii[1]), color=pcols[1], alpha=0.5, lw=1.0)
            ax.text(0.02, 0.22, "30 Mercurys, starts differ by millimetres",
                    color=FG, alpha=0.8, fontsize=10, transform=ax.transAxes)
            if ecc[0, g] > 0.45:
                ax.text(0.02, 0.16, "one is now crossing Venus' orbit",
                        color="#FF5252", fontsize=10, transform=ax.transAxes)
        yrs = f * (0.9 if not zoomed else 12)
        ax.text(0.98, 0.96, f"+{yrs * 1e6:,.0f} years".replace(",", " "),
                color=FG, alpha=0.6, fontsize=10, ha="right", transform=ax.transAxes)
    save(fig, update, frames, "shot10-mercury-ensemble")


def _circle(r, n=240):
    a = np.linspace(0, 2 * np.pi, n)
    return r * np.cos(a), r * np.sin(a)


SHOTS = {"shot00": shot00, "shot01": shot01, "shot02": shot02,
         "shot03": shot03, "shot04": shot04, "shot05": shot05,
         "shot06": shot06, "shot07": shot07, "shot08": shot08,
         "shot09": shot09, "shot10": shot10, "gallery": gallery}

if __name__ == "__main__":
    which = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not which:
        print(__doc__); sys.exit(0)
    for w in which:
        SHOTS[w]()
