"""V3 cold-open variant: shot05 divergence at TRUE speed over the whole hook.

The V3 cold open (o01+o02) holds one visual for ~47.6s; the stock 10s clip was
being stretched to 0.21x by fitClip and read as slow motion. This renders the
SAME simulation with the same look, but mapped over 48s so it plays at 1x.
Output: out/shot05-divergence-long.mp4 (960x540@30, matches shipped sim tier).
V1's shot05-divergence.mp4 is untouched.
"""
import numpy as np
import matplotlib.pyplot as plt
import render as R
import engine, presets

def shot05_long():
    pos, vel, m, _, _ = presets.chaotic_seed()
    t_end, samples = 70.0, 3000
    tA, tB, sep = engine.simulate_pair_adaptive(pos, vel, m, t_end, samples, nudge_body=2, nudge=1e-3)
    T = len(tA)
    dt_rec = t_end / samples
    dur = 48
    frames = dur * R.FPS

    fig = plt.figure(figsize=(R.W / R.DPI, R.H / R.DPI), dpi=R.DPI)
    gs = fig.add_gridspec(2, 2, height_ratios=[2.4, 1], hspace=0.15, wspace=0.06,
                          left=0.04, right=0.98, top=0.93, bottom=0.09)
    axL = fig.add_subplot(gs[0, 0]); axR = fig.add_subplot(gs[0, 1])
    axP = fig.add_subplot(gs[1, :]); axP.set_facecolor(R.PANEL)

    idx = np.linspace(1, T - 1, frames).astype(int)
    t_axis = np.arange(T) * dt_rec
    cam = R.make_camera([tA, tB], frames, idx, pad=1.5, min_half=3.0)

    def update(f):
        i = idx[f]
        for ax, traj, name in ((axL, tA, "universe A"), (axR, tB, "universe B  (+0.001)")):
            ax.clear()
            R.apply_camera(ax, cam[0][f], cam[1][f], cam[2][f], 1.4 * R.H / R.W)
            R.starfield(ax)
            ax.set_title(name, color=R.FG, fontsize=11)
            for b in range(3):
                R.fading_trail(ax, traj[:i, b], R.COLORS[b], span=500, lw=1.6)
                R.body_dot(ax, traj[i, b], R.COLORS[b], ms=7)
        axP.clear(); axP.set_facecolor(R.PANEL)
        axP.set_yscale("log")
        axP.set_xlim(0, t_axis[-1]); axP.set_ylim(max(sep[1] * 0.5, 1e-5), 20)
        axP.plot(t_axis[1:i], np.clip(sep[1:i], 1e-12, None), color="#FF5252", lw=1.8)
        axP.set_ylabel("|A − B|  (log)", fontsize=9)
        axP.grid(alpha=0.15)
        axP.text(0.99, 0.08, "straight line = exponential divergence  e^{λt}",
                 transform=axP.transAxes, ha="right", color=R.FG, alpha=0.7, fontsize=9)
    R.save(fig, update, frames, "shot05-divergence-long")

if __name__ == "__main__":
    shot05_long()
