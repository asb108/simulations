#!/usr/bin/env python3
"""
Quick demo - Run this to see three-body problem simulations in action!

Outputs will be saved to the 'out/' directory.

Usage:
    python demo.py                    # Run all quick demos
    python demo.py --figure-eight     # Just the figure-eight orbit
    python demo.py --chaos            # Just the chaotic divergence
    python demo.py --gallery          # Just the periodic orbit gallery
    python demo.py --all              # Generate all demos (slower)
"""
import sys
import os
from pathlib import Path

os.chdir(Path(__file__).parent)

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

import engine
import presets

BG = "#0B0F1A"
FG = "#E8EDF7"
DIM = "#5A6480"
COLORS = ["#4FC3F7", "#FFB74D", "#F06292"]

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "text.color": FG,
    "axes.edgecolor": DIM,
    "axes.labelcolor": FG,
    "xtick.color": DIM,
    "ytick.color": DIM,
    "font.family": "monospace",
})

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

W, H, FPS = 960, 540, 30
DPI = 100


def fading_trail(ax, xy, color, span, lw=2.0):
    pts = xy[max(0, len(xy) - span):]
    if len(pts) < 2:
        return
    from matplotlib.collections import LineCollection
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    rgba = matplotlib.colors.to_rgba_array([color] * len(segs))
    rgba[:, 3] = np.linspace(0.0, 0.95, len(segs)) ** 1.5
    lc = LineCollection(segs, linewidths=lw)
    lc.set_color(rgba)
    ax.add_collection(lc)


def body_dot(ax, p, color, ms=9):
    ax.plot(*p, "o", color=color, ms=ms * 2.6, alpha=0.14, mew=0)
    ax.plot(*p, "o", color=color, ms=ms * 1.5, alpha=0.35, mew=0)
    ax.plot(*p, "o", color=color, ms=ms, mew=0)
    ax.plot(*p, "o", color="white", ms=ms * 0.38, alpha=0.9, mew=0)


def starfield(ax):
    rng = np.random.default_rng(7)
    for _ in range(140):
        x, y = rng.random(), rng.random()
        s, a = rng.uniform(0.5, 2.2), rng.uniform(0.08, 0.4)
        ax.scatter(x, y, s=s, color=FG, alpha=a, transform=ax.transAxes, zorder=0, linewidths=0)


def demo_figure_eight():
    """The famous figure-eight solution - three equal masses chasing each other."""
    print("\n📐 Figure-Eight Orbit")
    print("   Three equal masses in a perfect periodic dance")
    
    pos, vel, m, dt, _ = presets.figure_eight()
    period = 6.3259
    loops = 3
    steps = int(loops * period / dt)
    rec = 20
    traj, _, _ = engine.simulate(pos, vel, m, dt, steps, record_every=rec)
    
    frames = int(loops * 4 * FPS)
    fig, ax = plt.subplots(figsize=(W / DPI, H / DPI), dpi=DPI)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45 * H / W, 1.45 * H / W)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Figure-Eight Orbit (Chenciner-Montgomery)", color=FG, fontsize=14, pad=10)
    starfield(ax)
    
    idx = np.linspace(1, len(traj) - 1, frames).astype(int)
    
    def update(f):
        ax.clear()
        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.45 * H / W, 1.45 * H / W)
        ax.set_aspect("equal")
        ax.axis("off")
        starfield(ax)
        ax.set_title("Figure-Eight Orbit (Chenciner-Montgomery)", color=FG, fontsize=14, pad=10)
        
        i = idx[f]
        for b in range(3):
            fading_trail(ax, traj[:i, b], COLORS[b], span=260, lw=2.2)
            body_dot(ax, traj[i, b], COLORS[b], ms=10)
    
    path = OUT / "demo_figure_eight.mp4"
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(path, writer=FFMpegWriter(fps=FPS, bitrate=8000))
    plt.close(fig)
    print(f"   ✓ Saved: {path}")
    return path


def demo_chaos():
    """The Pythagorean problem - bound chaos that eventually ejects."""
    print("\n🌀 Pythagorean Problem (Chaotic)")
    print("   Masses 3,4,5 at a 3-4-5 triangle -> eventual ejection")
    
    pos, vel, m, _, _ = presets.chaotic_seed()
    traj, _, _ = engine.simulate_adaptive(pos, vel, m, t_end=40.0, samples=2400)
    
    frames = 10 * FPS
    fig, ax = plt.subplots(figsize=(W / DPI, H / DPI), dpi=DPI)
    
    idx = np.linspace(1, len(traj) - 1, frames).astype(int)
    
    cx = traj.mean(axis=(1, 2))[:, 0]
    cy = traj.mean(axis=(1, 2))[:, 1]
    spread = np.abs(traj - traj.mean(axis=1, keepdims=True)).max(axis=(1, 2))
    half = np.maximum(spread * 1.5, 2.5)
    
    def update(f):
        ax.clear()
        ax.set_xlim(cx[f] - half[f], cx[f] + half[f])
        ax.set_ylim(cy[f] - half[f] * H / W, cy[f] + half[f] * H / W)
        ax.set_aspect("equal")
        ax.axis("off")
        starfield(ax)
        ax.set_title("Chaos: The Three-Body Problem", color=FG, fontsize=14, pad=10)
        
        i = idx[f]
        for b in range(3):
            ax.plot(traj[:, b, 0], traj[:, b, 1], color=COLORS[b], lw=1.0, alpha=0.12)
            fading_trail(ax, traj[:i, b], COLORS[b], span=600, lw=2.0)
            body_dot(ax, traj[i, b], COLORS[b], ms=9)
    
    path = OUT / "demo_chaos.mp4"
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(path, writer=FFMpegWriter(fps=FPS, bitrate=8000))
    plt.close(fig)
    print(f"   ✓ Saved: {path}")
    return path


def demo_gallery():
    """The Suvakov periodic orbit gallery."""
    print("\n🎨 Suvakov Gallery (Periodic Orbits)")
    print("   7 newly discovered periodic solutions (2013)")
    
    orbits = []
    labels = []
    for maker in presets.GALLERY:
        pos, vel, m, dt, label = maker()
        t_end = 1.02 * presets.PERIODS[label]
        traj, _, _ = engine.simulate_adaptive(pos, vel, m, t_end, samples=3000)
        orbits.append(traj)
        labels.append(label)
    
    n = len(orbits)
    cols = 4
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(W / DPI * 1.5, H / DPI * 1.5), dpi=DPI)
    axes = axes.flatten()
    
    for ax in axes:
        ax.set_facecolor(BG)
        ax.axis("off")
    
    for k, (traj, label) in enumerate(zip(orbits, labels)):
        ax = axes[k]
        lim = 1.05 * np.abs(traj).max()
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim * 0.9, lim * 0.9)
        ax.set_aspect("equal")
        ax.set_facecolor(BG)
        ax.set_title(label.capitalize(), color=FG, fontsize=11, pad=8)
        
        for b in range(3):
            ax.plot(traj[:, b, 0], traj[:, b, 1], color=COLORS[b], lw=0.8, alpha=0.85)
        
        for spine in ax.spines.values():
            spine.set_color(DIM)
    
    for k in range(len(orbits), len(axes)):
        axes[k].set_visible(False)
    
    path = OUT / "demo_gallery.png"
    fig.savefig(path, facecolor=BG, edgecolor="none", bbox_inches="tight")
    plt.close(fig)
    print(f"   ✓ Saved: {path}")
    return path


def demo_divergence():
    """Divergence from a 0.001 difference - twin universe experiment."""
    print("\n⚡ Sensitivity to Initial Conditions")
    print("   Two universes differ by 0.001 -> exponential divergence")
    
    pos, vel, m, _, _ = presets.chaotic_seed()
    t_end, samples = 40.0, 2000
    tA, tB, sep = engine.simulate_pair_adaptive(pos, vel, m, t_end, samples, nudge_body=2, nudge=1e-3)
    T = len(tA)
    
    frames = 8 * FPS
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
    gs = fig.add_gridspec(2, 2, height_ratios=[2, 1], hspace=0.15, wspace=0.06,
                          left=0.04, right=0.98, top=0.92, bottom=0.08)
    axL = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[0, 1])
    axP = fig.add_subplot(gs[1, :])
    axP.set_facecolor("#101528")
    
    idx = np.linspace(1, T - 1, frames).astype(int)
    t_axis = np.arange(T) * t_end / samples
    
    cx = np.mean([tA.mean(axis=1), tB.mean(axis=1)], axis=0)[:, 0]
    cy = np.mean([tA.mean(axis=1), tB.mean(axis=1)], axis=0)[:, 1]
    spread = np.maximum(np.abs(tA - tA.mean(axis=1, keepdims=True)).max(axis=(1, 2)),
                       np.abs(tB - tB.mean(axis=1, keepdims=True)).max(axis=(1, 2)))
    half = np.maximum(spread * 1.5, 2.5)
    
    def update(f):
        i = idx[f]
        
        for ax, traj, name in ((axL, tA, "Universe A"), (axR, tB, "Universe B (+0.001)")):
            ax.clear()
            ax.set_xlim(cx[i] - half[i], cx[i] + half[i])
            ax.set_ylim(cy[i] - half[i] * 0.9, cy[i] + half[i] * 0.9)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(name, color=FG, fontsize=11)
            starfield(ax)
            
            for b in range(3):
                fading_trail(ax, traj[:i, b], COLORS[b], span=400, lw=1.6)
                body_dot(ax, traj[i, b], COLORS[b], ms=7)
        
        axP.clear()
        axP.set_facecolor("#101528")
        axP.set_yscale("log")
        axP.set_xlim(0, t_axis[-1])
        axP.set_ylim(max(sep[1] * 0.5, 1e-5), 20)
        axP.plot(t_axis[1:i], np.clip(sep[1:i], 1e-12, None), color="#FF5252", lw=1.8)
        axP.set_ylabel("|A − B|  (log)", fontsize=9)
        axP.grid(alpha=0.15)
        axP.text(0.99, 0.08, "Exponential divergence: e^{λt}",
                 transform=axP.transAxes, ha="right", color=FG, alpha=0.7, fontsize=9)
    
    path = OUT / "demo_divergence.mp4"
    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(path, writer=FFMpegWriter(fps=FPS, bitrate=8000))
    plt.close(fig)
    print(f"   ✓ Saved: {path}")
    return path


def main():
    if "--help" in sys.argv or "-h" in sys.argv:
        print(__doc__)
        return
    
    print("=" * 60)
    print("  Three-Body Problem Simulations - Quick Demo")
    print("=" * 60)
    
    run_all = "--all" in sys.argv
    
    if "--figure-eight" in sys.argv or run_all:
        demo_figure_eight()
    
    if "--chaos" in sys.argv or run_all:
        demo_chaos()
    
    if "--gallery" in sys.argv or run_all:
        demo_gallery()
    
    if "--divergence" in sys.argv or run_all:
        demo_divergence()
    
    if len(sys.argv) == 1:
        print("\nRunning quick demos (use --all for full set)...")
        demo_figure_eight()
        demo_gallery()
    
    print("\n" + "=" * 60)
    print(f"  Output directory: {OUT}")
    print("  Use --figure-eight, --chaos, --gallery, --divergence, or --all")
    print("=" * 60)


if __name__ == "__main__":
    main()
