# Three-Body Problem Simulations

Production-ready Python physics simulations for the Three-Body Problem, featuring accurate N-body dynamics, multiple integrators, and high-quality visualizations.

## Quick Start

```bash
# Run demo (generates sample videos)
python demo.py

# Specific demos
python demo.py --figure-eight    # Famous figure-8 orbit
python demo.py --chaos           # Pythagorean problem (chaotic)
python demo.py --gallery         # 7 periodic orbits (PNG)
python demo.py --divergence      # Sensitivity to initial conditions
python demo.py --all             # Run all demos

# Full renders (production quality)
python render.py shot01          # Preview (960x540 @30fps)
python render.py shot01 --final  # Final (1920x1080 @60fps)
python render.py shot05          # The divergence money shot
python render.py gallery         # Orbit contact sheet
```

## Docker

```bash
# Build
docker build -t three-body-sim .

# Run all demos
docker run -v $(pwd)/out:/app/out three-body-sim

# Run specific demo
docker run -v $(pwd)/out:/app/out three-body-sim --figure-eight
```

## Structure

```
├── demo.py              # Quick start - run this first!
├── engine.py            # Core physics (40 lines, as shown in video)
├── presets.py           # Initial conditions
├── render.py            # Production renderers (11 shots)
├── render_shot05_long.py    # Extended 48s divergence
├── render_v3_long_sims.py   # Batch renderer
├── thumbnail.py         # YouTube thumbnail generator
├── Dockerfile           # Containerized environment
└── requirements.txt     # Python dependencies
```

## Physics Engine

The `engine.py` module (~40 lines shown in video) implements:

- **Newtonian gravity** in 2D (G=1, natural units)
- **Integrators**: Euler (failing), RK4, Leapfrog (symplectic)
- **Energy tracking** - the "lie detector" for integrators
- **Adaptive DOP853** for close encounters
- **Twin-universe experiments** - divergence from 0.001 differences

## Initial Conditions

- `two_body()` - Clean elliptical orbit
- `figure_eight()` - Chenciner-Montgomery (T≈6.326)
- `chaotic_seed()` - Pythagorean problem (Burrau 1913)
- **Suvakov Gallery**: butterfly, bumblebee, moth, dragonfly, yarn, yin-yang

## Render Shots

| Shot | Description | Duration (final) |
|------|-------------|------------------|
| shot00 | Cold open - Pythagorean dance | 12s |
| shot01 | Two-body ellipse + analytic overlay | 12s |
| shot02 | Third body injection → chaos | 14s |
| shot03 | Poincaré section (Hénon-Heiles) | 16s |
| shot04 | Homoclinic tangle (standard map) | 12s |
| shot05 | Divergence: split-screen + log plot | 18s |
| shot06 | Figure-eight (5 loops) | 20s |
| shot07 | Lagrange points (Earth-Moon) | 12s |
| shot08 | Gallery montage (7 orbits) | 21s |
| shot09 | RK4 vs Leapfrog energy drift | 10s |
| shot10 | Solar system ensemble | 14s |

## Dependencies

```
pip install numpy matplotlib scipy pillow
```

- NumPy: vectorized physics
- Matplotlib: rendering + animations
- SciPy: adaptive integration
- Pillow: thumbnail compositing

## Accuracy

- Energy tracked to ~10⁻¹⁰ (DOP853)
- Periodic orbits verified against published values
- RK4 shown failing vs Leapfrog bounded
- No softening (honest close encounters)

## Output

All renders save to `out/`:
- `.mp4` videos (H.264)
- `.png` thumbnails and galleries
- `-final.mp4` for full resolution

## License

MIT

## Credits

- Chenciner-Montgomery figure-eight
- Suvakov-Dmitrasinovic (2013) periodic solutions
- Burrau (1913) Pythagorean problem
- Hénon-Heiles potential
- Lagrange points (CR3BP)
