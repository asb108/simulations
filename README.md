# Simulations

Production-ready physics simulations for scientific visualization and education.

## Projects

### [Three-Body Problem](./three-body-problem/)

Python simulations of the gravitational three-body problem, featuring:
- Famous periodic solutions (figure-eight, Suvakov gallery)
- Chaotic dynamics (Pythagorean problem)
- Sensitivity to initial conditions
- High-quality video renders

**Quick Start:**
```bash
cd three-body-problem
python demo.py --figure-eight
```

## Requirements

- Python 3.11+
- NumPy, Matplotlib, SciPy, Pillow
- FFmpeg (for video output)

## Docker

Each project has its own Dockerfile:
```bash
cd three-body-problem
docker build -t three-body-sim .
docker run -v $(pwd)/out:/app/out three-body-sim
```

## License

MIT
