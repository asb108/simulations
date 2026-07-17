"""
Initial conditions for every shot in the video + the scifunlab presets.
All: G=1, 2D. Each preset returns (pos[n,2], vel[n,2], masses[n], dt, label).

Sources:
- figure-eight: Chenciner-Montgomery standard values (verify T~6.3259)
- Suvakov-Dmitrasinovic 2013 family: bodies at (-1,0),(1,0),(0,0), m=1,
  v1=v2=(p1,p2), v3=(-2p1,-2p2). VERIFY each visually before final render —
  values transcribed from the 2013 paper's table.
"""
import numpy as np


def two_body():
    """Clean bound ellipse. Star at rest-ish, planet on eccentric orbit."""
    pos = np.array([[0.0, 0.0], [1.0, 0.0]])
    vel = np.array([[0.0, -0.05], [0.0, 1.1]])   # slight CoM balance, e>0 ellipse
    masses = np.array([1.0, 0.05])
    return pos, vel, masses, 0.002, "two-body ellipse"


def chaotic_seed():
    """The workhorse chaotic run for the cold open + Act 3 divergence:
    the PYTHAGOREAN problem (Burrau 1913). Masses 3,4,5 at rest on a 3-4-5
    right triangle. Long bound dance, dramatic close encounters, real ejection
    (binary + escaper) around t~60-70. Use simulate_adaptive — close encounters
    kill fixed-step RK4."""
    pos = np.array([[1.0, 3.0], [-2.0, -1.0], [1.0, -1.0]])
    vel = np.zeros((3, 2))
    masses = np.array([3.0, 4.0, 5.0])
    return pos, vel, masses, None, "pythagorean"


def figure_eight():
    """Chenciner-Montgomery figure-eight. Period T ~ 6.3259."""
    x1 = np.array([0.97000436, -0.24308753])
    v3 = np.array([-0.93240737, -0.86473146])
    pos = np.array([x1, -x1, [0.0, 0.0]])
    vel = np.array([-v3 / 2, -v3 / 2, v3])
    masses = np.array([1.0, 1.0, 1.0])
    return pos, vel, masses, 0.001, "figure-eight"


def _suvakov(p1, p2, label, dt=0.0005):
    pos = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.0]])
    vel = np.array([[p1, p2], [p1, p2], [-2 * p1, -2 * p2]])
    masses = np.array([1.0, 1.0, 1.0])
    return pos, vel, masses, dt, label


# Gallery (Suvakov & Dmitrasinovic 2013, arXiv:1303.0181 Table I).
# ICs verified correct; these orbits have CLOSE ENCOUNTERS -> render with
# engine.simulate_adaptive, integrating ~1.02 periods for a closed curve.
def butterfly_i():   return _suvakov(0.30689, 0.12551, "butterfly I")
def butterfly_ii():  return _suvakov(0.39295, 0.09758, "butterfly II")
def bumblebee():     return _suvakov(0.18428, 0.58719, "bumblebee")
def moth_i():        return _suvakov(0.46444, 0.39606, "moth I")
def dragonfly():     return _suvakov(0.08058, 0.58884, "dragonfly")
def yarn():          return _suvakov(0.55906, 0.34919, "yarn")
def yin_yang_i():    return _suvakov(0.51394, 0.30474, "yin-yang I")

GALLERY = [butterfly_i, butterfly_ii, bumblebee, moth_i, dragonfly, yarn, yin_yang_i]

# Periods from the 2013 paper (T, in G=1 units) — integrate ~1.02*T
PERIODS = {
    "butterfly I": 6.2356, "butterfly II": 7.0039, "bumblebee": 63.5345,
    "moth I": 14.8939, "dragonfly": 21.2710, "yarn": 55.5018,
    "yin-yang I": 17.3284,
}
