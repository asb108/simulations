"""
Three-body engine — the ~40 lines shown in the video, plus batch helpers.
Units: G = 1, masses ~1, natural units (matches Chenciner-Montgomery convention).
State layout: pos (n,2), vel (n,2). 2D — every shot in the video is planar.
"""
import numpy as np

G = 1.0
SOFTENING = 0.0  # keep 0 for the video's honest physics; ejections are real


def acc_naive(pos, masses):
    """Pairwise Newtonian gravity. The loop version — this is what's on screen
    in the video. Kept verbatim for authenticity; acc() below is the fast twin."""
    n = len(masses)
    a = np.zeros_like(pos)
    for i in range(n):
        for j in range(n):
            if i != j:
                r = pos[j] - pos[i]
                d = np.linalg.norm(r)
                a[i] += G * masses[j] * r / (d**2 + SOFTENING**2) ** 1.5
    return a


def acc(pos, masses):
    """Vectorized version of acc_naive — identical physics, ~10x faster."""
    r = pos[None, :, :] - pos[:, None, :]              # r[i,j] = pos[j]-pos[i]
    d2 = np.sum(r**2, axis=-1) + SOFTENING**2
    np.fill_diagonal(d2, 1.0)                          # avoid /0 on self-pairs
    inv_d3 = d2 ** -1.5
    np.fill_diagonal(inv_d3, 0.0)
    return G * np.sum(r * (inv_d3[:, :, None] * masses[None, :, None]), axis=1)


def euler_step(pos, vel, masses, dt):
    """The 'obvious' integrator — shown failing live in Act 1 (energy leak,
    orbit spirals outward). Two lines, honest and wrong."""
    return pos + dt * vel, vel + dt * acc(pos, masses)


def rk4_step(pos, vel, masses, dt):
    """Classic 4th-order Runge-Kutta (video Act 1)."""
    def deriv(p, v):
        return v, acc(p, masses)

    k1p, k1v = deriv(pos, vel)
    k2p, k2v = deriv(pos + dt / 2 * k1p, vel + dt / 2 * k1v)
    k3p, k3v = deriv(pos + dt / 2 * k2p, vel + dt / 2 * k2v)
    k4p, k4v = deriv(pos + dt * k3p, vel + dt * k3v)
    pos = pos + dt / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
    vel = vel + dt / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return pos, vel


def leapfrog_step(pos, vel, masses, dt):
    """Kick-drift-kick velocity Verlet — symplectic (video Act 5)."""
    vel = vel + 0.5 * dt * acc(pos, masses)
    pos = pos + dt * vel
    vel = vel + 0.5 * dt * acc(pos, masses)
    return pos, vel


def energy(pos, vel, masses):
    """Total mechanical energy — the lie detector for integrators."""
    ke = 0.5 * np.sum(masses * np.sum(vel**2, axis=1))
    pe = 0.0
    n = len(masses)
    for i in range(n):
        for j in range(i + 1, n):
            pe -= G * masses[i] * masses[j] / np.linalg.norm(pos[j] - pos[i])
    return ke + pe


def simulate(pos, vel, masses, dt, steps, integrator=rk4_step, record_every=1):
    """Run and record. Returns (traj[T,n,2], vels[T,n,2], energies[T])."""
    pos, vel = np.array(pos, float), np.array(vel, float)
    masses = np.array(masses, float)
    traj, vels, energies = [pos.copy()], [vel.copy()], [energy(pos, vel, masses)]
    for s in range(steps):
        pos, vel = integrator(pos, vel, masses, dt)
        if (s + 1) % record_every == 0:
            traj.append(pos.copy())
            vels.append(vel.copy())
            energies.append(energy(pos, vel, masses))
    return np.array(traj), np.array(vels), np.array(energies)


def simulate_pair(pos, vel, masses, dt, steps, nudge_body=2, nudge=1e-3,
                  integrator=rk4_step, record_every=1):
    """The Act-3 experiment: two universes, one nudged by `nudge` in x.
    Returns (trajA, trajB, separation[T])."""
    pos_b = np.array(pos, float).copy()
    pos_b[nudge_body, 0] += nudge  # the 3-line diff, line 3
    trajA, _, _ = simulate(pos, vel, masses, dt, steps, integrator, record_every)
    trajB, _, _ = simulate(pos_b, vel, masses, dt, steps, integrator, record_every)
    sep = np.linalg.norm(trajA - trajB, axis=(1, 2))
    return trajA, trajB, sep


def simulate_adaptive(pos, vel, masses, t_end, samples=4000, rtol=1e-11):
    """High-accuracy adaptive integration (DOP853) for RENDERS with close
    encounters (Pythagorean, Suvakov orbits). The on-screen teaching code
    stays RK4 — this is production plumbing, not a change of physics."""
    from scipy.integrate import solve_ivp
    masses = np.array(masses, float)
    n = len(masses)

    def rhs(t, y):
        p = y[: 2 * n].reshape(n, 2)
        v = y[2 * n:].reshape(n, 2)
        return np.concatenate([v.ravel(), acc(p, masses).ravel()])

    y0 = np.concatenate([np.ravel(pos), np.ravel(vel)]).astype(float)
    ts = np.linspace(0.0, t_end, samples)
    sol = solve_ivp(rhs, (0.0, t_end), y0, method="DOP853", t_eval=ts,
                    rtol=rtol, atol=1e-12)
    traj = sol.y[: 2 * n].T.reshape(-1, n, 2)
    vels = sol.y[2 * n:].T.reshape(-1, n, 2)
    energies = np.array([energy(traj[i], vels[i], masses) for i in range(len(traj))])
    return traj, vels, energies


def simulate_pair_adaptive(pos, vel, masses, t_end, samples=4000,
                           nudge_body=2, nudge=1e-3, rtol=1e-11):
    """Adaptive twin-universe run. Returns (trajA, trajB, separation[T])."""
    pos_b = np.array(pos, float).copy()
    pos_b[nudge_body, 0] += nudge
    trajA, _, _ = simulate_adaptive(pos, vel, masses, t_end, samples, rtol)
    trajB, _, _ = simulate_adaptive(pos_b, vel, masses, t_end, samples, rtol)
    m = min(len(trajA), len(trajB))
    trajA, trajB = trajA[:m], trajB[:m]
    sep = np.linalg.norm(trajA - trajB, axis=(1, 2))
    return trajA, trajB, sep
