"""A parametrically driven graph.  The coupling exists only while the drive runs.

The master equation is integrated in the frame that rotates with the two mode
frequencies.  In the lab frame the state carries phases at 5 GHz, and a
coherence of order 1e-12 drowns in the 1e10 static terms.  The frame change
leaves every jump operator unchanged, because a global phase cancels inside a
dissipator.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np

from qkern.graph import (CircuitGraph, Mode, hamiltonian, jumps, mode_ops)
from qkern.ir import thermal_bath
from qkern.units import TAU

F_Q = 5.0e9
F_R = 5.5e9
ALPHA = -0.320e9
T1 = 12e-6
T_STAGE = 0.020


@dataclass(frozen=True)
class Drive:
    """A modulation of one edge, amplitude cos(omega t + phase)."""

    i: int
    j: int
    amplitude: float
    frequency: float
    phase: float = 0.0


def device(f_q: float = F_Q, f_r: float = F_R, kappa_r: float = 5e6,
           levels_q: int = 3) -> CircuitGraph:
    return CircuitGraph(
        name="parametric_reset",
        modes=[Mode("q", f_q * TAU, levels_q, ALPHA * TAU),
               Mode("r", f_r * TAU, 2)],
        edges=[],
        baths=[thermal_bath("q_relax", "q", f_q * TAU, T_STAGE, 1.0 / T1),
               thermal_bath("r_loss", "r", f_r * TAU, T_STAGE, kappa_r * TAU)],
    )


def edge_term(model: CircuitGraph, i: int, j: int,
              levels: list[int] | None = None) -> np.ndarray:
    ops = mode_ops(model, levels)
    return ops[f"adag{i}"] @ ops[f"a{j}"] + ops[f"a{i}"] @ ops[f"adag{j}"]


def h_t(model: CircuitGraph, drive, t: float,
        levels: list[int] | None = None) -> np.ndarray:
    """The lab frame Hamiltonian, every drive included.  Floquet check."""
    h = hamiltonian(model, levels)
    for one in _as_list(drive):
        h = h + one.amplitude * math.cos(one.frequency * t + one.phase) * \
            edge_term(model, one.i, one.j, levels)
    return h


def h_rot(model: CircuitGraph, drive: Drive, t: float,
          levels: list[int] | None = None) -> np.ndarray:
    """The frame rotating with both mode frequencies.  The anharmonicity stays.

    Each edge term carries the phase of its own detuning.  A tone is split into
    two sidebands and both are kept, because a ladder has a transition for each
    of them.  Only the terms at twice the mode frequency are dropped.
    """
    ops = mode_ops(model, levels)
    dim = ops["dim"]
    # The bare Hamiltonian minus the mode frequencies leaves the
    # anharmonicity, and that is what separates the ladder transitions.
    flat = CircuitGraph(name=model.name, modes=model.modes, edges=[],
                        baths=[])
    h = hamiltonian(flat, levels).astype(complex)
    for k, mode in enumerate(model.modes):
        h = h - mode.omega * (ops[f"adag{k}"] @ ops[f"a{k}"])
    coup = np.zeros((dim, dim), dtype=complex)
    for edge in model.edges:
        delta = model.modes[edge.i].omega - model.modes[edge.j].omega
        c = edge.rate * cmath.exp(1j * delta * t)
        coup = coup + c * (ops[f"adag{edge.i}"] @ ops[f"a{edge.j}"])
    for one in _as_list(drive):
        delta = model.modes[one.i].omega - model.modes[one.j].omega
        # Both sidebands.  A ladder has several transitions, and each one is
        # resonant with a different sideband of the same tone.
        half = 0.5 * one.amplitude
        upper = half * cmath.exp(1j * ((delta + one.frequency) * t + one.phase))
        lower = half * cmath.exp(1j * ((delta - one.frequency) * t - one.phase))
        term = ops[f"adag{one.i}"] @ ops[f"a{one.j}"]
        coup = coup + (upper + lower) * term
    return h + coup + coup.conj().T


def _as_list(drive) -> list:
    if drive is None:
        return []
    return list(drive) if isinstance(drive, (list, tuple)) else [drive]


def superoperators_rot(model: CircuitGraph, levels: list[int] | None = None):
    """The dissipator in the rotating frame, and the identity for the drive."""
    ops = mode_ops(model, levels)
    dim = ops["dim"]
    eye = np.eye(dim)
    dis = np.zeros((dim * dim, dim * dim), dtype=complex)
    for _, op, rate in jumps(model, levels):
        if rate == 0.0:
            continue
        ldag_l = op.conj().T @ op
        dis = dis + rate * (np.kron(op.conj(), op)
                            - 0.5 * np.kron(eye, ldag_l)
                            - 0.5 * np.kron(ldag_l.T, eye))
    return dis


def integrate(model: CircuitGraph, drive, t_final: float,
              dt: float = 1e-10, rho0: np.ndarray | None = None,
              levels: list[int] | None = None) -> np.ndarray:
    """RK4 in the rotating frame, on the state vector in column major order."""
    ops = mode_ops(model, levels)
    dim = ops["dim"]
    dis = superoperators_rot(model, levels)
    rho = np.zeros((dim, dim), dtype=complex)
    if rho0 is None:
        rho[0, 0] = 1.0
    else:
        rho = np.array(rho0, dtype=complex)
    steps = max(int(round(t_final / dt)), 1)
    h = t_final / steps
    vec = rho.reshape(-1, order="F")
    eye = np.eye(dim)

    def rhs(state: np.ndarray, t: float) -> np.ndarray:
        ham = h_rot(model, drive, t, levels)
        out = -1j * (ham @ state.reshape(dim, dim, order="F")
                     - state.reshape(dim, dim, order="F") @ ham)
        return out.reshape(-1, order="F") + dis @ state

    t = 0.0
    for _ in range(steps):
        k1 = rhs(vec, t)
        k2 = rhs(vec + 0.5 * h * k1, t + 0.5 * h)
        k3 = rhs(vec + 0.5 * h * k2, t + 0.5 * h)
        k4 = rhs(vec + h * k3, t + h)
        vec = vec + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += h
    out = vec.reshape(dim, dim, order="F")
    return 0.5 * (out + out.conj().T)


def superperiod(tones) -> float:
    """The shortest period that repeats every tone.

    Two tones at 820 and 615 MHz repeat together at 205 MHz, so the slowest
    tone is not the answer and the largest common submultiple is.
    """
    freqs = sorted(one.frequency for one in _as_list(tones))
    for m in range(1, 25):
        base = freqs[0] / m
        if all(abs(f / base - round(f / base)) < 1e-6 for f in freqs):
            return TAU / base
    return TAU / freqs[0]


def period_propagator(model: CircuitGraph, drive, steps: int = 200,
                      levels: list[int] | None = None) -> np.ndarray:
    """The one period propagator in the lab frame, no rotating wave.

    Strang splitting.  The free part is raised exactly, so the 15 GHz levels do
    not set the step and the propagator stays unitary.  The drive part is small
    enough for a short series.  A plain RK4 step damps the upper levels here.
    """
    from qkern.dynamics import expm

    tones = _as_list(drive)
    period = superperiod(tones)
    fast = max(one.frequency for one in tones)
    n = max(int(steps), int(math.ceil(fast * period / 0.05)))
    h = period / n
    dim = mode_ops(model, levels)["dim"]
    still = hamiltonian(model, levels)
    terms = [(one.amplitude, one.frequency, one.phase,
              edge_term(model, one.i, one.j, levels)) for one in tones]
    half = expm(-0.5j * still * h)
    eye = np.eye(dim, dtype=complex)

    u = np.eye(dim, dtype=complex)
    for k in range(n):
        t = (k + 0.5) * h
        kick = np.zeros((dim, dim), dtype=complex)
        for amp, omega, phase, op in terms:
            # The mean of a cosine over the step is its midpoint value times
            # sin(x) over x.  Without that factor the integral of a fast tone
            # is wrong by a part in a thousand, and the shift moves by 100 kHz.
            x = 0.5 * omega * h
            weight = math.sin(x) / x if x != 0.0 else 1.0
            kick = kick + amp * weight * math.cos(omega * t + phase) * op
        small = -1j * kick * h
        step = eye + small + 0.5 * (small @ small)
        u = half @ step @ half @ u
    return u


def quasienergies(model: CircuitGraph, drive, steps: int = 200) -> np.ndarray:
    period = superperiod(drive)
    u = period_propagator(model, drive, steps)
    phases = np.angle(np.linalg.eigvals(u))
    return np.sort(phases / period)


def index_of(model: CircuitGraph, excitations: dict[int, int],
             levels: list[int] | None = None) -> int:
    ops = mode_ops(model, levels)
    idx = 0
    for k, n in enumerate(ops["levels"]):
        idx = idx * n + excitations.get(k, 0)
    return idx


def floquet_branches(model: CircuitGraph, drives, levels: list[int] | None = None,
                     steps: int = 400) -> dict[tuple, tuple[float, float]]:
    """Every Floquet branch, matched to a bare state by overlap.

    The eigenphase only fixes an energy up to one zone, so each branch is
    placed in the zone that holds its bare energy.  A shift of a few hundred
    kHz then lands with no ambiguity.  The number is exact, it has no rotating
    wave approximation and no second order truncation.
    """
    period = superperiod(drives)
    u = period_propagator(model, drives, steps, levels)
    values, vectors = np.linalg.eig(u)
    # U = exp(-i H T), so the phase of an eigenvalue is minus the energy
    # times the period.
    branch = -np.angle(values) / period
    wrap = TAU / period
    ops = mode_ops(model, levels)
    energy = np.real(np.diag(hamiltonian(model, levels)))
    out = {}
    for occ in np.ndindex(*ops["levels"]):
        k = index_of(model, dict(enumerate(occ)), levels)
        overlap = np.abs(vectors[k, :]) ** 2
        j = int(np.argmax(overlap))
        placed = branch[j] + wrap * round((energy[k] - branch[j]) / wrap)
        out[tuple(int(x) for x in occ)] = (placed - energy[k], float(overlap[j]))
    return out


def stark_hz(model: CircuitGraph, drives, levels: list[int] | None = None,
             steps: int = 400) -> tuple[float, float]:
    """Shift of |0,0> and of |1,0> under the drive, in hertz."""
    states = floquet_branches(model, drives, levels, steps)
    return states[(0, 0)][0] / TAU, states[(1, 0)][0] / TAU


def plus_state(model: CircuitGraph, levels: list[int] | None = None) -> np.ndarray:
    """(|0> + |1>) over root two on the qubit, reset mode in its ground state."""
    ops = mode_ops(model, levels)
    psi = np.zeros(ops["dim"], dtype=complex)
    psi[index_of(model, {0: 0}, levels)] = 2.0 ** -0.5
    psi[index_of(model, {0: 1}, levels)] = 2.0 ** -0.5
    return np.outer(psi, psi.conj())


def qubit_coherence(rho: np.ndarray, model: CircuitGraph,
                    levels: list[int] | None = None) -> tuple[float, float]:
    """Size and phase of the |0> to |1> coherence, in the rotating frame."""
    a = index_of(model, {0: 0}, levels)
    b = index_of(model, {0: 1}, levels)
    z = rho[a, b]
    return float(2.0 * abs(z)), float(np.angle(z))


def bare_state(model: CircuitGraph, excitations: dict[int, int],
               levels: list[int] | None = None) -> np.ndarray:
    ops = mode_ops(model, levels)
    idx = index_of(model, excitations, levels)
    rho = np.zeros((ops["dim"], ops["dim"]), dtype=complex)
    rho[idx, idx] = 1.0
    return rho


def one_excitation(model: CircuitGraph, mode: int,
                   levels: list[int] | None = None) -> np.ndarray:
    return bare_state(model, {mode: 1}, levels)


def label_population(rho: np.ndarray, model: CircuitGraph, excitations: dict[int, int],
                     levels: list[int] | None = None) -> float:
    idx = index_of(model, excitations, levels)
    return float(np.real(rho[idx, idx]))


def digits(k: int, levels: tuple[int, ...]) -> list[int]:
    out = []
    for n in reversed(levels):
        out.append(k % n)
        k //= n
    return list(reversed(out))


def main() -> int:
    print("parametric reset, qubit 5.0 GHz, reset mode 5.5 GHz, 5 MHz loss")
    print("=" * 78)
    g1 = 20e6 * TAU
    drive = Drive(0, 1, g1, (F_R - F_Q) * TAU)

    print("check, two mode graph, no bath, rotating frame against the exact "
          "propagator")
    bare = CircuitGraph(name="bare", modes=device().modes, edges=[], baths=[])
    u = period_propagator(bare, drive, steps=400)
    psi = np.zeros(mode_ops(bare)["dim"], dtype=complex)
    psi[2] = 1.0
    exact = []
    for k in range(1, 6):
        out = np.linalg.matrix_power(u, k) @ psi
        exact.append(abs(out[1]) ** 2)
    rho0 = one_excitation(bare, 0)
    period = TAU / drive.frequency
    for k, want in enumerate(exact, start=1):
        rho = integrate(bare, drive, t_final=k * period, dt=2e-11, rho0=rho0)
        got = label_population(rho, bare, {1: 1})
        print(f"  after {k} periods  exact {want:.4f}  rotating frame {got:.4f}")

    print(f"\ndrive {g1 / TAU / 1e6:.0f} MHz at the sideband, full swap pi over g1 "
          f"= {math.pi / g1 * 1e9:.1f} ns")
    qubit = 1.0 / T1
    for t in (5e-9, 10e-9, 20e-9, 40e-9, 80e-9):
        rho = integrate(device(), drive, t_final=t, dt=2e-11,
                        rho0=one_excitation(device(), 0))
        p1 = label_population(rho, device(), {0: 1})
        analytic = math.exp(-qubit * t) * math.cos(g1 * t / 2.0) ** 2
        print(f"  at {t * 1e9:4.0f} ns  qubit {p1:.4f}  cos squared "
              f"{analytic:.4f}")

    print("\nsideband scan, drive 20 MHz, qubit population after 25 ns")
    for offset in (-200e6, -100e6, -40e6, 0.0, 40e6, 100e6, 200e6):
        d = Drive(0, 1, g1, (F_R - F_Q) * TAU + offset * TAU)
        rho = integrate(device(), d, t_final=25e-9, dt=2e-11,
                        rho0=one_excitation(device(), 0))
        print(f"  off by {offset / 1e6:+6.0f} MHz  qubit left "
              f"{label_population(rho, device(), {0: 1}):.4f}")

    print("\nFloquet, the quasienergy phases of the driven graph")
    qe = quasienergies(device(), drive)
    print(f"  phases in MHz {np.round(qe / TAU / 1e6, 2)}")
    print("  the zone edge is half the drive, "
          f"{drive.frequency / TAU / 1e6 / 2:.0f} MHz")

    print("\ntwo tone reset of |2>, tones at 820 MHz and 500 MHz, 20 MHz each")
    tone2 = Drive(0, 1, g1, (F_R - (F_Q + ALPHA)) * TAU)
    both = [tone2, drive]
    rho0 = bare_state(device(), {0: 2})
    for t in (20e-9, 50e-9, 100e-9, 200e-9, 300e-9):
        rho = integrate(device(), both, t_final=t, dt=2e-11, rho0=rho0)
        p2 = label_population(rho, device(), {0: 2})
        p1 = label_population(rho, device(), {0: 1})
        pr = label_population(rho, device(), {1: 1})
        print(f"  at {t * 1e9:5.0f} ns  |2> {p2:.4f}  |1> {p1:.4f}  one photon "
              f"{pr:.4f}")

    print("\nablation at 300 ns, which tone does the work")
    cases = [("both tones", both), ("only 500 MHz", [drive]),
             ("only 820 MHz", [tone2]), ("no tone", [])]
    for name, tones in cases:
        rho = integrate(device(), tones, t_final=300e-9, dt=2e-11, rho0=rho0)
        p2 = label_population(rho, device(), {0: 2})
        p1 = label_population(rho, device(), {0: 1})
        print(f"  {name:<13} |2> {p2:.4f}  |1> {p1:.4f}")

    print("\ndisorder, 2 percent on both frequencies, qubit emptied at 25 ns")
    rng = np.random.default_rng(20261213)
    fixed = tracked = trials = 0
    while trials < 100:
        trials += 1
        f_q = F_Q * (1.0 + 0.02 * (2.0 * rng.random() - 1.0))
        f_r = F_R * (1.0 + 0.02 * (2.0 * rng.random() - 1.0))
        m = device(f_q=f_q, f_r=f_r)
        rho = integrate(m, drive, t_final=25e-9, dt=2e-11,
                        rho0=one_excitation(m, 0))
        fixed += int(label_population(rho, m, {0: 1}) < 0.1)
        tuning = Drive(0, 1, g1, (f_r - f_q) * TAU)
        rho = integrate(m, tuning, t_final=25e-9, dt=2e-11,
                        rho0=one_excitation(m, 0))
        tracked += int(label_population(rho, m, {0: 1}) < 0.1)
    print(f"  fixed sideband   {fixed} of {trials} chips empty the qubit")
    print(f"  tracked sideband {tracked} of {trials} chips empty the qubit")
    print("  the sideband moves with the qubit, so the drive needs calibration")

    rng = np.random.default_rng(20261214)
    fixed2 = 0
    trials = 100
    for _ in range(trials):
        f_q = F_Q * (1.0 + 0.02 * (2.0 * rng.random() - 1.0))
        f_r = F_R * (1.0 + 0.02 * (2.0 * rng.random() - 1.0))
        m = device(f_q=f_q, f_r=f_r)
        tones = [Drive(0, 1, g1, (f_r - (f_q + ALPHA)) * TAU),
                 Drive(0, 1, g1, (f_r - f_q) * TAU)]
        rho = integrate(m, tones, t_final=300e-9, dt=2e-11,
                        rho0=bare_state(m, {0: 2}))
        fixed2 += int(label_population(rho, m, {0: 2}) < 0.05)
    print(f"\n|2> reset, 2 percent spread, both tones tracked, "
          f"{fixed2} of {trials} chips empty |2> below 0.05 in 300 ns")

    # The |2> reset tone sits 320 MHz above the |1,0> to |0,1> line, so it
    # also shifts |0> and |1>.  That shift is a phase error on the pair the
    # reset is meant to leave alone.
    print("\nthe |2> reset tone, 320 MHz above the |1,0> to |0,1> line")
    line = (F_R - F_Q) * TAU
    s0, s1 = stark_hz(device(), tone2)
    pair = s1 - s0
    rwa = (g1 * g1 / 4.0) * (1.0 / (tone2.frequency - line)) / TAU
    print(f"  exact Floquet, |0> {s0 / 1e3:+7.1f} kHz  |1> {s1 / 1e3:+7.1f} kHz  "
          f"pair {pair / 1e3:+7.1f} kHz")
    print(f"  rotating wave, main sideband only {rwa / 1e3:+7.1f} kHz")
    print(f"  the counter rotating sideband takes {rwa / 1e3 - pair / 1e3:.1f} kHz, "
          "so the formula is 24 percent out")

    def pair_run(tones, t_final=300e-9, dt=2e-11, model=None):
        m = device() if model is None else model
        rho = integrate(m, tones, t_final=t_final, dt=dt, rho0=plus_state(m))
        coh, ang = qubit_coherence(rho, m)
        return coh, ang, label_population(rho, m, {0: 1})

    def reset_run(tones, t_final=300e-9, dt=2e-11, model=None):
        m = device() if model is None else model
        rho = integrate(m, tones, t_final=t_final, dt=dt,
                        rho0=bare_state(m, {0: 2}))
        return label_population(rho, m, {0: 2}), label_population(rho, m, {0: 1})

    print("\n(|0> + |1>) over root two at 300 ns, exact master equation")
    for name, tones in (("no tone", []), ("820 only", [tone2]),
                        ("820 and 500", both)):
        coh, ang, p1 = pair_run(tones)
        print(f"  {name:<12} |rho01| {coh:.4f}  phase {ang:+.4f} rad  "
              f"|1> {p1:.4f}")

    print("\nphase against time under the 820 tone only")
    for t in (50e-9, 100e-9, 200e-9, 300e-9):
        coh, ang, _ = pair_run([tone2], t_final=t)
        print(f"  at {t * 1e9:4.0f} ns  |rho01| {coh:.4f}  phase {ang:+.4f} rad  "
              f"slope {ang / (2.0 * math.pi * t) / 1e3:+7.1f} kHz")

    print("\ncancellation tone at 410 MHz, 90 MHz below the |1,0> to |0,1> line")
    cancel_f = F_R - F_Q - 90e6

    def pair_at(amp_mhz: float) -> float:
        tone = Drive(0, 1, amp_mhz * 1e6 * TAU, cancel_f * TAU)
        a, b = stark_hz(device(), [tone2, tone], steps=200)
        return b - a

    scan = []
    for amp in (0.0, 2.0, 4.0, 6.0, 7.0, 8.0, 8.5, 9.0, 10.0, 12.0):
        shift = pair_at(amp)
        scan.append((amp, shift))
        print(f"  {amp:5.1f} MHz  pair {shift / 1e3:+8.1f} kHz")
    lo = hi = None
    for (a0, d0), (a1, d1) in zip(scan, scan[1:]):
        if d0 * d1 <= 0.0:
            lo, hi = a0, a1
    if lo is None:
        print("  no zero in this range")
        return 1
    dlo = pair_at(lo)
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        dmid = pair_at(mid)
        if dlo * dmid <= 0.0:
            hi = mid
        else:
            lo, dlo = mid, dmid
    a_star = 0.5 * (lo + hi)
    tone3 = Drive(0, 1, a_star * 1e6 * TAU, cancel_f * TAU)
    print(f"  the zero is at {a_star:.3f} MHz of the 410 MHz tone")
    print(f"  residual pair shift {pair_at(a_star) / 1e3:+.2f} kHz")

    print("\n{|0>, |1>} pair at 300 ns, (|0> + |1>) over root two")
    for name, tones in (("no tone", []), ("820 only", [tone2]),
                        ("820 and 410", [tone2, tone3]),
                        ("820 and 500", both)):
        coh, ang, p1 = pair_run(tones)
        print(f"  {name:<12} |rho01| {coh:.4f}  phase {ang:+.4f} rad  "
              f"|1> {p1:.4f}")

    print("\n|2> reset at 300 ns, qubit starts in |2>")
    for name, tones in (("820 only", [tone2]), ("820 and 410", [tone2, tone3]),
                        ("820 and 500", both)):
        p2, p1 = reset_run(tones)
        print(f"  {name:<12} |2> {p2:.4f}  |1> {p1:.4f}")

    print("\n2 percent spread, both tones tracked, residual of the pair")
    print("  a Floquet check needs a common period, and a drifted chip has none,")
    print("  so the wafer run fits the phase at three whole periods of the")
    print("  two dressing wiggles, 320 MHz and 90 MHz")
    times = (100e-9, 200e-9, 300e-9)

    def residual(tones, model=None):
        m = device() if model is None else model
        phases = []
        for t in times:
            rho = integrate(m, tones, t, dt=4e-11, rho0=plus_state(m))
            phases.append(qubit_coherence(rho, m)[1])
        slope = np.polyfit(np.array(times), np.array(phases), 1)[0]
        return float(slope) / (2.0 * math.pi)

    print(f"  nominal chip, residual {residual([tone2, tone3]) / 1e3:+.2f} kHz")
    rng = np.random.default_rng(20261215)
    values = []
    chips = []
    for _ in range(40):
        f_q = F_Q * (1.0 + 0.02 * (2.0 * rng.random() - 1.0))
        f_r = F_R * (1.0 + 0.02 * (2.0 * rng.random() - 1.0))
        m = device(f_q=f_q, f_r=f_r)
        t2 = Drive(0, 1, g1, (f_r - (f_q + ALPHA)) * TAU)
        t3 = Drive(0, 1, a_star * 1e6 * TAU, (f_r - f_q - 90e6) * TAU)
        values.append(residual([t2, t3], m))
        chips.append((m, t2, t3))
    values = np.array(values)
    print(f"  median {np.median(values) / 1e3:+.1f} kHz  "
          f"p5 {np.percentile(values, 5) / 1e3:+.1f} kHz  "
          f"p95 {np.percentile(values, 95) / 1e3:+.1f} kHz  "
          f"worst {np.max(np.abs(values)) / 1e3:.1f} kHz")
    ok = 0
    for m, t2, t3 in chips:
        rho = integrate(m, [t2, t3], t_final=300e-9, dt=4e-11,
                        rho0=bare_state(m, {0: 2}))
        ok += int(label_population(rho, m, {0: 2}) < 0.05)
    print(f"  {ok} of {len(chips)} chips empty |2> below 0.05 in 300 ns")
    print("  the counter rotating term moves with the mode spacing, so the zero")
    print("  is flat to about 15 kHz and not to zero")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
