"""A small multi-mode circuit graph, and the seven gates on it."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from qkern import dynamics as dyn
from qkern.gates import GateResult, KernelReport
from qkern.units import bose, thermal_ratio


@dataclass(frozen=True)
class Mode:
    """One mode.  A transmon is a ladder with anharmonicity alpha."""

    name: str
    omega: float
    levels: int
    alpha: float = 0.0
    EJ: float = 0.0
    EC: float = 0.0


@dataclass(frozen=True)
class Edge:
    """A linear coupling.  A negative rate is a coupling of opposite sign.

    A capacitive coupling and a flux coupling both give a two-mode exchange in
    this ladder model.  Only the sign differs, and the sign is what lets two
    paths cancel.
    """

    i: int
    j: int
    rate: float
    kind: str = "capacitive"


@dataclass
class CircuitGraph:
    name: str
    modes: list[Mode]
    edges: list[Edge]
    baths: list
    drive_mode: int = 0
    drive_amp: float = 0.0
    drive_omega: float = 0.0
    rwa: bool = True
    max_leakage: float = 1e-5
    convergence_tol: float = 1e-4
    meta: dict = field(default_factory=dict)

    @property
    def levels(self) -> list[int]:
        return [m.levels for m in self.modes]

    @property
    def dim(self) -> int:
        return int(np.prod(self.levels))

    def index_of(self, name: str) -> int:
        for i, mode in enumerate(self.modes):
            if mode.name == name:
                return i
        raise KeyError(name)


_OP_CACHE: dict = {}


def _lift(levels: tuple[int, ...], index: int, op: np.ndarray) -> np.ndarray:
    out = None
    for k, n in enumerate(levels):
        block = op if k == index else np.eye(n)
        out = block if out is None else np.kron(out, block)
    return out


def mode_ops(model: CircuitGraph, levels: list[int] | None = None) -> dict:
    """Lowering, raising and number operators for every mode, in the full space."""
    lv = tuple(levels if levels is not None else model.levels)
    key = lv
    if key in _OP_CACHE:
        return _OP_CACHE[key]
    ops = {}
    for i, n in enumerate(lv):
        a = _lift(lv, i, dyn.destroy(n))
        ops[f"a{i}"] = a
        ops[f"adag{i}"] = a.conj().T
        ops[f"n{i}"] = a.conj().T @ a
    ops["levels"] = lv
    ops["dim"] = int(np.prod(lv))
    _OP_CACHE[key] = ops
    return ops


def hamiltonian(model: CircuitGraph, levels: list[int] | None = None) -> np.ndarray:
    ops = mode_ops(model, levels)
    dim = ops["dim"]
    h = np.zeros((dim, dim), dtype=complex)
    for i, mode in enumerate(model.modes):
        n = ops[f"n{i}"]
        h = h + mode.omega * n + 0.5 * mode.alpha * (n @ n - n)
    for edge in model.edges:
        a, b = ops[f"a{edge.i}"], ops[f"a{edge.j}"]
        if edge.kind == "squeeze":
            term = a @ b + a.conj().T @ b.conj().T
        else:
            term = a.conj().T @ b + a @ b.conj().T
        h = h + edge.rate * term
    return h


def drive_hamiltonian(model: CircuitGraph,
                      levels: list[int] | None = None) -> np.ndarray:
    ops = mode_ops(model, levels)
    a = ops[f"a{model.drive_mode}"]
    return model.drive_amp * (a + a.conj().T)


def bath_rates(model: CircuitGraph) -> dict[int, float]:
    """Total emission rate that each mode feels from its thermal baths."""
    rates = {i: 0.0 for i in range(len(model.modes))}
    for bath in model.baths:
        if bath.kind != "thermal":
            continue
        if bath.mode not in [m.name for m in model.modes]:
            continue
        rates[model.index_of(bath.mode)] += float(bath.gamma_down)
    return rates


def jumps(model: CircuitGraph,
          levels: list[int] | None = None) -> list[tuple[str, np.ndarray, float]]:
    ops = mode_ops(model, levels)
    out = []
    for bath in model.baths:
        i = model.index_of(bath.mode)
        if bath.kind == "thermal":
            out.append((f"{bath.name}.down", ops[f"a{i}"], float(bath.gamma_down)))
            out.append((f"{bath.name}.up", ops[f"adag{i}"], float(bath.gamma_up)))
        else:
            out.append((bath.name, ops[f"n{i}"], float(bath.gamma_down)))
    return out


def liouvillian(model: CircuitGraph,
                levels: list[int] | None = None) -> np.ndarray:
    ops = mode_ops(model, levels)
    dim = ops["dim"]
    h = hamiltonian(model, levels)
    eye = np.eye(dim)
    sup = -1j * (np.kron(eye, h) - np.kron(h.T, eye))
    for _, op, rate in jumps(model, levels):
        if rate == 0.0:
            continue
        ldag_l = op.conj().T @ op
        sup = sup + rate * (np.kron(op.conj(), op)
                            - 0.5 * np.kron(eye, ldag_l)
                            - 0.5 * np.kron(ldag_l.T, eye))
    return sup


def steady_state(model: CircuitGraph,
                 levels: list[int] | None = None) -> np.ndarray:
    ops = mode_ops(model, levels)
    dim = ops["dim"]
    sup = liouvillian(model, levels)
    _, _, vh = np.linalg.svd(sup)
    rho = vh[-1].conj().reshape(dim, dim, order="F")
    rho = 0.5 * (rho + rho.conj().T)
    trace = np.trace(rho)
    return rho / trace if abs(trace) > 0 else rho


def mode_population(rho: np.ndarray, model: CircuitGraph, index: int,
                    levels: list[int] | None = None) -> float:
    ops = mode_ops(model, levels)
    return float(np.real(np.trace(ops[f"n{index}"] @ rho)))


def effective_hamiltonian(model: CircuitGraph,
                          levels: list[int] | None = None) -> np.ndarray:
    """H minus i/2 times the emission out of every lossy mode."""
    ops = mode_ops(model, levels)
    h = hamiltonian(model, levels).astype(complex)
    for i, rate in bath_rates(model).items():
        if rate:
            h = h - 0.5j * rate * ops[f"n{i}"]
    return h


def _bare(model: CircuitGraph, levels: list[int], excitations: dict[int, int]) -> int:
    """Flat index of a bare basis state, with the lowest mode as the fast index."""
    idx = 0
    for i, n in enumerate(levels):
        idx = idx * n + excitations.get(i, 0)
    return idx


def state_decay(model: CircuitGraph, excitations: dict[int, int],
                levels: list[int] | None = None) -> float:
    """Decay rate of a bare state, from the non-Hermitian Hamiltonian."""
    lv = levels if levels is not None else model.levels
    h = effective_hamiltonian(model, lv)
    values, vectors = np.linalg.eig(h)
    target = _bare(model, lv, excitations)
    overlap = np.abs(vectors[target, :]) ** 2
    best = int(np.argmax(overlap))
    return float(-2.0 * values[best].imag)


def decay_rate(model: CircuitGraph, index: int,
               levels: list[int] | None = None) -> float:
    """Decay rate of one excitation in mode index, from the non-Hermitian H."""
    return state_decay(model, {index: 1}, levels)


def _digits(k: int, levels: list[int]) -> list[int]:
    out = []
    for n in reversed(levels):
        out.append(k % n)
        k //= n
    return list(reversed(out))


def purcell_rate(model: CircuitGraph, qubit: int = 0) -> float:
    """Qubit decay through the readout chain only, with its own bath removed."""
    others = [b for b in model.baths if b.mode != model.modes[qubit].name]
    return decay_rate(replace(model, baths=others), qubit)


def _sector_energy(model: CircuitGraph, levels: list[int], n_total: int,
                   label: tuple[int, ...]) -> float:
    ops = mode_ops(model, levels)
    idx = [k for k in range(ops["dim"]) if sum(_digits(k, levels)) == n_total]
    sub = hamiltonian(model, levels)[np.ix_(idx, idx)]
    values, vectors = np.linalg.eigh(sub)
    target = _bare(model, levels, {i: v for i, v in enumerate(label) if v})
    row = idx.index(target)
    best = int(np.argmax(np.abs(vectors[row, :]) ** 2))
    return float(values[best])


def dispersive_shift(model: CircuitGraph, q: int = 0, r: int = 1,
                     levels: list[int] | None = None,
                     extra: int = 1) -> float:
    """Qubit transition shift per photon in mode r, from the exact spectrum.

    The sector sum runs over the states of a two photon manifold, so the
    spectrum is taken on a widened truncation.  A two level readout would drop
    the cavity's own second level and miss half the shift.
    """
    lv = levels if levels is not None else [n + extra for n in model.levels]
    ones = [0] * len(lv)
    qe = list(ones)
    qe[q] = 1
    re = list(ones)
    re[r] = 1
    both = list(ones)
    both[q] = 1
    both[r] = 1
    e00 = _sector_energy(model, lv, 0, tuple(ones))
    e10 = _sector_energy(model, lv, 1, tuple(qe))
    e01 = _sector_energy(model, lv, 1, tuple(re))
    e11 = _sector_energy(model, lv, 2, tuple(both))
    return (e11 - e01) - (e10 - e00)


def ladder_mean(mode: Mode, temperature: float) -> float:
    kt = (1.380649e-23 / 1.054571817e-34) * temperature
    weights = []
    for n in range(mode.levels):
        energy = n * mode.omega + 0.5 * mode.alpha * n * (n - 1)
        weights.append(math.exp(-energy / kt) if kt > 0 else 0.0)
    total = sum(weights) or 1.0
    return sum(n * w for n, w in zip(range(mode.levels), weights)) / total


def _z3_outside(value: float, low: float, high: float, margin: float) -> str | None:
    high_eff = high * (1.0 - margin) if high > 0 else high - margin
    if value > high_eff or value <= low:
        return (f"{value:.6e} is outside the declared window "
                f"[{low:.6e}, {high_eff:.6e}]")
    return None


def gate0(model: CircuitGraph) -> GateResult:
    issues = []
    if not model.name.strip():
        issues.append("the model has no name")
    if len(model.modes) < 2:
        issues.append("a device needs at least two modes")
    if any(m.levels < 2 for m in model.modes):
        issues.append("every mode must keep at least two levels")
    if not model.baths:
        issues.append("no bath, so the device is not open")
    if any(m.omega <= 0.0 for m in model.modes):
        issues.append("every mode frequency must be positive")
    freqs = [m.omega for m in model.modes]
    if len(set(freqs)) != len(freqs):
        issues.append("two modes sit at the same frequency")
    if not model.edges:
        issues.append("no coupling, so the graph is empty")
    seen = {0}
    for _ in range(len(model.modes)):
        for edge in model.edges:
            if edge.i in seen:
                seen.add(edge.j)
            if edge.j in seen:
                seen.add(edge.i)
    if len(seen) != len(model.modes):
        issues.append("the coupling graph is not connected")
    if not np.isfinite(model.drive_amp):
        issues.append("the drive amplitude is not a number")
    message = "all declarations present" if not issues else issues[0]
    return GateResult("gate0", "fail" if issues else "pass", message,
                      {"issues": issues})


def gate1(model: CircuitGraph) -> GateResult:
    issues = []
    for mode in model.modes:
        if not np.isfinite(mode.omega) or mode.omega <= 0.0:
            issues.append(f"{mode.name}: frequency must be finite and positive")
        if not np.isfinite(mode.alpha) or abs(mode.alpha) >= 0.5 * abs(mode.omega):
            issues.append(f"{mode.name}: anharmonicity must be well below the frequency")
        if int(mode.levels) != mode.levels or mode.levels < 2:
            issues.append(f"{mode.name}: levels must be an integer of at least 2")
    for edge in model.edges:
        if not np.isfinite(edge.rate):
            issues.append(f"edge {edge.i}-{edge.j}: coupling is not a number")
    for bath in model.baths:
        if not (0.001 <= bath.temperature <= 400.0):
            issues.append(f"{bath.name}: temperature is outside the 1 mK to 400 K window")
        if not np.isfinite(bath.gamma_down) or not np.isfinite(bath.gamma_up):
            issues.append(f"{bath.name}: a rate is not a number")
    message = "units and ranges are consistent" if not issues else issues[0]
    return GateResult("gate1", "fail" if issues else "pass", message,
                      {"issues": issues})


def gate2(model: CircuitGraph) -> GateResult:
    issues = []
    h = hamiltonian(model)
    scale = max(float(np.max(np.abs(h))), 1e-300)
    anti = float(np.max(np.abs(h - h.conj().T))) / scale
    if anti > 1e-12:
        issues.append(f"the Hamiltonian is not Hermitian, {anti:.2e}")
    rates = [rate for _, _, rate in jumps(model)]
    if rates:
        worst = min(rates)
        if worst < -1e-12 * max(1.0, max(abs(r) for r in rates)):
            issues.append(f"a bath rate is negative, {worst:.3e}, so the "
                          "Kossakowski matrix is not positive semidefinite")
    sup = liouvillian(model)
    ops = mode_ops(model)
    dim = ops["dim"]
    scale = float(np.max(np.abs(sup))) or 1.0
    rng = np.random.default_rng(11)
    worst_tp = 0.0
    for _ in range(3):
        mat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = mat @ mat.conj().T
        rho = rho / np.trace(rho)
        rate = (sup @ rho.reshape(-1, order="F")).reshape(dim, dim, order="F")
        worst_tp = max(worst_tp, abs(np.trace(rate)) / scale)
    if worst_tp > 1e-10:
        issues.append(f"the generator does not preserve the trace, residual {worst_tp:.2e}")
    message = "the generator is completely positive and trace preserving"
    if issues:
        message = issues[0]
    return GateResult("gate2", "fail" if issues else "pass", message,
                      {"issues": issues, "anti_hermitian": anti})


def gate3(model: CircuitGraph) -> GateResult:
    issues = []
    for bath in model.baths:
        if bath.kind != "thermal":
            continue
        expected = thermal_ratio(bath.omega, bath.temperature)
        mode_omega = model.modes[model.index_of(bath.mode)].omega
        if abs(bath.omega - mode_omega) > 1e-6 * mode_omega:
            issues.append(f"{bath.name}: the bath frequency is not the mode frequency")
            continue
        if bath.gamma_down <= 0.0:
            issues.append(f"{bath.name}: the decay rate must be positive")
        elif expected == 0.0:
            if bath.gamma_up != 0.0:
                issues.append(f"{bath.name}: the up rate must vanish at this temperature")
        elif bath.gamma_up <= 0.0:
            issues.append(f"{bath.name}: a zero up rate means a temperature below zero")
        else:
            ratio = bath.gamma_up / bath.gamma_down
            if abs(ratio / expected - 1.0) > 1e-9:
                issues.append(
                    f"{bath.name}: the up and down rates give {ratio:.6e} but "
                    f"exp(-omega/kT) is {expected:.6e}")

    probe = replace(model, edges=[Edge(e.i, e.j, 0.0, e.kind) for e in model.edges],
                    drive_amp=0.0)
    rho = steady_state(probe)
    for i, mode in enumerate(model.modes):
        temperature = 0.0
        for bath in model.baths:
            if bath.mode == mode.name and bath.kind == "thermal":
                temperature = bath.temperature
        expected = ladder_mean(mode, temperature) if temperature > 0 else 0.0
        measured = mode_population(rho, probe, i)
        if abs(measured - expected) > max(1e-8, 1e-6 * abs(expected)):
            issues.append(f"{mode.name}: the steady state holds {measured:.6e} "
                          f"excitations, not the thermal {expected:.6e}")
    message = "the baths obey the fluctuation dissipation relation"
    if issues:
        message = issues[0]
    return GateResult("gate3", "fail" if issues else "pass", message,
                      {"issues": issues})


def gate4(model: CircuitGraph) -> GateResult:
    issues = []
    for edge in model.edges:
        a, b = model.modes[edge.i], model.modes[edge.j]
        g = abs(edge.rate)
        if g == 0.0:
            continue
        problem = _z3_outside(g / a.omega, 0.0, 0.05, 1e-3)
        if problem:
            issues.append(f"edge {a.name}-{b.name}: g/omega {problem}")
        delta = abs(a.omega - b.omega)
        problem = _z3_outside(g / delta, 0.0, 0.1, 1e-3)
        if problem:
            issues.append(f"edge {a.name}-{b.name}: g/delta {problem}")
    for i, rate in bath_rates(model).items():
        if rate <= 0.0:
            continue
        problem = _z3_outside(rate / model.modes[i].omega, 0.0, 0.01, 1e-3)
        if problem:
            issues.append(f"{model.modes[i].name}: the bath rate over the mode "
                          f"frequency {problem}")
    message = "every declared approximation holds at the stated parameters"
    if issues:
        message = issues[0]
    return GateResult("gate4", "fail" if issues else "pass", message,
                      {"issues": issues})


def gate5(model: CircuitGraph, deep: bool = False) -> GateResult:
    issues = []
    base = dispersive_shift(model, extra=1)
    wide = dispersive_shift(model, extra=2)
    tol = model.convergence_tol * max(abs(base), 1.0)
    if abs(wide - base) > tol:
        issues.append(f"the dispersive shift moves by {wide - base:.3e} rad/s "
                      "when every mode keeps one more level")
    rho = steady_state(model)
    trace = float(np.real(np.trace(rho)))
    if abs(trace - 1.0) > 1e-8:
        issues.append(f"the trace is {trace:.12f}")
    eig = float(np.min(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))))
    if eig < -1e-9:
        issues.append(f"the state is not positive semidefinite, {eig:.3e}")
    ops = mode_ops(model)
    for i, mode in enumerate(model.modes):
        diag = np.real(np.diag(rho)).reshape(model.levels)
        leakage = float(diag.take(-1, axis=i).sum())
        if leakage > max(model.max_leakage, 1e-4):
            issues.append(f"{mode.name}: population in the top level {leakage:.3e} "
                          "is too large, so the truncation is too small")
    message = "the truncation converged and the state stays physical"
    if issues:
        message = issues[0]
    return GateResult("gate5", "fail" if issues else "pass", message,
                      {"issues": issues, "shift_base": base, "shift_wide": wide})


def gate6(model: CircuitGraph, q: int = 0, r: int = 1) -> GateResult:
    issues = []
    chi = dispersive_shift(model, q, r)
    kappa_r = decay_rate(model, r)
    purcell = purcell_rate(model, q)
    t1 = 1.0 / bath_rates(model)[q] if bath_rates(model)[q] > 0 else float("inf")
    temperature = 0.0
    for bath in model.baths:
        if bath.mode == model.modes[r].name and bath.kind == "thermal":
            temperature = bath.temperature
    photons = bose(model.modes[r].omega, temperature)
    if kappa_r <= 0.0:
        issues.append("the readout mode does not decay, so it cannot be read")
    elif not abs(chi) >= 2.0 * kappa_r:
        issues.append(f"the dispersive shift {abs(chi):.3e} rad/s is below two "
                      f"linewidths {2.0 * kappa_r:.3e}")
    if not (1.0 / purcell if purcell > 0 else float("inf")) >= 5.0 * t1:
        issues.append(f"the qubit lifetime {1.0 / purcell * 1e6:.2f} us is below five "
                      f"times T1 {t1 * 1e6:.2f} us, so the readout loads the qubit")
    if photons > 0.01:
        issues.append(f"the readout holds {photons:.3e} thermal photons")
    message = "the readout is resolvable, Purcell safe and cold"
    if issues:
        message = issues[0]
    return GateResult("gate6", "fail" if issues else "pass", message,
                      {"issues": issues, "chi": chi, "kappa_readout": kappa_r,
                       "purcell_rate": purcell, "purcell_t1": 1.0 / purcell
                       if purcell > 0 else float("inf")})


GATES = [("gate0", gate0), ("gate1", gate1), ("gate2", gate2),
         ("gate3", gate3), ("gate4", gate4), ("gate5", gate5), ("gate6", gate6)]


def run_kernel(model: CircuitGraph, stop_at_first: bool = False) -> KernelReport:
    results = []
    for name, fn in GATES:
        try:
            result = fn(model)
        except Exception as exc:
            result = GateResult(name, "fail", f"{type(exc).__name__}: {exc}")
        results.append(result)
        if stop_at_first and result.status != "pass":
            break
    return KernelReport(model.name, results)
