"""The seven gates of qkern."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import z3

from qkern import dynamics as dyn
from qkern.ir import QModel, boltzmann_excited
from qkern.units import thermal_omega, thermal_ratio


@dataclass
class GateResult:
    gate: str
    status: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class KernelReport:
    model: str
    results: list[GateResult]

    @property
    def first_failure(self) -> str | None:
        for result in self.results:
            if result.status != "pass":
                return result.gate
        return None

    @property
    def passed(self) -> bool:
        return self.first_failure is None


def _finite(value: float) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def gate0_declaration(model: QModel) -> GateResult:
    checks: list[dict[str, Any]] = []

    def add(name: str, ok: bool, message: str) -> None:
        checks.append({"check": name, "ok": bool(ok), "message": message})

    add("name", bool(model.name.strip()), "model has a name")
    add("levels", model.levels_q >= 2 and model.levels_r >= 2,
        "both subsystems keep at least two levels")
    add("temperature", all(b.temperature > 0.0 for b in model.baths)
        and len(model.baths) > 0,
        "at least one bath and every bath above absolute zero")
    add("bath_kind", any(b.kind == "thermal" for b in model.baths),
        "at least one thermal bath drives the device")
    add("frequencies", model.omega_q > 0.0 and model.omega_r > 0.0,
        "both mode frequencies are positive")
    add("detuning", model.omega_q != model.omega_r,
        "qubit and resonator frequencies are distinct")
    add("drive", _finite(model.drive_amp) and _finite(model.drive_omega),
        "drive amplitude and frequency are finite")
    add("transmon", model.EJ > 0.0 and model.EC > 0.0,
        "EJ and EC are positive")
    add("regime", len(model.regime.ratios) > 0,
        "regime has at least one declared ratio")

    h = dyn.hamiltonian(model)
    add("hamiltonian", float(np.max(np.abs(h))) > 0.0,
        "the Hamiltonian has a non-zero term")

    failures = [c for c in checks if not c["ok"]]
    message = "all declarations present" if not failures else failures[0]["message"]
    return GateResult("gate0", "fail" if failures else "pass", message,
                      {"checks": checks})


def gate1_units(model: QModel) -> GateResult:
    issues: list[str] = []
    if not _finite(model.omega_q) or model.omega_q <= 0.0:
        issues.append(f"omega_q must be finite and positive, got {model.omega_q}")
    if not _finite(model.omega_r) or model.omega_r <= 0.0:
        issues.append(f"omega_r must be finite and positive, got {model.omega_r}")
    if not _finite(model.g) or model.g < 0.0:
        issues.append(f"g must be finite and non-negative, got {model.g}")
    if not _finite(model.kappa) or model.kappa < 0.0:
        issues.append(f"kappa must be finite and non-negative, got {model.kappa}")
    if not _finite(model.alpha) or abs(model.alpha) >= 0.5 * abs(model.omega_q):
        issues.append(
            f"anharmonicity {model.alpha:.3e} must be finite and well below omega_q")
    for levels, name in ((model.levels_q, "levels_q"), (model.levels_r, "levels_r")):
        if int(levels) != levels or levels < 2:
            issues.append(f"{name} must be an integer of at least 2, got {levels}")
    for bath in model.baths:
        if not (0.001 <= bath.temperature <= 400.0):
            issues.append(
                f"{bath.name}: temperature {bath.temperature} K is outside "
                "the 1 mK to 400 K window")
        if not _finite(bath.gamma_down) or not _finite(bath.gamma_up):
            issues.append(f"{bath.name}: bath rate is not finite")
        if bath.kind == "thermal" and bath.omega <= 0.0:
            issues.append(f"{bath.name}: a thermal bath needs a positive frequency")
    for ratio in model.regime.ratios:
        if not (_finite(ratio.value) and _finite(ratio.low) and _finite(ratio.high)):
            issues.append(f"{ratio.name}: regime ratio is not finite")
    message = "units and ranges are consistent" if not issues else issues[0]
    return GateResult("gate1", "fail" if issues else "pass", message,
                      {"issues": issues})


def kossakowski_matrix(model: QModel) -> np.ndarray:
    rates = [op_rate for _, _, op_rate in dyn.jumps(model)]
    return np.diag(np.asarray(rates, dtype=float))


def choi_min_eigenvalue(model: QModel, epsilon: float | None = None) -> float:
    sup = dyn.liouvillian(model)
    dim = int(round(math.sqrt(sup.shape[0])))
    eps = (1e-2 / model.omega_q) if epsilon is None else epsilon
    channel = dyn.expm(sup * eps)
    choi = np.zeros((dim * dim, dim * dim), dtype=complex)
    for i in range(dim):
        for j in range(dim):
            basis = np.zeros((dim, dim), dtype=complex)
            basis[i, j] = 1.0
            moved = channel @ basis.reshape(-1, order="F")
            choi += np.kron(basis, moved.reshape(dim, dim, order="F"))
    return float(np.min(np.linalg.eigvalsh(0.5 * (choi + choi.conj().T))))


def gate2_cptp(model: QModel) -> GateResult:
    issues: list[str] = []
    h = dyn.hamiltonian(model)
    scale = max(float(np.max(np.abs(h))), 1e-300)
    anti = float(np.max(np.abs(h - h.conj().T))) / scale
    if anti > 1e-12:
        issues.append(
            f"Hamiltonian is not Hermitian, relative anti-Hermitian part {anti:.2e}")
    if model.nonhermitian != 0.0:
        issues.append(
            f"Hamiltonian carries a declared non-Hermitian term "
            f"{model.nonhermitian:.3e}")

    b = kossakowski_matrix(model)
    if b.size:
        worst = float(np.min(np.linalg.eigvalsh(b)))
        if worst < -1e-12 * max(1.0, float(np.max(np.abs(b)))):
            issues.append(
                f"Kossakowski matrix is not positive semidefinite, "
                f"smallest eigenvalue {worst:.3e}")

    tp = dyn.trace_preservation_residual(model)
    if tp > 1e-12:
        issues.append(f"dissipator does not preserve the trace, residual {tp:.2e}")

    choi = choi_min_eigenvalue(model)
    if choi < -1e-10:
        issues.append(f"small time map is not completely positive, "
                      f"Choi eigenvalue {choi:.3e}")

    message = "the generator is completely positive and trace preserving"
    details = {"anti_hermitian": anti, "trace_residual": tp,
               "choi_min_eigenvalue": choi}
    if issues:
        message = issues[0]
        details["issues"] = issues
    return GateResult("gate2", "fail" if issues else "pass", message, details)


def ladder_population(model: QModel) -> tuple[float, float]:
    """Exact cascade steady state populations for the truncated ladder."""
    kt = thermal_omega(model.t_qubit)
    weights = []
    energies = []
    for n in range(model.levels_q):
        energy = n * model.omega_q + 0.5 * model.alpha * n * (n - 1)
        energies.append(energy)
        weights.append(math.exp(-energy / kt) if kt > 0 else 0.0)
    total = sum(weights) or 1.0
    probs = [w / total for w in weights]
    mean = sum(n * p for n, p in enumerate(probs))
    return mean, probs[0] if probs else 1.0


def truncated_bose(model: QModel) -> float:
    kt = thermal_omega(model.t_res)
    weights = [math.exp(-n * model.omega_r / kt) for n in range(model.levels_r)]
    total = sum(weights) or 1.0
    return sum(n * w for n, w in enumerate(weights)) / total


def gate3_fdt(model: QModel) -> GateResult:
    issues: list[str] = []
    details: dict[str, Any] = {"baths": []}
    for bath in model.baths:
        if bath.kind != "thermal":
            continue
        expected = thermal_ratio(bath.omega, bath.temperature)
        entry = {
            "name": bath.name,
            "mode": bath.mode,
            "omega": bath.omega,
            "temperature": bath.temperature,
            "gamma_down": bath.gamma_down,
            "gamma_up": bath.gamma_up,
            "expected_ratio": expected,
        }
        if bath.temperature <= 0.0:
            issues.append(f"{bath.name}: temperature must be positive")
        elif bath.gamma_down <= 0.0:
            issues.append(f"{bath.name}: decay rate must be positive")
        elif expected == 0.0:
            if bath.gamma_up != 0.0:
                issues.append(f"{bath.name}: up rate must vanish at zero temperature")
        else:
            ratio = bath.gamma_up / bath.gamma_down
            if bath.gamma_up <= 0.0:
                issues.append(
                    f"{bath.name}: up rate is zero, so the bath claims a "
                    "temperature below absolute zero")
            elif abs(ratio / expected - 1.0) > 1e-9:
                issues.append(
                    f"{bath.name}: up and down rates give ratio {ratio:.6e} "
                    f"but exp(-omega/kT) is {expected:.6e}, so the bath "
                    f"temperature {bath.temperature} K is inconsistent")
        details["baths"].append(entry)

    # The thermal test runs with the coupling and the drive off, so the
    # comparison sees the baths only.  A coupled device holds extra virtual
    # excitations, which is physics, not a bath error.
    probe = replace(model, drive_amp=0.0, g=0.0)
    rho = dyn.steady_state(probe)
    measured_q = dyn.excited_population(rho, model)
    measured_r = dyn.resonator_occupation(rho, model)
    exact_q, _ = ladder_population(model)
    exact_r = truncated_bose(model)
    details["qubit_population"] = measured_q
    details["qubit_expected"] = exact_q
    details["resonator_population"] = measured_r
    details["resonator_expected"] = exact_r

    tol = max(1e-9, 1e-6 * abs(exact_q))
    if abs(measured_q - exact_q) > max(tol, 1e-8):
        issues.append(
            f"steady state qubit population {measured_q:.6e} does not match "
            f"the Boltzmann value {exact_q:.6e} at {model.t_qubit} K")
    if abs(measured_r - exact_r) > max(1e-8, 1e-6 * abs(exact_r)):
        issues.append(
            f"steady state resonator population {measured_r:.6e} does not match "
            f"the thermal value {exact_r:.6e} at {model.t_res} K")
    if measured_q > 0.5:
        issues.append(
            f"steady state population inversion, qubit population {measured_q:.3f}")

    message = "baths obey the quantum fluctuation dissipation relation"
    if issues:
        message = issues[0]
        details["issues"] = issues
    return GateResult("gate3", "fail" if issues else "pass", message, details)


def _z3_check(ratio, margin: float = 1e-3) -> str | None:
    value = ratio.value
    low = ratio.low
    high = ratio.high
    high_eff = high * (1.0 - margin) if high > 0 else high - margin
    low_eff = low
    if low_eff > high_eff:
        return (f"{ratio.name}: the declared regime is empty, low {low} "
                f"is above the tightened high {high_eff:.6e}")
    r = z3.Real("r")
    solver = z3.Solver()
    solver.add(r == z3.RealVal(repr(float(value))))
    top = z3.RealVal(repr(float(high_eff)))
    bottom = z3.RealVal(repr(float(low_eff)))
    too_high = r >= top if ratio.high_strict else r > top
    too_low = r <= bottom if ratio.low_strict else r < bottom
    solver.add(z3.Or(too_high, too_low))
    if solver.check() == z3.sat:
        return (f"{ratio.name} is {value:.6e} but the declared window is "
                f"[{low:.6e}, {high_eff:.6e}]")
    return None


def gate4_regime(model: QModel) -> GateResult:
    issues: list[str] = []
    checked = []
    for ratio in model.regime.ratios:
        if ratio.name == "r_rwa" and not model.rwa:
            checked.append({"name": ratio.name, "skipped": "RWA not declared"})
            continue
        if ratio.name == "r_dispersive" and not model.dispersive:
            checked.append({"name": ratio.name, "skipped": "dispersive not declared"})
            continue
        problem = _z3_check(ratio, model.regime.margin)
        checked.append({"name": ratio.name, "value": ratio.value,
                        "low": ratio.low, "high": ratio.high,
                        "problem": problem})
        if problem:
            issues.append(problem)
    message = "every declared approximation holds at the stated parameters"
    if issues:
        message = issues[0]
    return GateResult("gate4", "fail" if issues else "pass", message,
                      {"ratios": checked})


def gate5_truncation(model: QModel) -> GateResult:
    issues: list[str] = []
    rho = dyn.integrate(model)
    trace = float(np.real(np.trace(rho)))
    eig = float(np.min(np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))))
    top_q, top_r = dyn.top_level_populations(rho, model)
    details = {"trace": trace, "min_eigenvalue": eig,
               "top_qubit_population": top_q,
               "top_resonator_population": top_r}
    if abs(trace - 1.0) > 1e-8:
        issues.append(f"Trace rho = {trace:.12f}, not 1")
    if eig < -1e-9:
        issues.append(f"rho is not positive semidefinite, smallest eigenvalue {eig:.3e}")
    if top_q > model.max_leakage:
        issues.append(
            f"qubit leakage into the top level {top_q:.3e} exceeds "
            f"{model.max_leakage:.1e}, so the truncation is too small")
    if top_r > max(model.max_leakage, 1e-4):
        issues.append(
            f"resonator leakage into the top level {top_r:.3e} is too large")

    wide = dyn.truncated(model)
    rho2 = dyn.integrate(wide)
    wide_q = dyn.excited_population(rho2, wide)
    wide_r = dyn.resonator_occupation(rho2, wide)
    base_q = dyn.excited_population(rho, model)
    base_r = dyn.resonator_occupation(rho, model)
    details["qubit_shift"] = wide_q - base_q
    details["resonator_shift"] = wide_r - base_r
    tol = model.convergence_tol * max(1.0, abs(base_q))
    if abs(wide_q - base_q) > max(tol, 1e-6):
        issues.append(
            f"qubit population moves by {wide_q - base_q:.3e} when the "
            "truncation grows, so the level count has not converged")
    if abs(wide_r - base_r) > max(model.convergence_tol * max(1.0, abs(base_r)), 1e-6):
        issues.append(
            f"resonator population moves by {wide_r - base_r:.3e} when the "
            "truncation grows, so the level count has not converged")

    message = "truncation converged and the state stays physical"
    if issues:
        message = issues[0]
        details["issues"] = issues
    return GateResult("gate5", "fail" if issues else "pass", message, details)


def gate6_readout(model: QModel) -> GateResult:
    issues: list[str] = []
    chi = model.chi
    kappa = model.kappa
    purcell = model.purcell_t1
    t1 = model.t1
    n_thermal = model.n_thermal_resonator
    details = {"chi": chi, "kappa": kappa, "purcell_t1": purcell, "t1": t1,
               "thermal_photons": n_thermal}
    if kappa <= 0.0:
        issues.append("resonator linewidth is zero, so the mode cannot be read out")
    elif not abs(chi) >= 2.0 * kappa:
        issues.append(
            f"dispersive shift {abs(chi):.3e} rad/s is below two linewidths "
            f"{2.0 * kappa:.3e}, so the state is not resolvable")
    if not purcell >= 5.0 * t1:
        issues.append(
            f"Purcell lifetime {purcell:.3e} s is below five times T1 "
            f"{t1:.3e} s, so the readout loads the qubit")
    if n_thermal > 0.01:
        issues.append(
            f"thermal photon number {n_thermal:.3e} at {model.t_res} K exceeds "
            "0.01, so the readout is not cold")
    message = "readout is resolvable, Purcell safe and cold"
    if issues:
        message = issues[0]
        details["issues"] = issues
    return GateResult("gate6", "fail" if issues else "pass", message, details)


GATES = [
    ("gate0", gate0_declaration),
    ("gate1", gate1_units),
    ("gate2", gate2_cptp),
    ("gate3", gate3_fdt),
    ("gate4", gate4_regime),
    ("gate5", gate5_truncation),
    ("gate6", gate6_readout),
]


def run_kernel(model: QModel, stop_at_first: bool = False) -> KernelReport:
    results: list[GateResult] = []
    for name, fn in GATES:
        try:
            result = fn(model)
        except Exception as exc:  # a broken model must not crash the referee
            result = GateResult(name, "fail", f"{type(exc).__name__}: {exc}")
        results.append(result)
        if stop_at_first and result.status != "pass":
            break
    return KernelReport(model.name, results)
