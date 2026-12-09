"""One anchored circuit QED benchmark for the qkern gates."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from qkern import dynamics as dyn
from qkern.gates import choi_min_eigenvalue, ladder_population, run_kernel
from qkern.ir import make_transmon
from qkern.units import thermal_omega, to_ghz, to_mhz


def dispersive_shift_numeric(model) -> float:
    """Exact shift from the joint spectrum, inside fixed excitation sectors.

    The RWA coupling conserves n_qubit + n_photon, so each sector is a small
    matrix and every state keeps a bare label with overlap close to one.
    """
    levels_q = model.levels_q
    levels_r = max(model.levels_r, 3)
    h = dyn.hamiltonian(model, levels_q, levels_r)

    def energy(n_total: int, target: int) -> float:
        idx = [i * levels_r + j for i in range(levels_q)
               for j in range(levels_r) if i + j == n_total]
        sub = h[np.ix_(idx, idx)]
        values, vectors = np.linalg.eigh(sub)
        row = idx.index(target)
        best = int(np.argmax(np.abs(vectors[row, :]) ** 2))
        return float(values[best])

    e00 = energy(0, 0 * levels_r + 0)
    e10 = energy(1, 1 * levels_r + 0)
    e01 = energy(1, 0 * levels_r + 1)
    e11 = energy(2, 1 * levels_r + 1)
    return (e11 - e01) - (e10 - e00)


def relaxation_time(model, t_final: float = 60e-6, dt: float = 1e-8) -> float:
    """Run the bare qubit and fit the excited population decay."""
    qubit_only = replace(model, drive_amp=0.0, g=0.0, levels_r=2)
    dim = qubit_only.levels_q * qubit_only.levels_r
    rho0 = np.zeros((dim, dim), dtype=complex)
    # bare index is n_qubit * levels_r + n_photon, so |1,0> sits at levels_r
    rho0[qubit_only.levels_r, qubit_only.levels_r] = 1.0
    rho = dyn.integrate(qubit_only, t_final=t_final, dt=dt, rho0=rho0)
    p_end = dyn.excited_population(rho, qubit_only)
    _, p_ground = ladder_population(model)
    thermal = 1.0 - p_ground
    gamma = -np.log(max((p_end - thermal) / (1.0 - thermal), 1e-300)) / t_final
    return float(1.0 / gamma)


def main() -> int:
    device = make_transmon(name="transmon_readout")
    report = run_kernel(device, stop_at_first=False)

    chi_num = dispersive_shift_numeric(device)
    chi_analytic = device.chi
    chi_error = abs(chi_num - chi_analytic) / abs(chi_analytic)

    t1_measured = relaxation_time(device)
    t1_declared = device.t1
    t1_error = abs(t1_measured - t1_declared) / t1_declared

    probe = replace(device, drive_amp=0.0, g=0.0)
    rho_bare = dyn.steady_state(probe)
    p_bare = dyn.excited_population(rho_bare, probe)
    n_bare = dyn.resonator_occupation(rho_bare, probe)
    p_exact, _ = ladder_population(device)
    from qkern.gates import truncated_bose
    n_exact = truncated_bose(device)

    rho_full = dyn.steady_state(replace(device, drive_amp=0.0))
    p_full = dyn.excited_population(rho_full, device)

    choi = choi_min_eigenvalue(device, epsilon=1e-8)
    trace = float(np.real(np.trace(dyn.steady_state(probe))))
    kt = thermal_omega(device.t_qubit)

    lines = []
    lines.append("qkern benchmark, one transmon with a readout resonator")
    lines.append("=" * 78)
    lines.append(f"qubit {to_ghz(device.omega_q):.3f} GHz, anharmonicity "
                 f"{to_mhz(device.alpha):.1f} MHz")
    lines.append(f"resonator {to_ghz(device.omega_r):.3f} GHz, linewidth "
                 f"{to_mhz(device.kappa):.2f} MHz")
    lines.append(f"coupling {to_mhz(device.g):.1f} MHz, detuning "
                 f"{to_mhz(device.delta):.1f} MHz")
    lines.append(f"baths at {device.t_qubit * 1e3:.0f} mK, T1 "
                 f"{device.t1 * 1e6:.1f} us")
    lines.append("")
    lines.append(f"gate verdict: {'pass' if report.passed else 'fail'}")
    for result in report.results:
        lines.append(f"  {result.gate}: {result.status} - {result.message[:60]}")
    lines.append("")
    lines.append("dispersive shift")
    lines.append(f"  numeric  {to_mhz(chi_num):+.4f} MHz")
    lines.append(f"  formula  {to_mhz(chi_analytic):+.4f} MHz")
    lines.append(f"  relative difference {chi_error:.2e}")
    lines.append("  the formula is second order, so this gap is its own error")
    lines.append("")
    lines.append("relaxation")
    lines.append(f"  measured {t1_measured * 1e6:.3f} us")
    lines.append(f"  declared {t1_declared * 1e6:.3f} us")
    lines.append(f"  relative difference {t1_error:.2e}")
    lines.append("")
    lines.append("thermal state")
    lines.append(f"  qubit, bare probe     {p_bare:.6e}")
    lines.append(f"  qubit, exact ladder   {p_exact:.6e}")
    lines.append(f"  qubit, coupled device {p_full:.6e}")
    lines.append(f"  resonator, probe      {n_bare:.6e}")
    lines.append(f"  resonator, truncated  {n_exact:.6e}")
    lines.append(f"  k_B T / h             {kt / (2 * np.pi * 1e9):.3f} GHz")
    lines.append("")
    lines.append("complete positivity")
    lines.append(f"  Choi minimum eigenvalue after 10 ns {choi:+.3e}")
    lines.append(f"  trace of the steady state {trace:.15f}")
    lines.append("")

    payload = {
        "returns_plus_rate": True,
        "gate_verdict": "pass" if report.passed else "fail",
        "chi_numeric_mhz": to_mhz(chi_num),
        "chi_formula_mhz": to_mhz(chi_analytic),
        "chi_relative_error": chi_error,
        "t1_measured_s": t1_measured,
        "t1_declared_s": t1_declared,
        "t1_relative_error": t1_error,
        "qubit_population_probe": p_bare,
        "qubit_population_ladder": p_exact,
        "qubit_population_coupled": p_full,
        "resonator_population_probe": n_bare,
        "resonator_population_truncated": n_exact,
        "choi_min_eigenvalue": choi,
        "steady_state_trace": trace,
        "gates": [{"gate": r.gate, "status": r.status, "message": r.message}
                  for r in report.results],
    }
    print("\n".join(lines))
    path = Path(__file__).with_name("benchmark_log.json")
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {path}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
