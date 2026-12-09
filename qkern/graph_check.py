"""Check the graph engine against the two-mode engine on the same device."""
from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np

from qkern import dynamics as dyn
from qkern.benchmark import dispersive_shift_numeric
from qkern.graph import (CircuitGraph, Edge, Mode, decay_rate, dispersive_shift,
                         gate6, hamiltonian, mode_population, run_kernel,
                         steady_state)
from qkern.ir import Bath, make_transmon
from qkern.units import bose, thermal_ratio, to_mhz


def from_transmon(device) -> CircuitGraph:
    """The same device as a two mode graph."""
    modes = [
        Mode("q", device.omega_q, device.levels_q, device.alpha, device.EJ, device.EC),
        Mode("r", device.omega_r, device.levels_r, 0.0),
    ]
    baths = []
    for bath in device.baths:
        name = "q" if bath.mode == "q" else "r"
        baths.append(bath)
        baths[-1] = replace(bath, mode=name)
    return CircuitGraph(name=device.name, modes=modes,
                        edges=[Edge(0, 1, device.g)], baths=baths,
                        drive_mode=0, drive_amp=device.drive_amp,
                        drive_omega=device.drive_omega)


def main() -> int:
    device = make_transmon(name="cross_check")
    graph = from_transmon(device)

    chi_old = dispersive_shift_numeric(device)
    chi_graph = dispersive_shift(graph)
    purcell_formula = 1.0 / device.purcell_t1
    only_r = replace(graph, baths=[b for b in graph.baths if b.mode == "r"])
    purcell_graph = decay_rate(only_r, 0)
    only_q = replace(graph, baths=[b for b in graph.baths if b.mode == "q"])
    t1_graph = decay_rate(only_q, 0)

    probe_old = replace(device, drive_amp=0.0, g=0.0)
    rho_old = dyn.steady_state(probe_old)
    p_old = dyn.excited_population(rho_old, probe_old)

    probe_graph = replace(graph, drive_amp=0.0,
                          edges=[Edge(0, 1, 0.0)])
    rho_graph = steady_state(probe_graph)
    p_graph = mode_population(rho_graph, probe_graph, 0)

    # The two formulas are second order, so they carry their own percent level
    # error.  The exact spectrum and the thermal state must agree to machine
    # precision.
    rows = [
        ("dispersive shift", to_mhz(chi_old), to_mhz(chi_graph), 1e-9),
        ("Purcell rate against the formula", purcell_formula, purcell_graph, 2e-2),
        ("qubit decay against 1/T1", 1.0 / device.t1, t1_graph, 1e-2),
        ("thermal qubit population", p_old, p_graph, 1e-9),
    ]
    bad = 0
    print(f"{'quantity':<34}{'two mode':>16}{'graph':>16}{'rel diff':>12}")
    for name, a, b, tol in rows:
        rel = abs(a - b) / max(abs(a), 1e-300)
        ok = rel < tol
        bad += 0 if ok else 1
        print(f"{name:<34}{a:>16.6e}{b:>16.6e}{rel:>12.2e}"
              f"{'' if ok else '  MISMATCH'}")

    report = run_kernel(graph, stop_at_first=False)
    print(f"\ngate verdict for the same device: {report.first_failure or 'pass'}")
    for result in report.results:
        print(f"  {result.gate}: {result.status:<4} {result.message[:70]}")

    print(f"\nmismatches: {bad}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
