"""Does a third mode beat the two mode readout ceiling?  Search and certify."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from qkern.graph import (CircuitGraph, Edge, Mode, decay_rate, dispersive_shift,
                         purcell_rate, run_kernel)
from qkern.ir import Bath, thermal_bath
from qkern.units import TAU

F_Q = 5.0e9
F_R = 7.5e9
ALPHA = -0.320e9
T1 = 12e-6
T_PHI = 12e-6
T_STAGE = 0.020
# A transmon at 5 GHz with 320 MHz of anharmonicity.  charge.py checks this
# pair in the charge basis.
EJ = 7.921e10
EC = 1.7342e9


def baths(names: dict[str, float], kappa: dict[str, float]) -> list:
    """One thermal bath per lossy mode, plus the qubit dephasing bath.

    A linewidth is quoted in hertz and enters the master equation as an
    angular rate.  A lifetime enters as one over the lifetime.
    """
    out = []
    for name, omega in names.items():
        rate = 1.0 / T1 if name == "q" else kappa.get(name, 0.0) * TAU
        if rate == 0.0:
            continue
        out.append(thermal_bath(f"{name}_relax", name, omega, T_STAGE, rate))
    out.append(Bath(name="q_dephase", mode="q", kind="dephasing", omega=0.0,
                    temperature=T_STAGE,
                    gamma_down=max(1.0 / T_PHI - 0.5 / T1, 0.0)))
    return out


def two_mode(p: dict) -> CircuitGraph:
    return CircuitGraph(
        name="two_mode",
        modes=[Mode("q", p["f_q"] * TAU, 4, ALPHA * TAU, EJ, EC),
               Mode("r", p["f_r"] * TAU, 2)],
        edges=[Edge(0, 1, p["g_qr"] * TAU)],
        baths=baths({"q": p["f_q"] * TAU, "r": p["f_r"] * TAU},
                    {"r": p["kappa_r"]}),
    )


def three_mode(p: dict) -> CircuitGraph:
    edges = [Edge(0, 1, p["g_qr"] * TAU), Edge(1, 2, p["g_rf"] * TAU)]
    if p.get("g_qf"):
        edges.append(Edge(0, 2, p["g_qf"] * TAU, "inductive"))
    return CircuitGraph(
        name="three_mode",
        modes=[Mode("q", p["f_q"] * TAU, 4, ALPHA * TAU, EJ, EC),
               Mode("r", p["f_r"] * TAU, 2), Mode("f", p["f_f"] * TAU, 2)],
        edges=edges,
        baths=baths({"q": p["f_q"] * TAU, "r": p["f_r"] * TAU, "f": p["f_f"] * TAU},
                    {"f": p["kappa_f"]}),
    )


def numbers(model: CircuitGraph) -> dict:
    chi = dispersive_shift(model)
    rate = purcell_rate(model, 0)
    return {"chi_mhz": chi / TAU / 1e6,
            "line_mhz": decay_rate(model, 1) / TAU / 1e6,
            "purcell_us": 1e6 / rate if rate > 0 else float("inf")}


def verdict(model: CircuitGraph) -> str:
    report = run_kernel(model, stop_at_first=True)
    return report.first_failure or "pass"


def notch(g_qr: float, g_rf: float, f_f: float) -> float:
    """The direct coupling that minimises the qubit decay through the filter."""
    amp = g_qr * g_rf / abs(F_Q - F_R)
    best = None
    for s in np.linspace(-1.5, 1.5, 31):
        rate = decay_rate(three_mode({"f_q": F_Q, "f_r": F_R, "f_f": f_f,
                                      "g_qr": g_qr, "g_rf": g_rf,
                                      "g_qf": s * amp, "kappa_f": 60e6}), 0)
        if best is None or rate < best[1]:
            best = (s * amp, rate)
    return best[0]


def jitter_params(p: dict, rng, spread: float = 0.02) -> dict:
    out = dict(p)
    for key in ("f_q", "f_r", "f_f", "g_qr", "g_rf", "kappa_f"):
        if key in out:
            out[key] = out[key] * (1.0 + spread * (2.0 * rng.random() - 1.0))
    if p.get("g_qf"):
        out["g_qf"] = p["g_qf"] * (1.0 + spread * (2.0 * rng.random() - 1.0))
    return out


def robust_rate(p: dict, rng, trials: int = 10) -> float:
    ok = 0
    for _ in range(trials):
        q = jitter_params(p, rng)
        ok += int(verdict(three_mode(q)) == "pass")
    return ok / trials


def main() -> int:
    print("readout ceiling, two modes against three modes")
    print("=" * 86)
    gs = [60e6, 80e6, 100e6, 130e6, 160e6, 200e6]
    ks = [0.3e6, 0.4e6, 0.5e6, 0.6e6, 0.8e6, 1.0e6, 1.2e6]

    print("\ntwo mode graph, loss on the readout")
    best_two = None
    for g in gs:
        passing = [k for k in ks if verdict(two_mode({"f_q": F_Q, "f_r": F_R,
                                                      "g_qr": g, "kappa_r": k})) == "pass"]
        print(f"  g {g / 1e6:5.0f} MHz  lines that pass "
              f"{', '.join(f'{k / 1e6:.1f}' for k in passing) or 'none'}")
        if passing and (best_two is None or max(passing) > best_two["kappa_r"]):
            best_two = {"g_qr": g, "kappa_r": max(passing),
                        **numbers(two_mode({"f_q": F_Q, "f_r": F_R,
                                            "g_qr": g, "kappa_r": max(passing)}))}
    print(f"  best two mode line {best_two['kappa_r'] / 1e6:.2f} MHz at "
          f"g {best_two['g_qr'] / 1e6:.0f} MHz, chi {best_two['chi_mhz']:+.2f} MHz, "
          f"Purcell {best_two['purcell_us']:.0f} us")

    print("\nthree mode graph, loss on the filter, notch on the qubit")
    rng = np.random.default_rng(20261209)
    best = None
    for f_f in (9.6e9, 11.0e9, 12.6e9):
        kfs = [k * f_f for k in (0.004, 0.007, 0.009, 0.0095)]
        for ratio in (0.05, 0.075, 0.095):
            g_rf = ratio * abs(F_R - f_f)
            for g_qr in gs:
                g_qf = notch(g_qr, g_rf, f_f)
                for kf in kfs:
                    p = {"f_q": F_Q, "f_r": F_R, "f_f": f_f, "g_qr": g_qr,
                         "g_rf": g_rf, "g_qf": g_qf, "kappa_f": kf}
                    model = three_mode(p)
                    if verdict(model) != "pass":
                        continue
                    if robust_rate(p, rng) < 0.9:
                        continue
                    n = numbers(model)
                    if best is None or n["line_mhz"] > best["line_mhz"]:
                        best = {**p, **n}
    if best is None:
        print("  no robust point")
        return 1
    print(f"  best robust line {best['line_mhz']:.2f} MHz at g_qr "
          f"{best['g_qr'] / 1e6:.0f} MHz, filter {best['f_f'] / 1e9:.1f} GHz")
    print(f"  g_rf {best['g_rf'] / 1e6:.0f} MHz, direct g_qf "
          f"{best['g_qf'] / 1e6:+.1f} MHz, filter loss {best['kappa_f'] / 1e6:.0f} MHz")
    print(f"  chi {best['chi_mhz']:+.2f} MHz, Purcell {best['purcell_us']:.0f} us")

    flat = dict(best, g_qf=0.0)
    flat_n = numbers(three_mode(flat))
    print(f"\n  same graph, direct coupling set to zero, {verdict(three_mode(flat))}")
    print(f"  chi {flat_n['chi_mhz']:+.2f} MHz, line {flat_n['line_mhz']:.2f} MHz, "
          f"Purcell {flat_n['purcell_us']:.0f} us")

    rng = np.random.default_rng(20261211)
    trials = 200
    fails: dict[str, int] = {}
    lines = []
    for _ in range(trials):
        model = three_mode(jitter_params(best, rng))
        gate = verdict(model)
        if gate != "pass":
            fails[gate] = fails.get(gate, 0) + 1
        lines.append(numbers(model)["line_mhz"])
    passes = trials - sum(fails.values())
    print("\ndisorder, 2 percent spread on every frequency and coupling")
    print(f"  {passes} of {trials} chips pass all seven gates")
    if fails:
        print(f"  failures by gate {dict(sorted(fails.items()))}")
    print(f"  median line {np.median(lines):.2f} MHz, fifth percentile "
          f"{np.percentile(lines, 5):.2f} MHz")

    out = {"two_mode": best_two, "three_mode": best, "flat": flat_n,
           "disorder": {"passes": passes, "trials": trials,
                        "fails": fails,
                        "median_line_mhz": float(np.median(lines)),
                        "p05_line_mhz": float(np.percentile(lines, 5))}}
    path = Path(__file__).with_name("notch_log.json")
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
