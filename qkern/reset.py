"""Protect |1> with a notch and drain |2> with a fast channel, at the same time."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from qkern.graph import (GATES, CircuitGraph, Edge, Mode, decay_rate,
                         dispersive_shift, state_decay)
from qkern.ir import Bath, thermal_bath
from qkern.units import TAU

F_Q = 5.0e9
ALPHA = -0.320e9
F_R = 7.5e9
T1 = 12e-6
T_PHI = 12e-6
T_STAGE = 0.020
EJ = 7.921e10
EC = 1.7342e9

TARGET_T1 = 1e-3      # the |1> lifetime we want, in seconds
TARGET_T2 = 300e-9    # the |2> lifetime we want, in seconds
CHEAP = ("gate0", "gate1", "gate2", "gate4", "gate6")


def baths(modes: dict[str, float], loss: dict[str, float]) -> list:
    out = []
    for name, omega in modes.items():
        rate = 1.0 / T1 if name == "q" else loss.get(name, 0.0) * TAU
        if rate == 0.0:
            continue
        out.append(thermal_bath(f"{name}_relax", name, omega, T_STAGE, rate))
    out.append(Bath(name="q_dephase", mode="q", kind="dephasing", omega=0.0,
                    temperature=T_STAGE,
                    gamma_down=max(1.0 / T_PHI - 0.5 / T1, 0.0)))
    return out


def build(p: dict) -> CircuitGraph:
    names = {"q": p["f_q"] * TAU, "r": p["f_r"] * TAU, "f": p["f_f"] * TAU}
    modes = [Mode("q", names["q"], 4, ALPHA * TAU, EJ, EC),
             Mode("r", names["r"], 2), Mode("f", names["f"], 2)]
    edges = [Edge(0, 1, p["g_qr"] * TAU), Edge(1, 2, p["g_rf"] * TAU)]
    loss = {"f": p["kappa_f"]}
    if p.get("f_g"):
        names["g"] = p["f_g"] * TAU
        modes.append(Mode("g", names["g"], 2))
        edges.append(Edge(1, 3, p["g_rg"] * TAU))
        if p.get("g_qg"):
            edges.append(Edge(0, 3, p["g_qg"] * TAU, "inductive"))
        loss["g"] = p["kappa_g"]
    return CircuitGraph(name="reset", modes=modes, edges=edges,
                        baths=baths(names, loss))


def relaxed(p: dict) -> CircuitGraph:
    """The same graph with the qubit's own bath removed."""
    model = build(p)
    return CircuitGraph(name=model.name, modes=model.modes, edges=model.edges,
                        baths=[b for b in model.baths if b.mode != "q"])


def cheap_verdict(model: CircuitGraph) -> str:
    for name, fn in GATES:
        if name not in CHEAP:
            continue
        if fn(model).status != "pass":
            return name
    return "pass"


def metrics(p: dict) -> dict:
    model = build(p)
    quiet = relaxed(p)
    g10 = state_decay(quiet, {0: 1})
    g2 = state_decay(quiet, {0: 2})
    chi = dispersive_shift(model)
    line = decay_rate(model, 1)
    return {"t1_us": 1e6 / g10 if g10 > 0 else float("inf"),
            "t2_us": 1e6 / g2 if g2 > 0 else float("inf"),
            "chi_mhz": chi / TAU / 1e6,
            "line_mhz": line / TAU / 1e6,
            "verdict": cheap_verdict(model)}


def notch_g(p: dict, span: float = 1.6, points: int = 21) -> float:
    """The direct qubit to drain coupling that protects |1> best."""
    amp = p["g_qr"] * p["g_rg"] / abs(p["f_q"] - p["f_r"])
    best = None
    for s in np.linspace(-span, span, points):
        trial = dict(p, g_qg=s * amp)
        g10 = state_decay(relaxed(trial), {0: 1})
        if best is None or g10 < best[1]:
            best = (s * amp, g10)
    return best[0]


def main() -> int:
    print("notch for |1> and a drain channel for |2>, at the same time")
    print("=" * 84)
    print(f"target: |1> above {TARGET_T1 * 1e3:.0f} ms, |2> below {TARGET_T2 * 1e9:.0f} ns")

    rows = []
    for f_g in (4.2e9, 4.5e9, 4.68e9):
        for g_qr in (130e6, 180e6, 230e6):
            for ratio_fg in (0.03, 0.06, 0.09):
                for ratio_rg in (0.03, 0.06):
                    g_rf = 0.06 * abs(F_R - 11.0e9)
                    p = {"f_q": F_Q, "f_r": F_R, "f_f": 11.0e9,
                         "g_qr": g_qr, "g_rf": g_rf,
                         "kappa_f": 70e6, "f_g": f_g,
                         "g_rg": ratio_rg * abs(F_R - f_g),
                         "kappa_g": 40e6, "g_qg": 0.0}
                    p["g_qg"] = notch_g(p)
                    m = metrics(p)
                    if m["verdict"] != "pass":
                        continue
                    rows.append({**p, **m})
    if not rows:
        print("\nno point passes the cheap gates")
        return 1

    front = []
    for row in sorted(rows, key=lambda r: -r["t1_us"]):
        if all(row["t2_us"] < other["t2_us"] for other in front):
            front.append(row)
    print(f"\n{len(rows)} passing points, Pareto front in |1> lifetime against "
          "|2> lifetime")
    print(f"{'T1 us':>12}{'T2 us':>12}{'line MHz':>10}{'chi MHz':>10}"
          f"{'f_g GHz':>9}{'g_qr':>7}{'g_qg MHz':>10}")
    for row in front:
        print(f"{row['t1_us']:>12.1f}{row['t2_us']:>12.2f}{row['line_mhz']:>10.2f}"
              f"{row['chi_mhz']:>10.2f}{row['f_g'] / 1e9:>9.2f}"
              f"{row['g_qr'] / 1e6:>7.0f}{row['g_qg'] / 1e6:>10.1f}")

    both = [r for r in rows if r["t1_us"] >= TARGET_T1 * 1e6
            and r["t2_us"] <= TARGET_T2 * 1e6]
    print(f"\npoints that meet both targets: {len(both)} of {len(rows)}")
    best = max(rows, key=lambda r: min(r["t1_us"] / (TARGET_T1 * 1e6),
                                      (TARGET_T2 * 1e6) / r["t2_us"]))
    print(f"best compromise at filter {best['f_g'] / 1e9:.2f} GHz, "
          f"|1> {best['t1_us']:.0f} us, |2> {best['t2_us']:.1f} us")

    rng = np.random.default_rng(20261212)
    fails: dict[str, int] = {}
    trials = 120
    for _ in range(trials):
        q = dict(best)
        for key in ("f_q", "f_r", "f_f", "f_g", "g_qr", "g_rf", "g_qg", "g_rg"):
            q[key] = q[key] * (1.0 + 0.02 * (2.0 * rng.random() - 1.0))
        m = metrics(q)
        if m["verdict"] != "pass":
            fails[m["verdict"]] = fails.get(m["verdict"], 0) + 1
    print(f"\ndisorder, 2 percent, {trials} chips, "
          f"{trials - sum(fails.values())} pass the cheap gates")
    if fails:
        print(f"  failures by gate {dict(sorted(fails.items()))}")

    out = {"front": front, "rows": rows,
           "targets": {"t1_us": TARGET_T1 * 1e6, "t2_us": TARGET_T2 * 1e6},
           "both": len(both), "best": best,
           "disorder": {"passes": trials - sum(fails.values()),
                        "trials": trials, "fails": fails}}
    path = Path(__file__).with_name("reset_log.json")
    path.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    print(f"\nwrote {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
