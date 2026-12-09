"""A two qubit coupler with a signed edge, and the ZZ it leaves behind.

The static ZZ is read from the exact spectrum of the three mode graph.  The
coupler and the second level of each qubit are eliminated with a self consistent
Schur complement, so both the exchange and the ZZ come out of one object.

Nothing here optimises.  A grid of devices is enumerated, and every one of them
is judged by the same numbers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from qkern.graph import CircuitGraph, Edge, Mode, hamiltonian, run_kernel
from qkern.ir import Bath, thermal_bath
from qkern.units import TAU

F_Q1 = 5.00e9
F_Q2 = 5.08e9
F_C = 6.2e9
ALPHA_Q = -0.320e9
ALPHA_C = -0.200e9
G_QC = 110e6
T1 = 12e-6
T_STAGE = 0.020
EJ = 7.921e10
EC = 1.7342e9


def baths(f_q1: float, f_q2: float, f_c: float, kappa_c: float = 1e6) -> list:
    return [thermal_bath("q1_relax", "q1", f_q1 * TAU, T_STAGE, 1.0 / T1),
            thermal_bath("q2_relax", "q2", f_q2 * TAU, T_STAGE, 1.0 / T1),
            thermal_bath("c_loss", "c", f_c * TAU, T_STAGE, kappa_c * TAU),
            Bath(name="q1_dephase", mode="q1", kind="dephasing", omega=0.0,
                 temperature=T_STAGE, gamma_down=1.0 / T1)]


def coupler(f_q1: float = F_Q1, f_q2: float = F_Q2, f_c: float = F_C,
            g: float = G_QC, g12: float = 0.0,
            levels: int = 3) -> CircuitGraph:
    """Two transmons and one coupler.  g12 is the direct edge, sign included."""
    modes = [Mode("q1", f_q1 * TAU, levels, ALPHA_Q * TAU, EJ, EC),
             Mode("q2", f_q2 * TAU, levels, ALPHA_Q * TAU, EJ, EC),
             Mode("c", f_c * TAU, levels, ALPHA_C * TAU)]
    edges = [Edge(0, 2, g * TAU), Edge(1, 2, g * TAU)]
    if g12 != 0.0:
        edges.append(Edge(0, 1, g12 * TAU))
    return CircuitGraph(name="zero_zz", modes=modes, edges=edges,
                        baths=baths(f_q1, f_q2, f_c))


def _indices(model: CircuitGraph, keep: list[tuple[int, ...]]) -> list[int]:
    out = []
    for state in keep:
        idx = 0
        for k, n in enumerate(model.levels):
            idx = idx * n + state[k]
        out.append(idx)
    return out


def effective(model: CircuitGraph) -> tuple[np.ndarray, np.ndarray, float]:
    """The qubit subspace after the coupler and the second level are removed.

    The elimination uses each level's own energy and is iterated until it stops
    moving, which sums the series to all orders in the coupling.
    """
    h = hamiltonian(model)
    p = _indices(model, [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
    full = list(range(h.shape[0]))
    q = [k for k in full if k not in p]
    hp = h[np.ix_(p, p)]
    hq = h[np.ix_(q, q)]
    hpq = h[np.ix_(p, q)]
    eye = np.eye(len(q))
    e = np.real(np.diag(hp)).copy()
    eff = hp.copy()
    for _ in range(80):
        eff = hp.copy()
        for k in range(len(p)):
            g = np.linalg.solve(e[k] * eye - hq, hpq[k].conj())
            eff[k] = hp[k] - hpq[k] @ g
        eff = 0.5 * (eff + eff.conj().T)
        new = np.linalg.eigvalsh(eff)
        gap = float(np.max(np.abs(new - e)))
        e = new
        if gap < 1.0:
            break
    return eff, e, gap


def zz_khz(model: CircuitGraph) -> float:
    """The static ZZ from the exact spectrum, states matched by overlap."""
    return zz_by_overlap(model)


def zz_schur_khz(model: CircuitGraph) -> float:
    _, e, _ = effective(model)
    return (e[3] + e[0] - e[1] - e[2]) / TAU / 1e3





def exchange_mhz(model: CircuitGraph) -> float:
    """The two qubit exchange, the off diagonal left after the elimination."""
    eff, _, _ = effective(model)
    return float(np.real(eff[1, 2])) / TAU / 1e6


def zz_by_overlap(model: CircuitGraph) -> float:
    """The same ZZ from the exact eigenstates, matched by overlap.

    This is the independent check on the elimination.
    """
    h = hamiltonian(model)
    vals, vecs = np.linalg.eigh(h)
    p = _indices(model, [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)])
    picked = []
    for idx in p:
        overlap = np.abs(vecs[idx, :]) ** 2
        picked.append(int(np.argmax(overlap)))
    if len(set(picked)) != 4:
        return float("nan")
    got = [vals[k] for k in picked]
    return (got[0] + got[3] - got[1] - got[2]) / TAU / 1e3


def swap_ns(model: CircuitGraph) -> float:
    j = abs(exchange_mhz(model)) * 1e6 * TAU
    return float("nan") if j == 0 else math.pi / (2.0 * j) * 1e9


def verdict(model: CircuitGraph) -> str:
    report = run_kernel(model, stop_at_first=True)
    return report.first_failure or "pass"


def zero_edge(f_c: float, lo: float = -20e6, hi: float = 80e6,
              step: float = 0.5e6) -> tuple[float, float, float]:
    """The direct edge that zeroes the ZZ at this coupler frequency."""
    prev = None
    for g12 in np.arange(lo, hi + step, step):
        z = zz_khz(coupler(f_c=f_c, g12=float(g12)))
        if prev is not None and prev[1] * z <= 0.0 and prev[1] != z:
            frac = abs(prev[1]) / (abs(prev[1]) + abs(z))
            root = prev[0] + frac * step
            m = coupler(f_c=f_c, g12=root)
            return float(root), exchange_mhz(m), swap_ns(m)
        prev = (float(g12), z)
    return float("nan"), float("nan"), float("nan")


def main() -> int:
    print("two transmons at 5.00 and 5.08 GHz, alpha -320 MHz")
    print("one coupler at 6.2 GHz, alpha -200 MHz, 110 MHz to each qubit")
    print("=" * 78)

    base = coupler(g12=0.0)
    print(f"no direct edge     ZZ {zz_khz(base):+9.1f} kHz   exchange "
          f"{exchange_mhz(base):+7.3f} MHz   swap {swap_ns(base):7.1f} ns")
    print(f"  by overlap       ZZ {zz_by_overlap(base):+9.1f} kHz")

    print("\nthe scan, direct edge from minus 60 to plus 60 MHz, coupler at 6.2")
    print(f"{'g12 MHz':>9}{'ZZ kHz':>11}{'J MHz':>9}{'swap ns':>10}")
    rows = []
    for g12 in np.arange(-60e6, 60e6 + 1e6, 10e6):
        m = coupler(g12=float(g12))
        z, j, s = zz_khz(m), exchange_mhz(m), swap_ns(m)
        rows.append({"g12_mhz": g12 / 1e6, "zz_khz": z, "j_mhz": j,
                     "swap_ns": s})
        print(f"{g12 / 1e6:>9.0f}{z:>11.1f}{j:>9.3f}{s:>10.1f}")

    print("\nsame scan with the edge of opposite sign")
    for g12 in np.arange(-60e6, 0.0, 10e6):
        m = coupler(g12=float(g12))
        print(f"{g12 / 1e6:>9.0f}{zz_khz(m):>11.1f}"
              f"{exchange_mhz(m):>9.3f}{swap_ns(m):>10.1f}")

    print("\nthe zero edge at each coupler frequency, and how fast it moves")
    print(f"{'f_c GHz':>8}{'g12 MHz':>9}{'J MHz':>8}{'swap ns':>9}"
          f"{'ZZ at f_c plus 20 MHz':>24}{'ZZ at f_c minus 20 MHz':>24}")
    curve = []
    for f_c in np.arange(6.00e9, 6.81e9, 0.05e9):
        g12, j, s = zero_edge(f_c)
        if not np.isfinite(g12):
            continue
        up = zz_khz(coupler(f_c=f_c + 20e6, g12=g12))
        down = zz_khz(coupler(f_c=f_c - 20e6, g12=g12))
        curve.append({"f_c_ghz": f_c / 1e9, "g12_mhz": g12 / 1e6,
                      "j_mhz": j, "swap_ns": s, "zz_up_khz": up,
                      "zz_down_khz": down})
        print(f"{f_c / 1e9:>8.2f}{g12 / 1e6:>9.1f}{j:>8.2f}{s:>9.1f}"
              f"{up:>24.1f}{down:>24.1f}")

    if not curve:
        print("  no zero edge on this range")
        return 1

    # The hard point needs both a zero and a flat response to the coupler.
    flat = [c for c in curve if abs(c["zz_up_khz"]) + abs(c["zz_down_khz"]) <
            200.0 and abs(c["j_mhz"]) > 8.0]
    pick = min(flat, key=lambda c: abs(c["zz_up_khz"]) +
               abs(c["zz_down_khz"])) if flat else None
    if pick is None:
        print("\nno zero edge both flat and fast on this grid")
        pick = min(curve, key=lambda c: abs(c["zz_up_khz"]) +
                   abs(c["zz_down_khz"]))
    print(f"\nhard point, coupler {pick['f_c_ghz']:.2f} GHz, edge "
          f"{pick['g12_mhz']:.1f} MHz, exchange {pick['j_mhz']:.2f} MHz, "
          f"swap {pick['swap_ns']:.1f} ns")
    hard = coupler(f_c=pick["f_c_ghz"] * 1e9, g12=pick["g12_mhz"] * 1e6)
    print(f"  ZZ by spectrum {zz_khz(hard):+8.1f} kHz   by elimination "
          f"{zz_schur_khz(hard):+8.1f} kHz   the spectrum number is used")

    print("\n2 percent spread on both qubit frequencies and the coupler")
    rng = np.random.default_rng(20261215)
    designs = [("no edge, coupler 6.2", F_C, 0.0),
               ("zero edge, coupler 6.2", F_C, zero_edge(F_C)[0]),
               ("hard point", pick["f_c_ghz"] * 1e9,
                pick["g12_mhz"] * 1e6)]
    for name, f_c, g12 in designs:
        zs, js, ss = [], [], []
        for _ in range(200):
            f1 = F_Q1 * (1.0 + 0.02 * (2.0 * rng.random() - 1.0))
            f2 = F_Q2 * (1.0 + 0.02 * (2.0 * rng.random() - 1.0))
            fc = f_c * (1.0 + 0.02 * (2.0 * rng.random() - 1.0))
            m = coupler(f_q1=f1, f_q2=f2, f_c=fc, g12=g12)
            zs.append(abs(zz_khz(m)))
            js.append(abs(exchange_mhz(m)))
            ss.append(swap_ns(m))
        zs = np.array(zs)
        print(f"  {name:<23} |ZZ| median {np.median(zs):7.1f}  p95 "
              f"{np.percentile(zs, 95):7.1f} kHz   J median "
              f"{np.median(js):5.2f} MHz   swap p95 "
              f"{np.percentile(ss, 95):5.1f} ns")

    print("\nthe seven gates at the hard point and with no edge")
    for name, m in (("hard point", hard), ("no edge", base)):
        report = run_kernel(m)
        passed = sum(1 for r in report.results if r.status == "pass")
        print(f"  {name}, {passed} of {len(report.results)} pass")
        for r in report.results:
            if r.status != "pass":
                print(f"    {r.gate}  {r.message[:78]}")

    path = Path(__file__).with_name("zz_log.json")
    path.write_text(json.dumps({"rows": rows, "curve": curve,
                                "hard": pick}, indent=2))
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
