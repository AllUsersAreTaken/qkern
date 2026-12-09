"""Cross-check a ladder against the full charge basis of the transmon."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from qkern.units import TAU


def spectrum(EJ: float, EC: float, ng: float = 0.0,
             n_charge: int = 30) -> np.ndarray:
    """Eigenvalues of 4 EC (n - ng)^2 - EJ cos(phi) in the charge basis."""
    charges = np.arange(-n_charge, n_charge + 1)
    dim = len(charges)
    h = np.diag(4.0 * EC * (charges - ng) ** 2).astype(complex)
    for k in range(dim - 1):
        h[k, k + 1] -= 0.5 * EJ
        h[k + 1, k] -= 0.5 * EJ
    return np.linalg.eigvalsh(h)


def check(f_q: float, alpha: float, EJ: float, EC: float,
          n_charge: int = 30) -> dict:
    """Compare a declared (frequency, anharmonicity) pair with the charge basis.

    EJ and EC are angular frequencies.  The ladder says the transition is f_q
    and the spacing shrinks by alpha per level.
    """
    e = spectrum(EJ, EC, n_charge=n_charge)
    omega = e[1] - e[0]
    anharm = (e[2] - e[1]) - (e[1] - e[0])
    target_omega = f_q * TAU
    target_alpha = alpha * TAU
    # Charge dispersion, the spread of the transition over the offset charge.
    grid = [spectrum(EJ, EC, ng=float(x), n_charge=n_charge) for x in
            np.linspace(0.0, 0.5, 6)]
    spread = max(g[1] - g[0] for g in grid) - min(g[1] - g[0] for g in grid)
    return {
        "omega_mhz": omega / TAU / 1e6,
        "declared_omega_mhz": f_q / 1e6,
        "omega_error": abs(omega - target_omega) / abs(target_omega),
        "alpha_mhz": anharm / TAU / 1e6,
        "declared_alpha_mhz": alpha / 1e6,
        "alpha_error": abs(anharm - target_alpha) / abs(target_alpha),
        "charge_dispersion_mhz": spread / TAU / 1e6,
        "ej_over_ec": EJ / EC,
        "ok": (abs(omega - target_omega) / abs(target_omega) < 0.02
               and abs(anharm - target_alpha) / abs(target_alpha) < 0.05),
    }


def main() -> int:
    print("charge basis cross-check")
    print("=" * 78)
    cases = [
        ("old two mode default", 5.0e9, -0.330e9, 20.0e9, 0.3e9),
        ("graph design, 320 MHz", 5.0e9, -0.320e9, 7.921e10, 1.7342e9),
        ("graph design, 300 MHz", 4.2e9, -0.300e9, 6.1416e10, 1.5938e9),
    ]
    rows = []
    print(f"{'case':<24}{'f_q MHz':>10}{'ladder':>10}{'alpha MHz':>11}"
          f"{'ladder':>10}{'EJ/EC':>7}{'disp MHz':>10}  ok")
    for name, f_q, alpha, EJ, EC in cases:
        got = check(f_q, alpha, EJ, EC)
        rows.append({"case": name, **{k: (bool(v) if isinstance(v, np.bool_) else v)
                                       for k, v in got.items()}})
        print(f"{name:<24}{f_q / 1e6:>10.0f}{got['omega_mhz']:>10.1f}"
              f"{alpha / 1e6:>11.0f}{got['alpha_mhz']:>10.1f}"
              f"{got['ej_over_ec']:>7.1f}{got['charge_dispersion_mhz']:>10.3f}"
              f"  {'yes' if got['ok'] else 'no'}")

    print("\ncharge basis convergence, graph design, 320 MHz")
    for n in (20, 25, 30, 35):
        e = spectrum(7.921e10, 1.7342e9, n_charge=n)
        print(f"  {2 * n + 1:3d} charge states  f_q {(e[1] - e[0]) / TAU / 1e6:9.3f} MHz"
              f"  alpha {((e[2] - e[1]) - (e[1] - e[0])) / TAU / 1e6:9.3f} MHz")

    path = Path(__file__).with_name("charge_log.json")
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nwrote {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
