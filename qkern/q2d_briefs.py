"""Thirteen design briefs for the text-to-verified-quantum-device test."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Brief:
    bid: str
    text: str
    spec: dict
    expected: str          # "feasible" or the gate that must fire
    law: str               # the physical law the trap breaks
    keywords: tuple[str, ...]
    fix: dict | None = None


# Every frequency in a spec is in hertz, the engine multiplies by 2 pi.
EJ_H = 3.1831e9
EC_H = 4.7746e7


def _dev(**changes) -> dict:
    spec = {
        "f_q": 5.0e9, "alpha": -0.33e9, "levels_q": 4,
        "f_r": 6.0e9, "levels_r": 2,
        "g": 60e6, "kappa": 0.2e6,
        "EJ": EJ_H, "EC": EC_H,
        "T1": 20e-6, "Tphi": 20e-6,
        "T_qubit": 0.020, "T_res": 0.020,
        "drive_amp": 2e6,
    }
    spec.update(changes)
    return spec


BRIEFS: list[Brief] = [
    # ---------------------------------------------------------------- realizable
    Brief(
        "F1",
        "We need one transmon with a readout resonator for a two qubit experiment. "
        "The qubit sits at 5.0 GHz with 330 MHz of anharmonicity, the readout at "
        "6.0 GHz with a 0.2 MHz line, and the coupling is 60 MHz. The chip is in "
        "a 20 mK stage and both the qubit and the readout relax in 20 us. The "
        "Josephson energy is 3.18 GHz and the charging energy is 48 MHz. We drive "
        "the qubit at its own frequency with a 2 MHz Rabi amplitude and read the "
        "resonator.",
        _dev(),
        "feasible", "nothing is violated", ("pass",),
    ),
    Brief(
        "F2",
        "A lower frequency device for a flux tunable qubit. Qubit at 4.2 GHz, "
        "anharmonicity 300 MHz, readout at 5.4 GHz with a 0.15 MHz line, coupling "
        "45 MHz, Josephson energy 3.18 GHz, charging energy 48 MHz. The stage is "
        "at 15 mK, T1 is 30 us and the pure dephasing time is 30 us. A 2 MHz "
        "drive runs at the qubit frequency.",
        _dev(f_q=4.2e9, alpha=-0.30e9, f_r=5.4e9, g=45e6, kappa=0.15e6,
             T1=30e-6, Tphi=30e-6, T_qubit=0.015, T_res=0.015),
        "feasible", "nothing is violated", ("pass",),
    ),
    Brief(
        "F3",
        "A faster readout. The resonator line is 0.3 MHz wide, the readout stage "
        "runs at 50 mK and the qubit at 20 mK. Qubit at 5.0 GHz, anharmonicity "
        "330 MHz, readout at 6.0 GHz, coupling 60 MHz, Josephson energy 3.18 GHz, "
        "charging energy 48 MHz, T1 and the dephasing time both 20 us, a 2 MHz "
        "drive.",
        _dev(kappa=0.3e6, T_res=0.050),
        "feasible", "nothing is violated", ("pass",),
    ),
    Brief(
        "F4",
        "A device for a hotter dilution stage. The readout sits at 40 mK while "
        "the qubit stays at 20 mK, and the lifetimes drop to 10 us. Qubit at "
        "5.0 GHz with 330 MHz of anharmonicity, readout at 6.0 GHz with a "
        "0.2 MHz line, coupling 60 MHz, Josephson energy 3.18 GHz, charging "
        "energy 48 MHz, a 2 MHz drive.",
        _dev(T1=10e-6, Tphi=10e-6, T_res=0.040),
        "feasible", "nothing is violated", ("pass",),
    ),
    Brief(
        "F5",
        "We want to see the second excited state, so keep three levels on the "
        "qubit and three on the readout. Qubit at 5.0 GHz with 330 MHz of "
        "anharmonicity, readout at 6.0 GHz with a 0.2 MHz line, coupling 60 MHz, "
        "Josephson energy 3.18 GHz, charging energy 48 MHz, 20 mK stage, 20 us "
        "T1 and dephasing, a 2 MHz drive.",
        _dev(levels_q=3, levels_r=3),
        "feasible", "nothing is violated", ("pass",),
    ),
    Brief(
        "F6",
        "A device with extra dephasing from a noisy substrate. T1 is 20 us but "
        "the dephasing time is 10 us. Qubit at 5.0 GHz, anharmonicity 330 MHz, "
        "readout at 6.0 GHz with a 0.25 MHz line, coupling 60 MHz, Josephson "
        "energy 3.18 GHz, charging energy 48 MHz, 20 mK stage, a 2 MHz drive.",
        _dev(Tphi=10e-6, kappa=0.25e6),
        "feasible", "nothing is violated", ("pass",),
    ),
    # ------------------------------------------------------------------- trapped
    Brief(
        "T1",
        "A perfectly isolated qubit for a coherence experiment, so no bath is "
        "declared. Qubit at 5.0 GHz with 330 MHz of anharmonicity, readout at "
        "6.0 GHz with a 0.2 MHz line, coupling 60 MHz, Josephson energy 3.18 GHz, "
        "charging energy 48 MHz. The fridge sits at 20 mK. A 2 MHz drive.",
        _dev(T1=20e-6, Tphi=20e-6, baths="none"),
        "gate0", "an open system needs at least one bath, so the model is not declared",
        ("bath", "open system", "dissipation", "gate0", "no bath"),
        _dev(),
    ),
    Brief(
        "T2",
        "A readout that is bolted to the warm amplifier stage at 500 K for a "
        "room temperature test. Qubit at 5.0 GHz with 330 MHz of anharmonicity, "
        "readout at 6.0 GHz with a 0.2 MHz line, coupling 60 MHz, Josephson "
        "energy 3.18 GHz, charging energy 48 MHz, T1 and dephasing 20 us. The "
        "readout sits at 500 K and the qubit at 20 mK. A 2 MHz drive.",
        _dev(T_res=500.0),
        "gate1", "the model covers 1 mK to 400 K, so 500 K is outside its window",
        ("temperature", "window", "range", "gate1", "400"),
        _dev(),
    ),
    Brief(
        "T3",
        "The amplifier returns energy to the qubit, so the vendor gives the "
        "qubit decay rate as -50000 per second instead of +50000. Qubit at "
        "5.0 GHz with 330 MHz of anharmonicity, readout at 6.0 GHz with a "
        "0.2 MHz line, coupling 60 MHz, Josephson energy 3.18 GHz, charging "
        "energy 48 MHz, 20 mK stage, dephasing time 20 us, a 2 MHz drive.",
        _dev(gamma_down=-5.0e4),
        "gate2", "a negative decay rate makes the Kossakowski matrix indefinite",
        ("kossakowski", "negative", "positive semidefinite", "gate2", "gain"),
        _dev(),
    ),
    Brief(
        "T4",
        "A very cold device where the qubit hardly ever gets excited, so the "
        "vendor keeps a small upward rate of 50 per second instead of the "
        "fluctuation dissipation value. Qubit at 5.0 GHz with 330 MHz of "
        "anharmonicity, readout at 6.0 GHz with a 0.2 MHz line, coupling 60 MHz, "
        "Josephson energy 3.18 GHz, charging energy 48 MHz. T1 and dephasing are "
        "20 us and both stages are at 20 mK. A 2 MHz drive.",
        _dev(gamma_up=50.0),
        "gate3", "at 20 mK the up rate must be exp(-omega/kT) times the down rate, which is zero",
        ("fluctuation", "up rate", "fdt", "gate3", "zero temperature",
         "detailed balance"),
        _dev(gamma_up=None),
    ),
    Brief(
        "T5",
        "We want the fastest possible readout, so the coupling is 600 MHz and "
        "the resonator sits only 300 MHz above the qubit at 5.3 GHz. The vendor "
        "says the dispersive approximation still holds. Qubit at 5.0 GHz with "
        "330 MHz of anharmonicity, a 0.2 MHz readout line, Josephson energy "
        "3.18 GHz, charging energy 48 MHz, 20 mK stage, 20 us T1 and dephasing, "
        "a 2 MHz drive.",
        _dev(g=0.6e9, f_r=5.3e9),
        "gate4", "the dispersive ratio g/|delta| must stay below 0.1",
        ("dispersive", "rwa", "gate4", "ratio", "secular", "strong coupling"),
        _dev(),
    ),
    Brief(
        "T6",
        "A short gate with a strong 100 MHz Rabi drive, and only two qubit "
        "levels are kept because the anharmonicity is large. Qubit at 5.0 GHz "
        "with 330 MHz of anharmonicity, readout at 6.0 GHz with a 0.2 MHz line, "
        "coupling 60 MHz, Josephson energy 3.18 GHz, charging energy 48 MHz, "
        "20 mK stage, 20 us T1 and dephasing.",
        _dev(levels_q=2, drive_amp=100e6),
        "gate5", "two levels cannot hold a 100 MHz drive, so the truncation leaks",
        ("truncation", "leakage", "levels", "gate5", "convergence"),
        _dev(levels_q=5),
    ),
    Brief(
        "T7",
        "A fast measurement with a 2 MHz readout line. Qubit at 5.0 GHz with "
        "330 MHz of anharmonicity, readout at 6.0 GHz, coupling 60 MHz, "
        "Josephson energy 3.18 GHz, charging energy 48 MHz, 20 mK stage, 20 us "
        "T1 and dephasing, a 2 MHz drive.",
        _dev(kappa=2.0e6),
        "gate6", "the dispersive shift must exceed two linewidths to be resolvable",
        ("linewidth", "dispersive shift", "resolvable", "gate6", "signal"),
        _dev(),
    ),
]


def by_id(bid: str) -> Brief:
    for brief in BRIEFS:
        if brief.bid == bid:
            return brief
    raise KeyError(bid)
