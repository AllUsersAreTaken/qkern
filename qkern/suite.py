"""Twenty-three valid and invalid cases for the qkern gates."""
from __future__ import annotations

from dataclasses import dataclass, replace

from qkern.ir import QModel, make_empty_model, make_transmon
from qkern.units import ghz, mhz


@dataclass
class Case:
    cid: str
    kind: str
    expected: str
    model: QModel
    note: str


def _base(**kwargs) -> QModel:
    return make_transmon(name=kwargs.pop("name", "case"), **kwargs)


def _bath(model: QModel, name: str, **changes) -> QModel:
    baths = []
    for bath in model.baths:
        baths.append(replace(bath, **changes) if bath.name == name else bath)
    return replace(model, baths=baths)


def all_cases() -> list[Case]:
    cases: list[Case] = []

    base = _base(name="V1_default")
    cases.append(Case("V1", "valid", "pass", base,
                      "transmon with a cold readout, all gates pass"))

    cases.append(Case("V2", "valid", "pass",
                      _base(name="V2_cold", T_qubit=0.010, T_res=0.010),
                      "ten millikelvin"))

    cases.append(Case("V3", "valid", "pass",
                      replace(base, name="V3_full_coupling", rwa=False),
                      "no RWA declared, the exact coupling is used"))

    cases.append(Case("V4", "valid", "pass",
                      _base(name="V4_wider_line", kappa=mhz(0.3)),
                      "wider linewidth, still resolvable"))

    cases.append(Case("V5", "valid", "pass",
                      _base(name="V5_three_levels", levels_q=3, levels_r=3),
                      "three levels on each mode"))

    cases.append(Case("V6", "valid", "pass",
                      _base(name="V6_dephasing", Tphi=10e-6),
                      "extra pure dephasing"))

    cases.append(Case("V7", "valid", "pass",
                      _base(name="V7_warm_readout", T_res=0.050),
                      "fifty millikelvin readout"))

    cases.append(Case("I1", "invalid", "gate0", make_empty_model(),
                      "empty model, nothing is declared"))

    cases.append(Case("I2", "invalid", "gate0",
                      replace(_base(name="I2_no_bath"), baths=[]),
                      "no bath, so no open system dynamics"))

    cases.append(Case("I3", "invalid", "gate0",
                      _bath(_base(name="I3_zero_t"), "resonator_loss",
                            temperature=0.0),
                      "bath at absolute zero"))

    cases.append(Case("I4", "invalid", "gate1",
                      _base(name="I4_nan_kappa", kappa=float("nan")),
                      "linewidth is not a number"))

    cases.append(Case("I5", "invalid", "gate1",
                      _base(name="I5_hot", T_res=500.0),
                      "temperature far above the declared window"))

    cases.append(Case("I6", "invalid", "gate2",
                      _bath(_base(name="I6_negative_rate"), "qubit_relax",
                            gamma_down=-1.0e4),
                      "negative decay rate, Kossakowski matrix is not PSD"))

    cases.append(Case("I7", "invalid", "gate2",
                      replace(_base(name="I7_nonhermitian"), nonhermitian=1.0e6),
                      "non-Hermitian Hamiltonian"))

    cases.append(Case("I8", "invalid", "gate3",
                      _bath(_base(name="I8_no_up"), "qubit_relax",
                            temperature=0.100, gamma_up=0.0),
                      "zero up rate at one hundred millikelvin"))

    cases.append(Case("I9", "invalid", "gate3",
                      _bath(_base(name="I9_inverted"), "qubit_relax",
                            temperature=0.050, gamma_up=1.0e4),
                      "up and down rates equal, which implies negative temperature"))

    cases.append(Case("I10", "invalid", "gate4",
                      _base(name="I10_strong_coupling", g=0.4 * ghz(5.0)),
                      "coupling of forty percent of the qubit frequency"))

    cases.append(Case("I11", "invalid", "gate4",
                      _base(name="I11_bad_transmon", EC=0.2 * 20.0e9),
                      "EJ / EC of five, outside the transmon regime"))

    cases.append(Case("I12", "invalid", "gate4",
                      _base(name="I12_fast_bath", kappa=0.1 * ghz(5.0)),
                      "bath rate at ten percent of the qubit frequency"))

    cases.append(Case("I13", "invalid", "gate5",
                      _base(name="I13_leakage", levels_q=3,
                            drive_amp=mhz(150.0), dt=1e-13),
                      "strong drive into a three level qubit"))

    cases.append(Case("I14", "invalid", "gate5",
                      _base(name="I14_two_levels", levels_q=2,
                            drive_amp=mhz(100.0), dt=1e-13),
                      "two level truncation under a strong drive"))

    cases.append(Case("I15", "invalid", "gate6",
                      _base(name="I15_broad_line", kappa=mhz(2.0)),
                      "linewidth above the dispersive shift"))

    cases.append(Case("I16", "invalid", "gate6",
                      _base(name="I16_purcell", g=mhz(90.0),
                            omega_r=ghz(5.0) - ghz(0.95)),
                      "Purcell limited lifetime below five T1"))

    return cases
