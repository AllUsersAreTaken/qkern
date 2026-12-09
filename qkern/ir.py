"""Typed model of a driven open quantum device, in the Markov limit."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qkern.units import bose, ghz, khz, mhz, thermal_ratio


@dataclass(frozen=True)
class Bath:
    """One Markov bath.  kind is thermal or dephasing."""

    name: str
    mode: str
    kind: str
    omega: float
    temperature: float
    gamma_down: float
    gamma_up: float = 0.0
    label: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("thermal", "dephasing"):
            raise ValueError(f"{self.name}: kind must be thermal or dephasing")
        if self.kind == "thermal" and self.omega <= 0.0:
            raise ValueError(f"{self.name}: a thermal bath needs a positive omega")


@dataclass(frozen=True)
class Ratio:
    name: str
    value: float
    low: float
    high: float
    low_strict: bool = True
    high_strict: bool = False
    label: str = ""


@dataclass
class RegimeSpec:
    ratios: list[Ratio]
    margin: float = 1e-3
    description: str = ""


@dataclass
class QModel:
    name: str
    description: str
    omega_q: float
    alpha: float
    levels_q: int
    omega_r: float
    levels_r: int
    g: float
    kappa: float
    EJ: float
    EC: float
    baths: list[Bath]
    regime: RegimeSpec
    rwa: bool = True
    dispersive: bool = True
    drive_omega: float = 0.0
    drive_amp: float = 0.0
    max_leakage: float = 1e-5
    convergence_tol: float = 1e-4
    nonhermitian: float = 0.0
    t_final: float = 1.0e-6
    dt: float = 1.0e-9
    meta: dict = field(default_factory=dict)

    @property
    def delta(self) -> float:
        return self.omega_q - self.omega_r

    @property
    def chi(self) -> float:
        """Shift of the qubit transition per resonator photon, to second order.

        The coupling is g (a^dag b + a^dag b), with a^dag |n> = sqrt(n+1)|n+1>.
        The sqrt(2) matrix element between |1> and |2> doubles both level
        repulsions, so the shift here is 2 g^2 alpha / (delta (delta + alpha)).
        Papers that fold the factor two into g, or that quote the half shift of
        the resonator line, print the same number with a factor one.
        """
        d = self.delta
        denom = d * (d + self.alpha)
        if denom == 0.0:
            return float("inf")
        return 2.0 * self.g ** 2 * self.alpha / denom

    @property
    def purcell_t1(self) -> float:
        """Purcell limited lifetime, delta^2 / (g^2 kappa)."""
        if self.g == 0.0 or self.kappa == 0.0:
            return float("inf")
        return self.delta ** 2 / (self.g ** 2 * self.kappa)

    @property
    def t1(self) -> float:
        for bath in self.baths:
            if bath.kind == "thermal" and bath.mode == "q":
                return 1.0 / bath.gamma_down if bath.gamma_down > 0 else float("inf")
        return float("inf")

    @property
    def gamma_phi(self) -> float:
        total = 0.0
        for bath in self.baths:
            if bath.kind == "dephasing" and bath.mode == "q":
                total += bath.gamma_down
        return total

    @property
    def t_res(self) -> float:
        for bath in self.baths:
            if bath.kind == "thermal" and bath.mode == "r":
                return bath.temperature
        return 0.0

    @property
    def n_thermal_resonator(self) -> float:
        return bose(self.omega_r, self.t_res)

    @property
    def t_qubit(self) -> float:
        for bath in self.baths:
            if bath.kind == "thermal" and bath.mode == "q":
                return bath.temperature
        return 0.0


def thermal_bath(name: str, mode: str, omega: float, temperature: float,
                 gamma_down: float) -> Bath:
    return Bath(name=name, mode=mode, kind="thermal", omega=omega,
                temperature=temperature, gamma_down=gamma_down,
                gamma_up=gamma_down * thermal_ratio(omega, temperature))


def make_transmon(
    name: str = "transmon_readout",
    omega_q: float = ghz(5.0),
    alpha: float = ghz(-0.33),
    levels_q: int = 4,
    omega_r: float = ghz(6.0),
    levels_r: int = 2,
    g: float = mhz(60.0),
    kappa: float = mhz(0.2),
    EJ: float = 20.0e9,
    EC: float = 0.3e9,
    T_qubit: float = 0.020,
    T_res: float = 0.020,
    T1: float = 20e-6,
    Tphi: float = 20e-6,
    drive_omega: float | None = None,
    drive_amp: float = mhz(2.0),
    rwa: bool = True,
    max_leakage: float = 1e-5,
    convergence_tol: float = 1e-4,
    # Two nanoseconds is long enough for the drive to act and short enough to
    # keep every consumer of this model cheap.
    t_final: float = 2e-9,
    dt: float = 5e-13,
    description: str = "",
) -> QModel:
    """A transmon as a weakly anharmonic ladder, coupled to one readout mode."""
    gamma1 = 1.0 / T1 if T1 > 0.0 else 0.0
    gamma_phi = 0.0
    if Tphi > 0.0:
        gamma_phi = max(1.0 / Tphi - 0.5 * gamma1, 0.0)
    kappa_given = kappa
    baths = [
        thermal_bath("qubit_relax", "q", omega_q, T_qubit, gamma1),
        Bath(name="qubit_dephase", mode="q", kind="dephasing", omega=0.0,
             temperature=T_qubit, gamma_down=gamma_phi,
             label="pure dephasing in the energy basis"),
        thermal_bath("resonator_loss", "r", omega_r, T_res, kappa_given),
    ]
    if drive_omega is None:
        drive_omega = omega_q
    model = QModel(
        name=name,
        description=description,
        omega_q=omega_q,
        alpha=alpha,
        levels_q=levels_q,
        omega_r=omega_r,
        levels_r=levels_r,
        g=g,
        kappa=kappa_given,
        EJ=EJ,
        EC=EC,
        baths=baths,
        regime=RegimeSpec(ratios=[], description="weak coupling, dispersive"),
        rwa=rwa,
        dispersive=True,
        drive_omega=drive_omega,
        drive_amp=drive_amp,
        max_leakage=max_leakage,
        convergence_tol=convergence_tol,
        t_final=t_final,
        dt=dt,
        meta={"T1": T1, "Tphi": Tphi},
    )
    model.regime = RegimeSpec(ratios=default_ratios(model))
    return model


def default_ratios(model: QModel) -> list[Ratio]:
    rates = [bath.gamma_down + bath.gamma_up for bath in model.baths]
    worst = max(rates) if rates else 0.0
    ratios = [
        Ratio("r_rwa", model.g / model.omega_q, 0.0, 0.05,
              label="RWA ratio g / omega_q"),
        Ratio("r_dispersive", model.g / abs(model.delta), 0.0, 0.1,
              label="dispersive ratio g / |delta|"),
        Ratio("r_transmon", model.EC / model.EJ, 0.0, 0.05,
              label="anharmonicity ratio EC / EJ, EJ / EC >= 20"),
        Ratio("r_markov", worst / model.omega_q, 0.0, 0.01,
              label="Markov ratio of the fastest rate to omega_q"),
    ]
    return ratios


def make_empty_model() -> QModel:
    """A model with no Hamiltonian and no bath.  Gate 0 must reject it."""
    return QModel(
        name="empty",
        description="zero Hamiltonian, zero bath",
        omega_q=0.0,
        alpha=0.0,
        levels_q=1,
        omega_r=0.0,
        levels_r=1,
        g=0.0,
        kappa=0.0,
        EJ=0.0,
        EC=0.0,
        baths=[],
        regime=RegimeSpec(ratios=[]),
        drive_omega=0.0,
        drive_amp=0.0,
    )


def boltzmann_excited(model: QModel, mode: str = "q") -> float:
    from qkern.units import excited_population_thermal
    if mode == "q":
        return excited_population_thermal(model.omega_q, model.t_qubit)
    return bose(model.omega_r, model.t_res)
