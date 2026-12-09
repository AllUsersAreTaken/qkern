"""Constants and unit helpers.  Energies are angular frequencies, hbar = 1."""
from __future__ import annotations

import math

TAU = 2.0 * math.pi
HBAR = 1.054571817e-34
KB = 1.380649e-23
# Radians per second per kelvin.  With hbar = 1 an energy is an angular
# frequency, so k_B T becomes KB_OVER_HBAR * T.
KB_OVER_HBAR = KB / HBAR


def ghz(value: float) -> float:
    return TAU * value * 1e9


def mhz(value: float) -> float:
    return TAU * value * 1e6


def khz(value: float) -> float:
    return TAU * value * 1e3


def to_ghz(omega: float) -> float:
    return omega / (TAU * 1e9)


def to_mhz(omega: float) -> float:
    return omega / (TAU * 1e6)


def thermal_omega(temperature: float) -> float:
    """k_B T as an angular frequency."""
    return KB_OVER_HBAR * temperature


def thermal_ratio(omega: float, temperature: float) -> float:
    """gamma_up / gamma_down for a passive bath, exp(-hbar omega / k_B T)."""
    if omega <= 0.0 or temperature <= 0.0:
        return 0.0
    return math.exp(-omega / (KB_OVER_HBAR * temperature))


def bose(omega: float, temperature: float) -> float:
    """Mean occupation of a mode in a thermal state."""
    if temperature <= 0.0 or omega <= 0.0:
        return 0.0
    x = omega / (KB_OVER_HBAR * temperature)
    if x > 700.0:
        return math.exp(-x)
    return 1.0 / math.expm1(x)


def excited_population_thermal(omega: float, temperature: float) -> float:
    """Excited state population of a two level system in a thermal state."""
    if temperature <= 0.0:
        return 0.0
    x = omega / (KB_OVER_HBAR * temperature)
    if x > 700.0:
        return math.exp(-x)
    return 1.0 / (1.0 + math.exp(x))
