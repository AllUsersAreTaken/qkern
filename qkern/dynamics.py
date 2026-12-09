"""Hamiltonian, jump operators, Liouvillian, steady state and RK4 integration."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from qkern.ir import QModel


def destroy(levels: int) -> np.ndarray:
    op = np.zeros((levels, levels), dtype=complex)
    for i in range(levels - 1):
        op[i, i + 1] = np.sqrt(i + 1.0)
    return op


def joint(op_q: np.ndarray | None, op_r: np.ndarray | None,
          levels_q: int, levels_r: int) -> np.ndarray:
    eye_q = np.eye(levels_q)
    eye_r = np.eye(levels_r)
    left = eye_q if op_q is None else op_q
    right = eye_r if op_r is None else op_r
    return np.kron(left, right)


def operators(model: QModel, levels_q: int | None = None,
              levels_r: int | None = None) -> dict:
    nq = model.levels_q if levels_q is None else levels_q
    nr = model.levels_r if levels_r is None else levels_r
    a = joint(destroy(nq), None, nq, nr)
    adag = a.conj().T
    b = joint(None, destroy(nr), nq, nr)
    bdag = b.conj().T
    return {"a": a, "adag": adag, "b": b, "bdag": bdag,
            "a_dag_a": adag @ a, "b_dag_b": bdag @ b,
            "nq": nq, "nr": nr, "dim": nq * nr}


def hamiltonian(model: QModel, levels_q: int | None = None,
                levels_r: int | None = None) -> np.ndarray:
    ops = operators(model, levels_q, levels_r)
    a, adag, b, bdag = ops["a"], ops["adag"], ops["b"], ops["bdag"]
    n_a = adag @ a
    n_b = bdag @ b
    eye = np.eye(ops["dim"])
    # Weakly anharmonic ladder.  The qubit is a transmon only in the sense
    # that its levels are evenly spaced plus one anharmonicity alpha.
    h = model.omega_q * n_a + 0.5 * model.alpha * (n_a @ n_a - n_a)
    h = h + model.omega_r * n_b
    if model.rwa:
        h = h + model.g * (a @ bdag + adag @ b)
    else:
        h = h + model.g * (a + adag) @ (b + bdag)
    if model.nonhermitian != 0.0:
        # A declared non-Hermitian correction.  Gate 2 must catch it.
        h = h + 1j * model.nonhermitian * n_a
    return h.astype(complex)


def drive_hamiltonian(model: QModel, levels_q: int | None = None,
                      levels_r: int | None = None) -> np.ndarray:
    ops = operators(model, levels_q, levels_r)
    return (model.drive_amp * (ops["a"] + ops["adag"])).astype(complex)


def jumps(model: QModel, levels_q: int | None = None,
          levels_r: int | None = None) -> list[tuple[str, np.ndarray, float]]:
    ops = operators(model, levels_q, levels_r)
    out: list[tuple[str, np.ndarray, float]] = []
    for bath in model.baths:
        base = ops["a"] if bath.mode == "q" else ops["b"]
        if bath.kind == "thermal":
            out.append((f"{bath.name}.down", base, float(bath.gamma_down)))
            out.append((f"{bath.name}.up", base.conj().T, float(bath.gamma_up)))
        else:
            n_op = ops["a_dag_a"] if bath.mode == "q" else ops["b_dag_b"]
            out.append((f"{bath.name}", n_op, float(bath.gamma_down)))
    return out


def liouvillian(model: QModel, levels_q: int | None = None,
                levels_r: int | None = None) -> np.ndarray:
    ops = operators(model, levels_q, levels_r)
    dim = ops["dim"]
    h = hamiltonian(model, levels_q, levels_r)
    eye = np.eye(dim)
    sup = -1j * (np.kron(eye, h) - np.kron(h.T, eye))
    for _, op, rate in jumps(model, levels_q, levels_r):
        if rate == 0.0:
            continue
        ldag_l = op.conj().T @ op
        sup = sup + rate * (
            np.kron(op.conj(), op)
            - 0.5 * np.kron(eye, ldag_l)
            - 0.5 * np.kron(ldag_l.T, eye)
        )
    return sup


def steady_state(model: QModel, levels_q: int | None = None,
                 levels_r: int | None = None) -> np.ndarray:
    ops = operators(model, levels_q, levels_r)
    dim = ops["dim"]
    sup = liouvillian(model, levels_q, levels_r)
    _, _, vh = np.linalg.svd(sup)
    vec = vh[-1].conj()
    rho = vec.reshape(dim, dim, order="F")
    rho = 0.5 * (rho + rho.conj().T)
    trace = np.trace(rho)
    if abs(trace) > 0:
        rho = rho / trace
    return rho


def drive_superoperator(model: QModel, levels_q: int | None = None,
                       levels_r: int | None = None) -> np.ndarray:
    ops = operators(model, levels_q, levels_r)
    dim = ops["dim"]
    eye = np.eye(dim)
    hd = drive_hamiltonian(model, levels_q, levels_r)
    return -1j * (np.kron(eye, hd) - np.kron(hd.T, eye))


def apply_liouvillian(model: QModel, rho: np.ndarray, t: float = 0.0,
                      levels_q: int | None = None,
                      levels_r: int | None = None) -> np.ndarray:
    h = hamiltonian(model, levels_q, levels_r)
    if model.drive_amp != 0.0:
        h = h + drive_hamiltonian(model, levels_q, levels_r) * np.cos(
            model.drive_omega * t)
    out = -1j * (h @ rho - rho @ h)
    for _, op, rate in jumps(model, levels_q, levels_r):
        if rate == 0.0:
            continue
        ldag_l = op.conj().T @ op
        out = out + rate * (op @ rho @ op.conj().T
                            - 0.5 * (ldag_l @ rho + rho @ ldag_l))
    return out


def integrate(model: QModel, t_final: float | None = None,
              dt: float | None = None, levels_q: int | None = None,
              levels_r: int | None = None,
              rho0: np.ndarray | None = None) -> np.ndarray:
    """RK4 on the vectorized master equation, with the drive as a fast term.

    The static generator is one superoperator matrix, so a step costs two
    matrix-vector products.  The drive is sampled at every step, which keeps
    the optical frequency resolved.
    """
    ops = operators(model, levels_q, levels_r)
    dim = ops["dim"]
    t_final = model.t_final if t_final is None else t_final
    dt = model.dt if dt is None else dt
    rho = np.zeros((dim, dim), dtype=complex)
    if rho0 is None:
        rho[0, 0] = 1.0
    else:
        rho = np.array(rho0, dtype=complex)
    sup = liouvillian(model, levels_q, levels_r)
    dsup = drive_superoperator(model, levels_q, levels_r)
    amp = model.drive_amp if model.drive_amp != 0.0 else 0.0
    omega = model.drive_omega
    steps = max(int(round(t_final / dt)), 1)
    h = t_final / steps
    vec = rho.reshape(-1, order="F")

    def rhs(state: np.ndarray, t: float) -> np.ndarray:
        out = sup @ state
        if amp != 0.0:
            out = out + math.cos(omega * t) * (dsup @ state)
        return out

    t = 0.0
    for _ in range(steps):
        k1 = rhs(vec, t)
        k2 = rhs(vec + 0.5 * h * k1, t + 0.5 * h)
        k3 = rhs(vec + 0.5 * h * k2, t + 0.5 * h)
        k4 = rhs(vec + h * k3, t + h)
        vec = vec + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t += h
    rho = vec.reshape(dim, dim, order="F")
    return 0.5 * (rho + rho.conj().T)


def excited_population(rho: np.ndarray, model: QModel,
                       levels_q: int | None = None,
                       levels_r: int | None = None) -> float:
    ops = operators(model, levels_q, levels_r)
    n_a = ops["a_dag_a"]
    return float(np.real(np.trace(n_a @ rho)))


def resonator_occupation(rho: np.ndarray, model: QModel,
                         levels_q: int | None = None,
                         levels_r: int | None = None) -> float:
    ops = operators(model, levels_q, levels_r)
    n_b = ops["b_dag_b"]
    return float(np.real(np.trace(n_b @ rho)))


def top_level_populations(rho: np.ndarray, model: QModel) -> tuple[float, float]:
    nq, nr = model.levels_q, model.levels_r
    diag = np.real(np.diag(rho)).reshape(nq, nr)
    return float(diag[-1, :].sum()), float(diag[:, -1].sum())


def trace_preservation_residual(model: QModel,
                                levels_q: int | None = None,
                                levels_r: int | None = None) -> float:
    """Trace of the generator applied to random states, relative to its scale."""
    ops = operators(model, levels_q, levels_r)
    dim = ops["dim"]
    sup = liouvillian(model, levels_q, levels_r)
    scale = float(np.max(np.abs(sup))) or 1.0
    rng = np.random.default_rng(11)
    worst = 0.0
    for _ in range(3):
        mat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = mat @ mat.conj().T
        rho = rho / np.trace(rho)
        rate = apply_liouvillian(model, rho, 0.0, levels_q, levels_r)
        worst = max(worst, abs(np.trace(rate)) / scale)
    return float(worst)


def expm(matrix: np.ndarray) -> np.ndarray:
    """Scaling and squaring with a Taylor series.  Small matrices only."""
    dim = matrix.shape[0]
    norm = float(np.max(np.sum(np.abs(matrix), axis=1)))
    squarings = 0
    if norm > 0.25:
        squarings = int(np.ceil(np.log2(norm / 0.25)))
    scaled = matrix / (2.0 ** squarings)
    term = np.eye(dim, dtype=complex)
    out = np.eye(dim, dtype=complex)
    for order in range(1, 18):
        term = term @ scaled / order
        out = out + term
    for _ in range(squarings):
        out = out @ out
    return out


def truncated(model: QModel, delta_levels: int = 2) -> QModel:
    return replace(model, levels_q=model.levels_q + delta_levels,
                   levels_r=model.levels_r + (1 if model.levels_r < 3 else 0))
