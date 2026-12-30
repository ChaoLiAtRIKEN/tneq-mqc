"""Reproducible optical workloads and independent NumPy answers.

Calling cases() or references() makes no submissions. Each callable accepts
an engine supplied by the caller. Use max_modes=12 to exercise the tiled case.
"""

from functools import partial

import numpy as np

from tneq_mqc import MPSBorn

DEFAULT_SEED = 20261230
_EQUATIONS = {
    "tensor": "ijk,jkl->li",
    "batch": "bij,bjk->bik",
    "fusion": "ab,bc,cd->ad",
}
_OUTCOME = (0, 1, 0)


def _inputs(seed):
    rng = np.random.default_rng(seed)

    def draw(*shape):
        return rng.uniform(-1, 1, shape)

    data = {
        "original": (
            np.array([[1.0, -0.5], [0.5, 1.0]]),
            np.array([[0.75, -0.25], [0.25, 1.0]]),
        ),
        **{f"dense{n}": (draw(n, n), draw(n, n)) for n in (4, 8, 16)},
        "rect": (draw(6, 8), draw(8, 4)),
        "tensor": (draw(2, 3, 4), draw(3, 4, 5)),
        "complex": tuple(draw(3, 3) + 1j * draw(3, 3) for _ in range(2)),
        "batch": (draw(4, 3, 3), draw(1, 3, 3)),
        "fusion": (draw(4, 4), draw(4, 4), draw(4, 4)),
        "sparse": (np.eye(4), np.eye(4)[[2, 0, 3, 1]] * np.array([1, -1, -1, 1])[:, None]),
    }
    prefix = draw(8, 2)
    prefix /= np.linalg.norm(prefix, axis=1, keepdims=True)
    data["born"] = (prefix, draw(1, 2, 2), draw(2, 2, 2), draw(2, 2, 1))

    # Equal signs at both ends of a bond keep the scalar forward amplitude
    # well-conditioned for every seed, without selecting outcomes after a draw.
    sign = np.array([1.0, -1.0])
    data["mps"] = (
        rng.uniform(0.25, 1, (1, 2, 2)) * sign,
        rng.uniform(0.25, 1, (2, 2, 2)) * sign[:, None, None] * sign,
        rng.uniform(0.25, 1, (2, 2, 1)) * sign[:, None, None],
    )
    data["tiled"] = (draw(5, 6), draw(6, 4))
    return data


def _evaluate(name, inputs, engine):
    if name == "born":
        prefix, *cores = inputs
        output = MPSBorn(cores, engine).prefix_step(prefix, 1)
    elif name == "mps":
        output = MPSBorn(inputs, engine).forward(_OUTCOME)
    elif name in _EQUATIONS:
        output = engine.einsum(_EQUATIONS[name], *inputs)
    else:
        output = engine.matmul(*inputs)
    return np.asarray(output)


def cases(seed=DEFAULT_SEED):
    """Return a name-to-callable mapping, generating inputs without scoring them."""
    return {name: partial(_evaluate, name, inputs) for name, inputs in _inputs(seed).items()}


def _reference(name, inputs):
    if name == "born":
        prefix, _, middle, last = inputs
        # Independently right-orthogonalize the suffix. The first core does
        # not enter the middle site's gauge, and positive scales cancel in Q.
        _, carry = np.linalg.qr(last[:, :, 0].T)
        block = np.einsum("ijk,lk->ijl", middle, carry)
        q, _ = np.linalg.qr(block.reshape(2, 4).T)
        return np.einsum("si,ijk->sjk", prefix, q.T.reshape(2, 2, 2))
    if name == "mps":
        amplitudes = np.einsum("aib,bjc,ckd->ijk", *inputs)
        return amplitudes[_OUTCOME]
    if name == "tensor":
        return np.tensordot(*inputs, axes=([1, 2], [0, 1])).T
    if name == "fusion":
        a, b, c = inputs
        return a @ b @ c
    a, b = inputs
    return a @ b


def references(seed=DEFAULT_SEED):
    """Regenerate operands and evaluate with NumPy alone."""
    return {name: np.asarray(_reference(name, arrays)) for name, arrays in _inputs(seed).items()}


def stress_inputs(seed=DEFAULT_SEED):
    """A 99-mode dense product and an 88-prefix Born contraction, generated separately."""
    rng = np.random.default_rng([seed, 33])
    dense = (rng.uniform(-1, 1, (33, 33)), rng.uniform(-1, 1, (33, 33)))
    prefix = rng.normal(size=(88, 2))
    prefix /= np.linalg.norm(prefix, axis=1, keepdims=True)
    born = (prefix, *_inputs(seed)["born"][1:])
    return {"dense33": dense, "born88": born}


def stress_cases(seed=DEFAULT_SEED):
    return {
        name: partial(_evaluate, "born" if name == "born88" else name, inputs)
        for name, inputs in stress_inputs(seed).items()
    }


def stress_references(seed=DEFAULT_SEED):
    return {
        name: _reference("born" if name == "born88" else name, inputs)
        for name, inputs in stress_inputs(seed).items()
    }
