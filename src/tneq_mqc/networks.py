"""Matrix networks for the optional PyTorch TNEQ integration."""

from contextlib import nullcontext
from itertools import pairwise

import numpy as np
import opt_einsum as oe
import torch
from tneq_qc import QCTN, BackendFactory, EngineCommon, TNTensor
from tneq_qc.contractor.cotengra_strategy import assemble_global_einsum

from .engine import OpticalEngine, use_engine


def _chain_graph(matrices):
    """Build an open QCTN. The first and last physical legs remain open."""
    arrays = [np.asarray(a) for a in matrices]
    if len(arrays) < 2 or any(a.ndim not in (2, 3) or not a.size for a in arrays):
        raise ValueError("Expected at least two nonempty matrices with at most one batch axis")
    if any(a.shape[-1] != b.shape[-2] for a, b in pairwise(arrays)):
        raise ValueError("Incompatible matrix chain dimensions")
    np.broadcast_shapes(*(a.shape[:-2] for a in arrays))
    dtype = np.result_type(*(a.dtype for a in arrays))
    if dtype.kind in "biu":
        dtype = np.dtype("float64")
    if dtype.name not in {"float32", "float64", "complex64", "complex128"}:
        raise TypeError("Expected real or complex matrices with single or double precision")

    names = [oe.get_symbol(i) for i in range(len(arrays))]
    if len(names) == 2:
        # TNEQ sorts cores by symbol, and the binary planner visits the last
        # operand first. Keep the physical banks in A @ B order for calibration.
        names.reverse()
    graph = f"-{arrays[0].shape[-2]}-" + "".join(
        f"{name}-{array.shape[-1]}-" for name, array in zip(names, arrays, strict=True)
    )
    backend = BackendFactory.create_backend("pytorch", device="cpu", dtype=dtype.name)
    # QCTN normally initializes random weights before we replace them.
    with torch.random.fork_rng(devices=[]):
        net = QCTN(graph, backend=backend)
    for name, array in zip(names, arrays, strict=True):
        tensor = torch.from_numpy(np.array(array, dtype=dtype, order="C", copy=True))
        net.cores_weights[name] = TNTensor(tensor, has_batch=array.ndim == 3)
    return net, names[0]


def contract_chain(matrices, *, strategy="mqc", engine: OpticalEngine | None = None):
    """Contract NumPy matrices through TNEQ and return (..., rows, columns).

    One leading batch dimension is optional. Use (1, d) and (d, 1) for
    boundary vectors. The MQC strategy uses the active engine by default.
    """
    net, first = _chain_graph(matrices)
    # TNEQ sorts the open symbols lexically. Recover their physical order
    # from the actual graph, including when both dimensions are equal.
    equation, *_ = assemble_global_einsum(net)
    lhs, output = equation.split("->")
    row = lhs.split(",")[net.cores.index(first)][-2]
    with torch.no_grad(), use_engine(engine) if engine is not None else nullcontext():
        value = EngineCommon(backend=net.backend, strategy=strategy).contract(net)
    result = (value.tensor * value.scale).numpy()
    return result if output[-2] == row else result.swapaxes(-1, -2)
