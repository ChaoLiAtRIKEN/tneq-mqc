"""PyTorch inference through the TNEQ 716ddf5 contraction strategy API."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy

import numpy as np
import opt_einsum as oe
from tneq_qc import (
    BornMachine,
    ContractionStrategy,
    QCTNHelper,
    TNTensor,
    register_contraction_strategy,
)
from tneq_qc.contractor.cotengra_strategy import assemble_global_einsum

from .engine import current_engine


class MQCStrategy(ContractionStrategy):
    """Use TNEQ's own graph wiring and send numerical contractions to MQC."""

    name = "mqc"

    def check_compatibility(self, qctn, shapes_info):
        return qctn.backend.get_backend_name() == "pytorch"

    def estimate_cost(self, qctn, shapes_info):
        equation, raw, *_ = assemble_global_einsum(qctn)
        _, info = oe.contract_path(
            equation, *(tuple(t.shape) for t in raw), shapes=True, optimize="greedy"
        )
        return float(info.opt_cost)

    def get_compute_function(self, qctn, shapes_info, backend, **kwargs):
        if backend.get_backend_name() != "pytorch":
            raise TypeError("The mqc strategy requires the PyTorch backend")
        torch = backend.torch

        def compute(cores_dict=None, circuit_states=None, measure_matrices=None, **kwargs):
            # EngineCommon caches this closure across checkpoint loads and
            # changes in batch layout. Resolve tensors, wiring and executor anew.
            equation, tensors, scale, log_scale, output = assemble_global_einsum(
                qctn, cores_override=cores_dict
            )
            if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
                raise RuntimeError(
                    "mqc is inference-only. Use torch.no_grad() for trained weights."
                )
            arrays = [backend.tensor_to_numpy(t) for t in tensors]
            value = current_engine().einsum(equation, *arrays)
            raw = torch.tensor(np.asarray(value), device=tensors[0].device)
            # TNEQ reserves the leading symbols a and b for batch dimensions.
            result = TNTensor(
                raw,
                scale=1.0 if scale is None else scale,
                log_scale=log_scale,
                has_batch=output.startswith(("a", "b")),
            )
            return backend.maybe_auto_scale(result)

        return compute


@contextmanager
def preserve_measurements(qctn):
    """Keep TNEQ's in-place measurement updates local to one inference call.

    At the pinned revision, EngineCommon snapshots the wrappers themselves.
    QCTN.__setitem__ mutates each wrapper, so a snapshot can also change.
    Substitute shallow copies and restore the original wrappers even on errors.
    """
    original = {
        key: qctn.cores_weights[key]
        for key, name in qctn.core_names.items()
        if name.startswith("mx.")
    }
    try:
        qctn.cores_weights.update({key: copy(t) for key, t in original.items()})
        yield qctn
    finally:
        qctn.cores_weights.update(original)


def _site_graph(n, bond, k):
    """Keep one gate per input core, with a single-output gate at the right end."""
    return QCTNHelper.mps(n + 1, bond_dim=bond, phys_dim=k).rsplit("\n", 1)[0]


def as_mps(model: BornMachine, engine=None):
    """Snapshot a TNEQ MPS Born machine with product input into an MPSBorn.

    Contract the product inputs into their gates on the host. A standard
    TNEQ chain exposes the final output with an identity core. Imported
    chains keep their final single-site gate. No dense wavefunction is formed.
    """
    from .born import MPSBorn

    if not isinstance(model, BornMachine) or model.backend.get_backend_name() != "pytorch":
        raise TypeError("Expected a PyTorch BornMachine")

    def arrays(module):
        for _, t in module.named_cores():
            if getattr(t, "has_batch", False):
                raise ValueError("as_mps requires unbatched input states and gates")
            yield model.backend.tensor_to_numpy(t) * getattr(t, "scale", 1.0)

    state = list(arrays(model._submodules["state"]))
    tn = model._submodules["tn"]
    gates = list(arrays(tn))
    if not state or not gates:
        raise ValueError("Initialize the BornMachine before sampling")
    n, k = len(state), state[0].size
    bond = gates[0].shape[-1]
    separate_last = tn.graph == _site_graph(n, bond, k)
    if not separate_last and tn.graph != QCTNHelper.mps(n, bond_dim=bond, phys_dim=k):
        raise ValueError("as_mps requires a QCTNHelper.mps or born_machine_from_mps graph")
    if n == 1:
        cores = [(state[0] @ gates[0]).reshape(1, k, 1)]
    else:
        cores = []
        for i, gate in enumerate(gates[: n - 1]):
            # Gate axes are (left input, fresh input, site output, right output).
            local = np.einsum("labc,a->lbc", gate, state[i + 1])
            if i == 0:
                local = np.einsum("l,lbc->bc", state[0], local)[None]
            cores.append(local)
        last = gates[-1] if separate_last else np.eye(k, dtype=cores[-1].dtype)
        cores.append(last[:, :, None])
    return MPSBorn(cores, engine=engine if engine is not None else current_engine())


register_contraction_strategy(MQCStrategy())
