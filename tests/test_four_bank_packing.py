"""Four-bank routing and offline hardware-wire checks."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest
from mqc3.graph import GraphRepr
from mqc3.machinery import MachineryRepr
from mqc3.pb.mqc3_cloud.program.v1 import graph_pb2
from test_calibrated_physics import graph_samples as exact_samples

from tneq_mqc import HardwareExecutor, OpticalEngine, PathCalibration
from tneq_mqc.calibration import capacity, compile_batch, decode_batch
from tneq_mqc.hardware import graph_samples, verified_graph_payload


@pytest.mark.parametrize("widths,count", [((1, 4, 4, 4, 1), 7), ((4, 1, 5, 2, 1), 6)])
def test_packed_four_round_trip(widths, count):
    rng = np.random.default_rng(15)
    chains = [[rng.normal(size=(a, b)) for a, b in pairwise(widths)] for _ in range(count)]
    profile = PathCalibration()
    assert capacity(widths, 100) == count
    with pytest.raises(ValueError, match="capacity"):
        compile_batch([*chains, chains[0]], profile)
    plan = compile_batch(chains, profile)
    assert plan.copies == 1 and plan.modes == sum(widths) * count
    graph = GraphRepr.construct_from_proto(plan.graph.proto())
    assert len(MachineryRepr.from_graph_repr(graph).readout_macronode_indices) == plan.modes
    samples = exact_samples(replace(plan, graph=graph), profile)
    job = HardwareExecutor(calibration=profile, shots=len(samples)).prepare_graph(plan.graph)
    # Encode every synthetic shot using actual graph routing and float32 wire values.
    response = graph_pb2.GraphResult(n_local_macronodes=graph.n_local_macronodes)
    routing = graph.io_modes_dict()
    for row in samples:
        shot = response.measured_vals.add()
        for index in graph.get_readout_macronode_indices():
            left, up, *_ = routing[graph.get_coord(index)]
            shot.measured_vals.add(
                index=index, m_b=row[up] if up >= 0 else 0, m_d=row[left] if left >= 0 else 0
            )
    raw = verified_graph_payload(job, graph, response)
    observed = graph_samples(plan.graph, raw, len(samples))
    target = np.stack([np.linalg.multi_dot(c) for c in chains])
    np.testing.assert_allclose(decode_batch(plan, observed), target, rtol=1e-6, atol=1e-6)


def test_four_matrix_packing_is_opt_in(monkeypatch):
    from tneq_mqc import engine

    plans = []

    def capture(*args, **kwargs):
        plan = compile_batch(*args, **kwargs)
        plans.append(plan)
        return plan

    def acquire(self, graph):
        assert plans[-1].graph is graph
        return exact_samples(plans[-1], self.calibration)

    monkeypatch.setattr(engine, "compile_batch", capture)
    monkeypatch.setattr(HardwareExecutor, "sample_graph", acquire)
    rng = np.random.default_rng(16)
    layers = [rng.normal(size=(20, m, n)) for m, n in [(1, 4), (4, 4), (4, 4), (4, 1)]]
    executor = HardwareExecutor(calibration=PathCalibration(), shots=8192)
    for opts, expected in [({}, [1] * 20), ({"pack_four_matrix_chains": True}, [7, 7, 6])]:
        plans.clear()
        optical = OpticalEngine(executor, **opts)
        actual = optical.einsum("agc,acd,ade,aef->afg", *layers)
        np.testing.assert_allclose(actual, np.einsum("agc,acd,ade,aef->afg", *layers), atol=1e-12)
        assert [p.batch_size for p in plans] == expected
        assert optical.stats.circuits == len(expected)
        assert optical.stats.peak_modes == 14 * max(expected)
        assert optical.stats.total_shots == 8192 * len(expected)
        assert optical.stats.optical_blocks == 20 and optical.stats.optical_products == 60
