"""Logical placement and SDK serialization checks, without a device."""

from itertools import pairwise
from math import pi

import numpy as np
import pytest
from mqc3.graph import GraphRepr, ops

from tneq_mqc.layout import dense_graph, stacked_chains, stacked_graph


def _round_trip(graph):
    proto = graph.proto()
    restored = GraphRepr.construct_from_proto(
        type(proto).FromString(proto.SerializeToString(deterministic=True))
    )
    assert restored.proto() == proto
    assert restored.io_modes_dict() == graph.io_modes_dict()
    return restored


def _couplings(graph):
    result = {}
    for coord, (left, up, _, _) in graph.io_modes_dict().items():
        op = graph.get_operation(*coord)
        if isinstance(op, ops.ControlledZ):
            key = tuple(sorted((left, up)))
            assert key not in result
            result[key] = op.parameters[0]
    return result


@pytest.mark.parametrize(
    "widths,steps",
    [
        ((2, 2, 2), 5),
        ((3, 5, 4), 8),
        ((2, 3, 4, 5), 12),
        ((48, 1, 49), 4),  # All 101 rows fit exactly.
        ((1, 1, 98), None),  # Requires the SDK converter at 100 modes.
        ((2, 2, 2, 2, 2), None),
    ],
)
def test_dense_layers(widths, steps):
    banks = []
    expected = {}
    start = 0
    for rows, cols in pairwise(widths):
        bank = np.arange(rows * cols).reshape(rows, cols) / 64 - 0.5
        bank[0, 0] = 0
        banks.append(bank)
        for (i, j), value in np.ndenumerate(bank):
            expected[start + i, start + rows + j] = value
        start += rows
    graph = dense_graph(banks)
    assert graph.n_local_macronodes == 101
    if steps is not None:
        assert graph.n_steps == steps
    assert _couplings(graph) == expected
    assert _couplings(_round_trip(graph)) == expected
    assert len(graph.get_readout_macronode_indices()) == sum(widths)
    for mode in range(sum(widths)):
        path = graph.calc_mode_operations(mode)
        assert isinstance(path[0], ops.Initialization)
        assert path[0].parameters == [-pi / 2]
        assert isinstance(path[1], ops.PhaseRotation)
        assert path[1].parameters == [pi / 2]
        assert isinstance(path[-1], ops.Measurement)
        assert path[-1].parameters == [pi / 2 if mode < start else 0.0]
        turns = [op.parameters[0] for op in path[2:-1] if isinstance(op, ops.PhaseRotation)]
        assert turns == ([-pi / 2] if widths[0] <= mode < start else [])


def test_two_bank_readout_channels_and_in_place_gains():
    bank = np.ones((2, 2))
    graph = dense_graph([bank, bank])
    assert graph.proto() == stacked_graph([(bank, bank)]).proto()
    io = graph.io_modes_dict()
    assert [len(graph.calc_mode_operations(i)) - 2 for i in range(6)] == [3, 3, 6, 6, 3, 3]
    for i, index in enumerate([406, 407, 209, 310, 409, 410]):
        left, up, _, _ = io[graph.get_coord(index)]
        assert (left, up) == ((-1, i) if i in (2, 3) else (i, -1))
    graph.get_operation(2, 2).parameters[0] = 0.0
    graph.get_operation(6, 3).parameters[0] = -0.123456
    restored = _round_trip(graph)
    assert _couplings(restored)[0, 2] == 0.0
    assert _couplings(restored)[3, 5] == pytest.approx(-0.123456)
    assert np.all(bank == 1)


@pytest.mark.parametrize(
    "widths,count,steps", [((2, 2, 2), 12, 5), ((2, 2, 2, 2), 12, 8), ((3, 2, 4, 1), 9, 7)]
)
def test_vertical_stacks_are_disjoint(widths, count, steps):
    rng = np.random.default_rng(32)
    chains = [[rng.integers(-2, 3, shape) / 2 for shape in pairwise(widths)] for _ in range(count)]
    chains[0][-1].fill(0)
    graph = _round_trip(stacked_chains(chains))
    if len(widths) == 3:
        assert stacked_graph(chains).proto() == graph.proto()
    assert graph.n_steps == steps
    stride = sum(widths)
    height = widths[0] + widths[2] + 4
    assert len(graph.get_readout_macronode_indices()) == count * stride
    io = graph.io_modes_dict()
    expected = {}
    for group, chain in enumerate(chains):
        offset = group * stride
        single = dense_graph(chain)
        for (h, w), ports in single.io_modes_dict().items():
            if h < height:
                assert io[h + group * height, w] == tuple(
                    x + offset if x >= 0 else -1 for x in ports
                )
        for (i, j), gain in _couplings(single).items():
            expected[i + offset, j + offset] = gain
    assert _couplings(graph) == expected


def test_invalid_stacks():
    pair = (np.eye(2), np.eye(2))
    with pytest.raises(ValueError, match="pair"):
        stacked_graph([])
    with pytest.raises(ValueError, match="same shapes"):
        stacked_graph([pair, (np.eye(3), np.eye(3))])
    with pytest.raises(ValueError, match="101 rows"):
        stacked_graph([pair] * 13)
    with pytest.raises(ValueError, match="100 modes"):
        stacked_graph([(np.ones((1, 32)), np.ones((32, 1)))] * 3)
    triple = (*pair, np.eye(2))
    with pytest.raises(ValueError, match="pair"):
        stacked_graph([triple])
    with pytest.raises(ValueError, match="two through four"):
        stacked_chains([(*pair, *triple)])
    with pytest.raises(ValueError, match="same shapes"):
        stacked_chains([triple, pair])
    with pytest.raises(ValueError, match="same shapes"):
        stacked_chains([triple, (*pair, np.ones((2, 1)))])
    with pytest.raises(ValueError, match="100 modes"):
        stacked_chains([triple] * 13)
    with pytest.raises(ValueError, match="101 rows"):
        stacked_chains([(np.ones((3, 1)), np.ones((1, 4)), np.ones((4, 1)))] * 10)


@pytest.mark.parametrize(
    "banks",
    [
        [np.eye(2)],
        [np.eye(2), np.eye(3)],
        [np.ones((2, 0)), np.ones((0, 2))],
        [np.eye(2), np.ones(2)],
        [np.eye(2, dtype=complex), np.eye(2)],
        [np.ones((1, 1)), np.array([[np.nan]])],
        [np.ones((1, 99)), np.ones((99, 1))],
    ],
)
def test_invalid_banks(banks):
    with pytest.raises(ValueError):
        dense_graph(banks)
