"""Integration tests against the pinned TNEQ checkout and PyTorch."""

from itertools import product

import numpy as np
import pytest

import tneq_mqc as mqc

tq = pytest.importorskip("tneq_qc")
torch = pytest.importorskip("torch")
as_mps = mqc.strategy.as_mps
preserve_measurements = mqc.strategy.preserve_measurements


@pytest.fixture
def backend():
    return tq.BackendFactory.create_backend("pytorch", device="cpu", dtype="complex128")


@pytest.fixture
def optical():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        engine = mqc.OpticalEngine()
        with mqc.use_engine(engine):
            yield engine


def born(backend, sites=2, bond=2):
    graph = tq.QCTNHelper.mps(sites, bond_dim=bond, phys_dim=2)
    return tq.BornMachine(graph, 2, backend=backend).auto_init(orthogonal=True)


def effective(tensor):
    return tensor.tensor * tensor.scale


def measurements(backend, names, sequence):
    projectors = np.eye(2)
    return {
        name: backend.convert_to_tensor(np.diag(projectors[value]))
        for name, value in zip(names, sequence)
    }


@pytest.mark.parametrize("dtype", ["float32", "float64", "complex64", "complex128"])
def test_open_graph_registration_and_autograd_guard(dtype, optical):
    backend = tq.BackendFactory.create_backend("pytorch", device="cpu", dtype=dtype)
    net = tq.QCTN(tq.QCTNHelper.mps(3, bond_dim=2), backend=backend).auto_init()
    classic = tq.EngineCommon(backend=backend, strategy="einsum_default")
    engine = tq.EngineCommon(backend="pytorch", strategy="mqc")
    result = engine.contract(net)
    assert net._compiled_strategy_mqc["strategy_name"] == "mqc"
    assert optical.stats.circuits > 0
    assert isinstance(result, tq.TNTensor) and not result.has_batch
    expected = effective(classic.contract(net))
    torch.testing.assert_close(effective(result), expected)

    net[net.cores[0]].requires_grad_(True)
    with pytest.raises(RuntimeError, match="inference-only"):
        engine.contract(net)
    with pytest.raises(RuntimeError, match="inference-only"):
        engine.contract_for_gradient(net, target=1.0, loss="nll")
    with torch.no_grad():
        torch.testing.assert_close(effective(engine.contract(net)), expected)


def test_cache_resolves_current_engine_batch_and_scale(backend, optical):
    model = born(backend)
    net = model.build()
    engine = tq.EngineCommon(backend, "mqc")
    tt = net[model.mx_core_names[0]]
    first = engine.contract(net)
    assert first.shape == () and not first.has_batch
    other = mqc.OpticalEngine()
    before = optical.stats.circuits
    with mqc.use_engine(other), preserve_measurements(net):
        batch = torch.stack([tt.tensor, 0.5 * tt.tensor])
        net[model.mx_core_names[0]] = tq.TNTensor(batch, scale=3.0, has_batch=True)
        result = engine.contract(net)
        assert result.has_batch and result.shape == (2,)
        assert result.scale == pytest.approx(3.0 * first.scale)
        assert result.log_scale == pytest.approx(np.log(3.0) + first.log_scale)
        torch.testing.assert_close(
            effective(result), effective(first) * torch.tensor([3, 1.5], dtype=tt.dtype)
        )
    assert net[model.mx_core_names[0]] is tt
    assert other.stats.circuits > 0 and optical.stats.circuits == before
    torch.testing.assert_close(effective(engine.contract(net)), effective(first))


def test_native_checkpoint_replaces_weights_after_compilation(tmp_path, backend, optical):
    pytest.importorskip("safetensors")
    graph = tq.QCTNHelper.mps(3, bond_dim=2)
    net = tq.QCTN(graph, backend=backend).auto_init()
    engine = tq.EngineCommon(backend, "mqc")
    before = effective(engine.contract(net))
    source = tq.QCTN(graph, backend=backend).auto_init()
    path = tmp_path / "weights.safetensors"
    source.save_cores(path, metadata={"epoch": "7"})
    assert net.load_cores(path)["epoch"] == "7"
    after = effective(engine.contract(net))
    expected = tq.EngineCommon(backend, "einsum_default").contract(source)
    assert not torch.allclose(before, after)
    torch.testing.assert_close(after, effective(expected))
    assert optical.stats.circuits > 0


def test_born_probabilities_and_conjugation(backend, optical):
    model = born(backend)
    net = model.build()
    engine = tq.EngineCommon(backend, "mqc")
    names = model.mx_core_names
    # State |00> selects the first row of a single two-site complex gate.
    expected = effective(net["tn.a"])[0, 0].abs().square()
    assert effective(net["tn.a"]).imag.abs().max() > 0
    total = 0.0
    for pair in product(range(2), repeat=2):
        mx = measurements(backend, names, pair)
        with preserve_measurements(net):
            value = engine.full_probability(net, mx)
        assert value == pytest.approx(expected[pair].item(), abs=1e-10)
        total += value
        with preserve_measurements(net):
            assert engine.calculate_probability(net, mx) == pytest.approx(value)
    assert total == pytest.approx(1.0, abs=1e-9)
    with preserve_measurements(net):
        one = measurements(backend, names[:1], [1])
        marginal = engine.marginal_probability(net, one)
        assert marginal == pytest.approx(expected[1].sum().item(), abs=1e-10)
        with pytest.raises(ValueError, match="missing"):
            engine.full_probability(net, one)
    assert optical.stats.circuits > 0


@pytest.mark.parametrize("discrete", [False, True])
def test_native_conditional_sampling_matches_pinned_engine(backend, optical, discrete):
    model = born(backend)
    net = model.build()
    original = {key: net[key].tensor for key in model.mx_core_names}

    def draw(strategy):
        engine = tq.EngineCommon(backend, strategy)
        with preserve_measurements(net):
            if discrete:
                generator = tq.DiscreteDataGenerator(backend)
                state = np.random.get_state()
                try:
                    np.random.seed(5)
                    return engine.sample_discrete(net, generator, model.mx_core_names, 4)
                finally:
                    np.random.set_state(state)
            torch.manual_seed(5)
            return engine.sample(
                net,
                tq.DataGenerator(backend, mx_K=2),
                model.mx_core_names,
                4,
                bounds=(-2.0, 2.0),
                grid_size=11,
            )

    expected = draw("einsum_default")
    actual = draw("mqc")
    assert actual.shape == (4, 2)
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-9)
    assert all(net[key].tensor is value for key, value in original.items())
    assert optical.stats.circuits > 0


def test_legacy_inverse_cdf_against_engine(backend, optical, monkeypatch):
    from tneq_mqc.born import inverse_cdf

    model = born(backend)
    net = model.build()
    net["tn.a"] = tq.TNTensor(torch.eye(4, dtype=torch.complex128).reshape(2, 2, 2, 2))
    uniforms = torch.tensor([0.01, 0.4, 0.8], dtype=torch.float32)
    monkeypatch.setattr(backend, "rand", lambda size, dtype: uniforms[:, None])
    engine = tq.EngineCommon(backend, "mqc")
    actual = engine.sample(
        net,
        tq.DataGenerator(backend, mx_K=2),
        model.mx_core_names[:1],
        3,
        bounds=(-1.0, 1.0),
        grid_size=5,
    )
    grid = np.linspace(-1, 1, 5)
    normal = np.exp(-0.5 * grid**2) / np.sqrt(2.0 * np.pi)
    density = np.broadcast_to(normal, (3, 5))
    legacy = inverse_cdf(grid, density, uniforms.numpy(), legacy=True)
    corrected = inverse_cdf(grid, density, uniforms.numpy())
    np.testing.assert_allclose(actual[:, 0].numpy(), legacy, atol=1e-9)
    assert legacy[0] < -1 <= corrected[0]
    assert optical.stats.circuits > 0


@pytest.mark.parametrize(("sites", "bond"), [(1, 2), (2, 2), (3, 2), (4, 4)])
def test_mps_bridge_matches_native_probability(backend, optical, sites, bond):
    model = born(backend, sites, bond)
    tn = model._submodules["tn"]
    tn[tn.cores[0]] = tq.TNTensor(tn[tn.cores[0]])
    tn[tn.cores[0]].scale_with(0.25)
    net = model.build()
    bits = tuple(i % 2 for i in range(sites))
    engine = tq.EngineCommon(backend, "einsum_default")
    norm = engine.marginal_probability(net, {})
    full = engine.full_probability(net, measurements(backend, model.mx_core_names, bits))
    fast = as_mps(model)
    assert fast.full_probability(bits) == pytest.approx(full / norm, abs=1e-9)
    if sites > 1:
        assert optical.stats.circuits > 0


def test_custom_strategy_example_has_only_one_core(backend, optical):
    graph = tq.QCTNHelper.generate_example_graph(n=2, graph_type="mps", dim_char="2")
    net = tq.QCTN(graph, backend=backend).auto_init()
    native = tq.EngineCommon(backend, "einsum_default").contract(net)
    result = tq.EngineCommon("pytorch", "mqc").contract(net)
    torch.testing.assert_close(effective(result), effective(native))
    assert optical.stats.circuits == 0  # Open-leg permutation with no products.


def test_measurement_restoration_after_error(backend, optical):
    model = born(backend)
    net = model.build()
    name = model.mx_core_names[0]
    original = net[name]
    data = original.tensor
    with pytest.raises(RuntimeError, match="aborted"), preserve_measurements(net):
        net[name] = tq.TNTensor(torch.zeros((5, 2, 2)), has_batch=True)
        raise RuntimeError("aborted")
    assert net[name] is original and net[name].tensor is data
    assert not net[name].has_batch


def test_native_gate_checkpoint_to_fast_sampler(tmp_path, backend, optical):
    pytest.importorskip("safetensors")
    model = born(backend)
    gates = model._submodules["tn"]
    gate = gates.cores[0]
    gates[gate] = tq.TNTensor(torch.eye(4, dtype=torch.complex128).reshape(2, 2, 2, 2))
    first = as_mps(model)
    path = tmp_path / "gate.safetensors"
    gates[gate] = tq.TNTensor(gates[gate].tensor.flip((2, 3)), scale=0.5)
    gates.save_cores(path)
    reloaded = born(backend)
    reloaded._submodules["tn"].load_cores(path)
    second = as_mps(reloaded)
    assert first.forward((0, 0)) == pytest.approx(1)
    assert second.forward((1, 1)) == pytest.approx(0.5)
    np.testing.assert_array_equal(second.sample_discrete(8, seed=5), np.ones((8, 2)))
    assert optical.stats.circuits > 0


def test_strategy_depends_on_homodyne_correlations(backend, optical):
    class Uncorrelated(mqc.GaussianSimulator):
        def run(self, circuit):
            return np.diag(np.diag(super().run(circuit)))

    combined = born(backend).build()
    engine = tq.EngineCommon(backend, "mqc")
    assert effective(engine.contract(combined)).item() == pytest.approx(1.0)
    with mqc.use_engine(mqc.OpticalEngine(executor=Uncorrelated())) as altered:
        assert effective(engine.contract(combined)).item() == pytest.approx(0.0)
        assert altered.stats.circuits > 0


@pytest.mark.parametrize(
    "widths,options,circuits,peak,fused",
    [
        ([1] + [8] * 12 + [1], {}, 1, 98, 12),
        ([2] * 50, {}, 1, 100, 48),
        ([2] * 51, {}, 2, 100, 48),
        ([2] * 50, {"fusion_depth": 8}, 6, 20, 8),
    ],
)
def test_native_matrix_chain_fusion(widths, options, circuits, peak, fused):
    from string import ascii_lowercase, ascii_uppercase

    # TNEQ sorts core names and output symbols independently of graph order.
    names = (ascii_uppercase + ascii_lowercase)[: len(widths) - 1]
    graph = f"-{widths[0]}-" + "".join(
        f"{name}-{width}-" for name, width in zip(names, widths[1:], strict=True)
    )
    backend = tq.BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
    net = tq.QCTN(graph, backend=backend)
    rng = np.random.default_rng(42)
    arrays = []
    for name, left, right in zip(names, widths[:-1], widths[1:], strict=True):
        if left == right == 2:
            matrix = np.array([[1.0, np.exp(-4)], [np.exp(-4), 1.0]])
        else:
            matrix = rng.normal(size=(left, right)) / np.sqrt(left)
        arrays.append(matrix)
        net.cores_weights[name] = tq.TNTensor(torch.tensor(matrix))

    optical = mqc.OpticalEngine(**options)
    with torch.no_grad(), mqc.use_engine(optical):
        result = tq.EngineCommon(backend=backend, strategy="mqc").contract(net)
    np.testing.assert_allclose(effective(result).numpy(), np.linalg.multi_dot(arrays), atol=1e-12)
    assert net._compiled_strategy_mqc["strategy_name"] == "mqc"
    stats = optical.stats
    assert (stats.circuits, stats.peak_modes, stats.max_fused_products) == (circuits, peak, fused)
    assert stats.optical_products == len(arrays) - 1
    assert stats.classical_fallbacks == 0
