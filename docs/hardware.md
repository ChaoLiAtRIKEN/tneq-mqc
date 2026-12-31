# MQC3 hardware interface

[中文速览](#中文速览)

Run `python examples/05_hardware/compile_circuit.py` after installing the package. The demo prepares two MQC3 1.0.0 job templates locally. It makes no connection, reads no credentials and submits nothing. The first template packs two products with two copies each into one 24-mode graph. The second preserves the original six-mode circuit example.

| Use case | Preparation | Readout |
|---|---|---|
| Calibrated matrix chain | `compile_calibrated`, then `prepare_graph` | Logical samples from `graph_samples`, then `decode_calibrated` |
| Several equal-shaped chains of two, three or four matrices | `compile_batch`, then `prepare_graph` | Logical samples from `graph_samples`, then `decode_batch` |
| Historical circuit interface | `compile_chain`, then `prepare` | Terminal covariance from `run`, then `decode` |

Keep job bytes private. Gate strengths can encode weights or input data.

## Prepare a calibrated graph offline

```python
import numpy as np
from mqc3.pb.mqc3_cloud.scheduler.v1.job_pb2 import Job
from tneq_mqc import HardwareExecutor, OpticalEngine, PathCalibration, compile_calibrated

a = np.array([[1.0, -0.5], [0.25, 0.0]])
b = np.array([[0.5, 0.25], [0.25, 1.0]])
snapshot = PathCalibration()
profile = PathCalibration(
    initial_variance=snapshot.initial_variance,
    variance_per_step=snapshot.variance_per_step,
    copies=2,
)
plan = compile_calibrated([a, b], profile, max_modes=100)
offline = HardwareExecutor(calibration=profile, shots=1024)
job = Job.FromString(offline.prepare_graph(plan.graph))
assert job.program.graph == plan.graph.proto()
print(plan.modes, plan.copies, plan.reference_steps)
print(plan.topology_sha256, plan.graph_sha256)

# Configure the same compiler for future engine calls. Execution remains disabled.
engine = OpticalEngine(executor=offline, max_modes=100, max_circuits=1)
```

The packaged profile is a **static snapshot**. No device query or fitting occurs. For a reproducible deployment, retain the profile values, gain limits (`first_peak`, `later_peak`), package versions and layout alongside the measurement record. Validate the parameters on separate workloads and check for drift.

### Fit a device-specific snapshot

Use `PathCalibration.fit(steps, variances, copies=2)` for a linear least-squares fit with an intercept. Use positive measured variances and at least two distinct nonnegative integer path lengths. Keep probe data separate from validation products. The [evaluation](qpu.md) and `benchmarks/qpu_verify.py` show the reference and write-path observations used for this release. The snapshot is a model of one physical setup. Recheck it after a placement, preparation or backend change.

### What to pin

- **Calibration layout** — Set `topology_sha256` on `PathCalibration` to the 64-character lowercase digest from a trusted calibration record. Include the record's variance and gain settings too. The compiler and the pinned executor both reject a different topology. This digest excludes CZ strengths so one layout can support different weights. Placement, batch size, copy count or a smaller final tile can change the layout. Preflight each distinct graph shape.
- **Exact graph** — `plan.graph_sha256` covers the entire deterministic graph protobuf including CZ gains. The decoder checks that the local graph still matches this digest. Keep the corresponding scale and exponent metadata with the plan because they are absent from the graph. The trusted transport must also check the executed graph against the requested graph and associate the returned data with the correct job and shot count. A `GraphResult` carries no graph identifier. Reject a missing or mismatched association even if the sample dimensions match.

Demo 09 uses its own offline preview to illustrate the pin check. Only a trusted external record establishes which topology was calibrated.

## What the optical path computes

For a real product of shape `(m,k) @ (k,n)`, each copy uses `m+k+n` logical modes. First-bank CZ gates couple references to intermediate modes. A phase rotation transfers the accumulated intermediate P quadratures to X before the next bank of CZ gates. The graph measures the reference X and target P quadratures. It also returns intermediate readouts for validation and diagnostics.

The calibration assumes independent, zero-mean noise increments on each reference path. Its variance after $t$ hops is

$$
V(t) = V_0 + t\nu.
$$

Here $V_0$ is `initial_variance` and $\nu$ is `variance_per_step`. The initial $+\pi/2$ rotation gives $X_{\rm out}=-P_{\rm in}$ for a reference. The compiler counts rotations, wiring and CZ interactions on the actual path, excluding initialization and measurement.

For a reference path of length $L$, the signal entering the first bank at hop $b$ has covariance $V(b)$ with the final measured reference. The compiler multiplies that CZ gain by $V(L)/V(b)$. Here $b$ counts the operations **before** the interaction. Inspect `plan.steps_before` and `plan.reference_steps` for these counts. Use `variance_per_step=0` for a control without this correction. The graph still uses per-bank normalization and endpoint decoding.

The compiler factors out powers of two and sets peak gate gains per bank. Let $e$ be a copy's total exponent and $s$ its gain scale, stored in `plan.exponents` and `plan.scales`. For $S$ shots, let $X$ and $Y$ denote the centered reference and target columns. The host computes

$$
\widehat C_{ij} = \frac{2^e}{s}
  \frac{\sum_{q=1}^S X_{qi}Y_{qj}}{\sum_{q=1}^S X_{qi}^2}.
$$

Only the two endpoints enter the numerical estimate. Each output sums over **shots** $q$ on the CPU. The contracted dimension $k$ is encoded by the gates. The host reads and validates every logical channel, stores an $S$ by `plan.modes` array and performs $O(Smn)$ work per copy for the endpoint cross-products. It also restores scales, averages copies and combines tiles. This work can dominate small products. The design establishes no speed advantage.

Centering removes constant offsets. The denominator normalizes each row using that reference's measured power. The model requires independent reference channels and stable transfer gains. Correlated noise, readout noise on the final reference, loss or gain drift can leave systematic bias. More shots reduce sampling fluctuations under independent sampling. They cannot fix a wrong variance model. MQC3 uses float32 gate parameters and measured values on the wire. Exact in-memory tests do not quantify device precision.

## Batching and budgets

`OpticalEngine()` defaults to the offline Gaussian simulator. The engine selects graph compilation when given a `HardwareExecutor` with a `PathCalibration`. The direct graph compiler accepts real matrices. The engine also lowers complex matrix pairs to real blocks using $m+2k+2n$ modes before tiling.

- `max_modes` ranges from 3 to 100. Larger products are tiled by the engine. A direct compile call requires the entire chain to fit. The separate physical layout limit is 101 local macronodes.
- With `pack_batch=True`, the engine can put several untiled broadcast products of the same shape into one graph. Use `pack_batch=False` to keep batch members separate. `copies` is a per-product upper bound. Each stacked real pair occupies $m+n+4$ layout rows, so row capacity can limit packing before the 100-mode limit. Chains of two or three matrices support replication and packing.
- To pack four-matrix chains, set `OpticalEngine(executor, pack_four_matrix_chains=True)` with a calibrated `HardwareExecutor` and `pack_batch=True`. Each chain uses a single copy. The default keeps the historical one-chain layout. For the classifier widths (1, 4, 4, 4, 1), 20 cases fit in groups of 7, 7 and 6, peaking at 98 modes. This layout has been checked with simulated graph measurements. Device accuracy and calibration for each group size still need validation. Longer chains use one copy per graph.
- `max_circuits` limits one binary product or fused segment across its batch and tiles. A chain or tensor network can make multiple calls. Review the total job and shot budget before enabling any transport. A budget overrun raises by default. Explicit `allow_fallback=True` permits a classical product in this case. Transport failures propagate as errors.
- `engine.stats.circuits` counts executions. `optical_blocks` includes copies. `total_shots` counts shots once per executed graph, even when many products share it. Multiple copies can share noise and do not guarantee independent draws.

Use `compile_batch` and `decode_batch` from `tneq_mqc.calibration` for explicit packing. The batch decoder returns shape `(batch_size, rows, columns)` after averaging each product's copies.

## Replay verified results

After verifying the job association, retain the original plan and binary `GraphResult`. This helper runs offline.

```python
from tneq_mqc.calibration import decode_batch
from tneq_mqc.hardware import graph_samples

def replay(plan, result_bytes, shots):
    samples = graph_samples(plan.graph, result_bytes, shots)
    return decode_batch(plan, samples)
```

The parser maps macronode IDs and their up (`m_b`) and left (`m_d`) channels to logical mode IDs. It checks width, requested readouts, duplicates, shot count and finite values. For a single product, `decode_calibrated(plan, samples)` returns a two-dimensional array. Decoding requires at least two shots and positive centered power per reference. `graph_covariance` and `run_graph` provide full covariances for diagnostics. The calibrated engine calls `sample_graph` to receive individual shots.

## Trusted transport boundary

[Run the preflight](../examples/05_hardware/run_qpu.py) with `python examples/05_hardware/run_qpu.py --shots 8192`. This compiles a single 3 × 3 matrix product locally and prints its graph digests. To submit that product, the operator must also pass both `--submit` and `--transport MODULE:FACTORY`. The named zero-argument factory must return the trusted callable described below. Check the bundled calibration snapshot against the device before using it. The example never retries a submission.

No transport is installed by default. `prepare_graph` and `prepare` build credential-free `job_pb2.Job` messages with state saving disabled and a 180-second execution timeout. They never submit. Calling a device method on a disabled executor raises.

1. A deployment provides the `tneq_mqc.hardware.Transport` callable, receiving binary job data and a keyword-only `credential`. Authenticate separately over a private connection. MQC3 1.0.0's standard submission request embeds a credential, which conflicts with this boundary.
2. Use `credential.reveal()` only while authenticating. Never log, persist, echo or serialize the value. The wrapper rejects pickling and expires after the call. The deployment is responsible for the adapter, any retained copies and its dependencies.
3. Only for approved execution, supply `MQC3_CLIENT_TOKEN` via the process environment using a secret manager. Both `enabled=True` and a trusted `transport` are required on `HardwareExecutor`. Keep simulation and benchmark processes isolated from credentials.
4. Verify exact program identity and job association before returning binary `GraphResult` or `CircuitResult` bytes. The executor makes one transport call per request and suppresses transport exception details. Resolve ambiguous failures through the deployment before retrying.

After matching the response to the submission, use `tneq_mqc.hardware.verified_graph_payload(job, response.compiled_graph, response.graph_result)` in the trusted adapter. It compares the graph including CZ strengths, width and shot count and returns the binary payload for the executor. Two acquisitions of an identical program still need separate job association checks. When available, pass the original graph result protobuf. The SDK's higher-level GraphResult normalizes each shot into a dictionary, so duplicate indices already collapsed by the SDK cannot be recovered by the parser.

### Historical circuit compatibility

`HardwareExecutor(calibration=None)` preserves the original circuit path. `compile_chain` builds a vacuum-model circuit with a beam splitter. `prepare(circuit)` serializes it and `lower_to_machinery(circuit)` previews greedy placement. On authorized execution, `run(circuit)` maps `CircuitResult` mode IDs into terminal measurement order and computes covariance with divisor $S-1$. The historical `tneq_mqc.decoder.decode` expects this covariance. MQC3 treats the circuit vacuum settings as simulation inputs. Physical reference variances can differ from the vacuum value. The graph and circuit readout conventions are incompatible. A calibrated executor rejects circuit preparation.

Run `python -m pytest tests/test_calibration.py tests/test_calibrated_physics.py tests/test_graph_transport.py tests/test_hardware.py tests/test_layout.py` for offline propagation, replay, malformed-input and mock transport checks. The [wire benchmark](benchmark.md) covers historical circuit serialization.

## 中文速览

运行 `python examples/05_hardware/compile_circuit.py` 可离线检查两种 MQC3 任务。第一个图把两组矩阵乘法各复制两份，共占 24 个逻辑模式。第二个任务保留旧版电路接口。示例无需账户，不读取密钥，也不提交任务。

校准参数来自静态记录。请从同一份可信校准记录中读取 `initial_variance`、`variance_per_step`、增益上限和 `topology_sha256`。编译器按实际光路的步数估计参考端方差，并据此调整第一组 CZ 门的增益。拓扑摘要允许 CZ 权重变化。传输层还须核对服务端实际执行的完整图、任务归属和 shots 数，单独的 `GraphResult` 无法证明这些信息。

`OpticalEngine` 最多使用 100 个逻辑模式。设置 `pack_batch=True` 可合并适合的批量乘法，`copies=2` 表示每组最多两份。四矩阵链默认沿用逐样本布局。额外开启 `pack_four_matrix_chains=True` 可以把多条独立的四矩阵链放入同一张图，每条链仅一份。该布局目前仅通过离线验证。图的行数、批大小和分块都可能影响实际布局。解码器只用参考端 X 和输出端 P 的测量值。CPU 仍需按 shots 计算中心化互相关、归一化并合并各分块。更多 shots 无法消除模型偏差，也不能据此推断硬件加速。

离线回放时先用 `graph_samples` 恢复逻辑模式顺序，再调用 `decode_calibrated` 或 `decode_batch`。旧版 `CircuitResult` 走原来的协方差解码路径。真机运行需要显式启用并提供可信传输层，凭据只通过独立进程的环境变量注入。
