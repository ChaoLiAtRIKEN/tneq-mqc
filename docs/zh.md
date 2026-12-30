# tneq_mqc 中文使用指南

本项目用 MQC3 的光学电路计算张量收缩，支持 TNEQ 的 PyTorch 推断接口。默认在本地仿真，无需硬件账户。已验证的版本为 Python 3.12.13、NumPy 2.2.6、MQC3 1.0.0 和 TNEQ 716ddf5。

## 安装与首次运行

在项目根目录执行下列命令。请先将环境变量 `MQC3_SDK` 指向 MQC3 1.0.0 的源码目录或 wheel 文件。环境中已有该版本时可以跳过 SDK 安装。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install "$MQC3_SDK"
python -m pip install -e '.[dev]'
python examples/01_matrix_multiplication.py
python examples/06_continuous_sampling.py
```

使用 TNEQ 时，需要单独检出固定版本并把源码目录加入 Python 搜索路径。已有检出时跳过克隆步骤。每次开启新终端后重新激活环境并设置 `PYTHONPATH`。

```bash
python -m pip install -e '.[tneq,dev]'
git clone https://github.com/minogame/tneq-qc.git .deps/tneq-qc
git -C .deps/tneq-qc checkout 716ddf520a70b265be2a8fccb5d4619c137725b7
export PYTHONPATH="$PWD/.deps/tneq-qc${PYTHONPATH:+:$PYTHONPATH}"
python examples/tneq_inference.py
```

## 从 TNEQ 调用

```python
import tneq_mqc
from tneq_qc import BackendFactory, EngineCommon, QCTN, QCTNHelper

backend = BackendFactory.create_backend("pytorch", device="cpu", dtype="float64")
qctn = QCTN(QCTNHelper.mps(3, bond_dim=2), backend=backend).auto_init()
engine = EngineCommon(backend="pytorch", strategy="mqc")
result = engine.contract(qctn)
print(result.tensor * result.scale)
print(tneq_mqc.current_engine().stats)
```

原生接口支持 `calculate_probability`、`full_probability`、`marginal_probability`、`sample` 和 `sample_discrete`。在固定版本中，测量张量的原地更新可能保留到下一次调用。复用网络时，用 `with preserve_measurements(combined):` 分别包裹每次调用。加载原生训练权重前，先建立和训练时相同的图。通过 `load_cores` 读入后重新构建组合图。若模型权重需要梯度，推断时使用 `torch.no_grad()`。详见[完整示例](tneq.md)。

## 连续采样和离散采样

```python
from tneq_mqc import MPSBorn, OpticalEngine, FiniteShotSimulator
from tneq_mqc.born import example_cores

model = MPSBorn(example_cores())
print(model.full_probability((0, 0, 1, 1)))
print(model.marginal_probability({0: 0, 3: 0}))
print(model.sample_discrete(88, seed=7)[:3])
print(model.sample(88, seed=7, grid_size=501)[:3])

sampled = OpticalEngine(FiniteShotSimulator(8192, seed=42))
noisy = MPSBorn(example_cores(), engine=sampled)
print(noisy.sample_discrete(88, seed=7)[:3])
print(sampled.stats)
```

MPS 核的轴顺序为左键、物理指标、右键，两端的外部键维数均为 1。模型先在 CPU 上做 QR 正交化，再将一批前缀合并为矩阵送入光路。每个位置只需对该批前缀做一次收缩，主机就能复用条件密度矩阵计算整张概率网格。极小概率建议使用 `log_probability`。TNEQ 原生逆 CDF 插值可能外推到网格外，独立采样器默认积分分段线性密度。设置 `legacy=True` 可对照原版插值规则。

## 训练示例和检查点

```bash
python examples/train_mps.py trained.npz
python examples/04_born_probability.py trained.npz
python examples/07_discrete_sampling.py trained.npz
```

训练脚本仅用经典方法和合成数据。用 `MPSBorn.load("trained.npz")` 读取生成的权重。已有标准 TNEQ 链式 BornMachine 时，可通过 `from tneq_mqc.strategy import as_mps` 和 `as_mps(model)` 建立快照。权重更新后要重新生成快照。V2 禁用光学反向传播。

## 容量、误差与硬件

- 默认最多使用 100 个逻辑模式。超限时分块计算，再将结果相加。链式乘法默认最多融合 8 次，实际深度受模式数限制。
- 当物理维数和键维数均为 2 时，88 个实数前缀需要 94 个模式，复数需要 100 个。对于本次示例，8,192 shots 时实数批次的平均条件 TV 误差为 0.0376。单个前缀的误差可能更大。详见[仿真报告](benchmark.md)。
- 只有显式设置 `max_circuits` 并启用 `allow_fallback=True` 才会在超预算时调用经典矩阵乘法。覆盖率的分母是请求的矩阵乘法数，预处理、局部测量和随机抽样另计。
- `python examples/09_hardware.py` 仅做离线编译和布局检查。真机接口需要独立的认证传输层。[真机评估](qpu.md)列出各项实测误差和限制。
- 使用 `python -m pytest -q` 运行测试。[复现说明](../benchmarks/README.md)包含 CPU、GPU 和 Slurm 命令。

## 0.3.0 的真机路径

```python
import numpy as np
from tneq_mqc import HardwareExecutor, PathCalibration, compile_calibrated

profile = PathCalibration(copies=2)
a = np.array([[1., -.5], [.5, 1.]])
b = np.array([[.75, -.25], [.25, 1.]])
plan = compile_calibrated([a, b], profile)
device = HardwareExecutor(shots=8192, calibration=profile)
job = device.prepare_graph(plan.graph)
print(plan.modes, plan.graph.n_steps, plan.topology_sha256)
```

上例只生成图任务。部署时在 `HardwareExecutor` 中另外传入 `enabled=True` 和经核准的 `transport`，再把它交给 `OpticalEngine`。未提供 `calibration` 时沿用旧版真空解码，该模型在实测中出现过较大系统偏差。硬件接口的校准、凭据边界和读数顺序见[硬件指南](hardware.md#中文速览)。

`copies` 指每组乘法的副本上限。多副本与多个独立输入共享模式预算。批量优先时可减小副本数，用 `engine.batch_capacity(m, k, n)` 查询一次能排入多少组相同形状的实数乘法。对复数输入传入 `complex_input=True`。若两个矩阵需要分块，返回 0。单次调用的 `max_circuits` 预算与整个应用的任务总数不同。

运行 `python benchmarks/qpu_verify.py` 可以离线检查公开的合成输入、图摘要和输出误差。报告内给出真机效果、负对照与主机工作量。默认不会读取历史任务或访问硬件。
