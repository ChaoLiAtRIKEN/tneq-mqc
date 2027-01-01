# tneq_mqc 中文使用指南

本项目用 MQC3 的光学电路计算张量收缩，支持 TNEQ 的 PyTorch 推断接口。默认在本地仿真，无需硬件账户。已验证的版本为 Python 3.12.13、NumPy 2.2.6、MQC3 1.0.0 和 TNEQ 716ddf5。

## 安装与首次运行

使用 Python 3.10 或更高版本。下载并解压源码，或克隆仓库后，在项目根目录执行以下命令。示例适用于 macOS 和 Linux。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt .
python examples/01_getting_started/matrix_multiplication.py
python examples/03_born_machine/continuous_sampling.py
```

[依赖文件](../requirements.txt)会从 GitHub 下载固定版本的 MQC3 1.0.0 源码。如果环境中已有该版本的 SDK，安装命令可以简化为 `python -m pip install .`。[示例索引](../examples/README.md)按入门、光学计算、Born Machine、应用和硬件分组。上面两个示例均可离线运行，无需令牌、PyTorch 或 TNEQ 源码。

第一个示例使用 7 个光学模式。理想仿真结果应与下面的 NumPy 参考矩阵一致，随后还会输出 8,192 shots 的有限采样结果。

```text
[[ 0.     2.    -1.   ]
 [ 0.625 -0.75   2.25 ]]
```

## 从 TNEQ 调用（可选）

使用 TNEQ 时，需要单独检出固定版本并把源码目录加入 Python 搜索路径。已有检出时跳过克隆步骤。每次开启新终端后重新激活环境并设置 `PYTHONPATH`。

```bash
python -m pip install -e '.[tneq,dev]'
git clone https://github.com/minogame/tneq-qc.git .deps/tneq-qc
git -C .deps/tneq-qc checkout 716ddf520a70b265be2a8fccb5d4619c137725b7
export PYTHONPATH="$PWD/.deps/tneq-qc${PYTHONPATH:+:$PYTHONPATH}"
python examples/01_getting_started/tneq_quickstart.py
```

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

## 用 TNEQ 运行应用示例

在完成上面的 TNEQ 安装后，可用以下命令运行。所有命令都在本地执行。MC_Maze 默认复算实验记录，其余应用默认使用理想模拟器。`shot_scaling.py` 还会模拟有限采样。

```bash
python examples/02_optical_computing/matrix_chain_fusion.py
python examples/02_optical_computing/shot_scaling.py
python examples/04_applications/ising_1d.py --recorded
python examples/04_applications/ising_1d.py --parallel 3
python examples/04_applications/ising_1d.py --curve
python -m pip install -e '.[applications]'
python examples/04_applications/digit_classification.py
python examples/04_applications/born_digit_generation.py --output generated.npy
python examples/04_applications/born_digit_generation.py --complete --shots 8192
```

- [矩阵链](../examples/02_optical_computing/matrix_chain_fusion.py)通过 TNEQ 比较逐次乘法和自动融合，11 个正交矩阵与两端向量的 12 次乘法可以融合到一张光路。[采样误差](../examples/02_optical_computing/shot_scaling.py)对照 33 × 33 矩阵乘法和 98 维内积。
- [Ising 关联](../examples/04_applications/ising_1d.py)默认计算 50 个自旋的端点关联，`--curve` 会计算 11 个距离，每个距离使用一张光路。
- **并行 Ising 真机实验**在一张 72 模式光路中同时计算了 9 组 βJ，每条链含 3 个转移矩阵。9 组共享 8,192 shots，端点关联的平均绝对误差为 0.0202。利用同一次采集的中间通道，还能分析距离 1 和 2 的关联，合计 27 个估计值。[实验图与方法](experiments.md#ising-correlations)还展示了另两次单链真机实验。`--recorded` 可用基础安装读取[汇总数据](../benchmarks/ising_correlations.csv)并复算误差，无需硬件或 TNEQ。
- `--parallel 3` 和 `--parallel 4` 在本地逐条模拟 9 条链，再分别预览合并为一张光路的布局。4 个矩阵的布局占 90 个模式，目前仅通过离线验证。
- [分类示例](../examples/04_applications/digit_classification.py)训练 3 和 5 的分类器。CPU 将四个图块分别映射为矩阵，再对整个测试集调用一次 TNEQ 收缩。每个样本的三次乘法自动融合。若要重建一张 MNIST 图片，准备一个 28 × 28 的 NumPy 数组文件，运行 `python examples/04_applications/mnist_reconstruction.py --mnist image.npy`。
- [生成示例](../examples/04_applications/born_digit_generation.py)用 TNEQ 训练 Born Machine，再调用 `tneq_mqc.tneq.sample_discrete`。每一步通过 TNEQ 一起更新 32 张图片的前缀，主机计算条件概率并抽样。每两个像素构成一个四态站点，32 步后输出形状为 `(32, 8, 8)` 的数组。

上述 Ising 和手写数字示例的模拟模式支持 `--shots 8192` 和 `--seed 42`。使用 `python -m pip install -e '.[plots]'` 安装绘图依赖后，可以加 `--save-dir runs/gallery` 导出 PNG。请为重复运行选择新的输出目录。

两个 8 × 8 示例使用 scikit-learn 自带的手写数字。训练使用 TNEQ 经典策略及 PyTorch 自动微分，推断切换到 `mqc` 策略。一个批次可以包含多张光路，具体数量见 `engine.stats.circuits`。详见[批量融合和采样](tneq.md#automatic-chain-fusion)。

### 根据手部运动生成神经活动

[MC_Maze 示例](../examples/04_applications/mc_maze.py)用 35 个局域张量表示 32 个神经元和 3 个运动状态位，键维度为 4。每个 50 ms 窗口按八种运动状态中的一种独立抽样。第一条命令只需基础安装，第二条命令使用仓库内置模型和 TNEQ 重新生成经典与有限采样结果。

```bash
python examples/04_applications/mc_maze.py --recorded
python examples/04_applications/mc_maze.py --simulate --per-state 128 --shots 8192 --output runs/maze.csv
python examples/04_applications/mc_maze.py --recorded runs/maze.csv
```

复算真机样本时，运动调制相关系数约为 0.548，496 对神经元的关联矩阵上三角元素相关系数约为 0.242，群体活跃数分布的平均 TV 距离约为 0.159。安装绘图依赖后，给第一条命令加上 `--save-dir runs/maze` 可导出三项对比图。[复现说明](mc-maze.md#reproduce-the-experiment)包括官方 NWB 文件的下载地址、从头训练步骤和硬件任务预算。真机执行需显式提供 `--submit` 和可信传输适配器。

### 用 Born Machine 补全手写数字

![八张手写数字的上半图、每张图的四次真机抽样和留出的原图。橙色表示生成的像素。](figures/born-completion.png)

给定 8 张测试图的上半部分，每张抽样 4 次。每一步，MQC3 用同一张光路和 8,192 shots 为 32 个样本同时计算候选振幅。CPU 根据各自的条件概率抽取两个像素，将选中的状态送入下一步。完成全部下半图共用 16 张连续执行的光路，合计 131,072 shots。7 张输入各得到 4 种不同结果，5B 的第 2 和第 4 次抽样相同。

三种方法使用相同的抽样随机数。真机与经典计算在 1,024 个生成像素中有 48 个不同，一致率为 **95.31%**。该比例衡量配对抽样结果的相似程度，原图下半部分仅供参考。按各自生成的像素前缀重算经典条件概率，真机平均 TV 距离为 0.0499，有限采样模拟为 0.0173。

运行 `python benchmarks/verify_born.py` 仅需 NumPy，可复核[固定前缀的单步概率](experiments.md#born-machine-conditional-probabilities)和[连续生成的结果](experiments.md#conditional-digit-completion)。上面的 `--complete` 命令在本地重新训练并模拟生成。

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
python examples/03_born_machine/train_mps.py trained.npz
python examples/03_born_machine/probability.py trained.npz
python examples/03_born_machine/discrete_sampling.py trained.npz
```

训练脚本仅用经典方法和合成数据。用 `MPSBorn.load("trained.npz")` 读取生成的权重。已有标准 TNEQ 链式 BornMachine 时，可通过 `from tneq_mqc.strategy import as_mps` 和 `as_mps(model)` 建立快照。权重更新后要重新生成快照。0.3.0 仅支持光学推断，未启用光学反向传播。

## 容量、误差与硬件

- 默认最多使用 100 个逻辑模式。超限时分块计算，再将结果相加。开放矩阵链会按共享指标自动排序，默认在模式预算内尽量融合。显式设置 `fusion_depth=8` 可以保留 0.3.0 的融合深度上限。参见[通过 TNEQ 验证矩阵链和 Ising 关联函数](tneq.md#automatic-chain-fusion)。
- 当物理维数和键维数均为 2 时，88 个实数前缀需要 94 个模式，复数需要 100 个。对于本次示例，8,192 shots 时实数批次的平均条件 TV 误差为 0.0376。单个前缀的误差可能更大。详见[仿真报告](benchmark.md)。
- 只有显式设置 `max_circuits` 并启用 `allow_fallback=True` 才会在超预算时调用经典矩阵乘法。覆盖率的分母是请求的矩阵乘法数，预处理、局部测量和随机抽样另计。
- `python examples/05_hardware/compile_circuit.py` 仅做离线编译和布局检查。`python examples/05_hardware/run_qpu.py` 默认仅预检一张 3 × 3 乘法图，只有同时指定 `--submit` 和 `--transport MODULE:FACTORY` 才会尝试调用独立的认证传输层。[真机评估](qpu.md)列出各项实测误差和限制。
- 按[贡献指南](../CONTRIBUTING.md)安装开发依赖后，使用 `python -m pytest -q` 运行测试。[复现说明](../benchmarks/README.md)包含 CPU、GPU 和 Slurm 命令。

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

运行 `python examples/05_hardware/verify_measurements.py` 可以离线检查公开的合成输入、图摘要和输出误差。原报告的 23 个验收图对应 20 组输出，每图 8,192 shots，相对误差中位数为 3.78%。公开的数据只含汇总结果，无法据此还原原始读数或独立认证设备来源。默认不会读取历史任务或访问硬件。
