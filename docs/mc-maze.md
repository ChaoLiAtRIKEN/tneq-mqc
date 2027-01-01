# Generating neural activity from hand movement

Given the speed and direction of a monkey’s hand, which neurons might fire together? We trained a TNEQ Born machine on [MC_Maze recordings from Jenkins](https://dandiarchive.org/dandiset/000128/0.220113.0400) and used MQC3 to generate 1,024 possible patterns.

## Reproduce the experiment

Run the [example](../examples/04_applications/mc_maze.py) from the root of a source checkout after the [base installation](../README.md#quick-start). The first two routes work without the 659 MiB NWB file. Only the final, explicitly enabled route submits jobs.

### Replay the measured results

```bash
python examples/04_applications/mc_maze.py --recorded

# Optional figure with three rows and three comparisons
python -m pip install -e '.[plots]'
python examples/04_applications/mc_maze.py --recorded --save-dir runs/maze-recorded
```

With no arguments the script also runs this offline analysis. It reconstructs the metrics from [generated bit strings](../benchmarks/mc_maze_samples.csv) and [held-out counts](../benchmarks/mc_maze_reference.json). The [tests](../tests/test_mc_maze.py) independently check the resulting 496 pairs against the published table. The archived MQC3 row should give **0.548425** for movement modulation, **0.241866** for pair agreement and **0.158667** for mean total variation (TV) distance. The optional figure is `runs/maze-recorded/mc_maze.png`.

- **Movement modulation.** Subtract each neuron's mean firing probability across the eight states. Correlate the resulting 256 values between generated and recorded data.
- **Pair agreement.** Correlate the two lists of state-averaged neuron correlations. We exclude pairs with zero variance in either neuron in any state. A very small run may report fewer than 496 valid pairs or `n/a`.
- **Population activity.** Compute TV between the two histograms of active counts (0 through 32) in each state. Report the mean of eight distances. The plot shows the two mean histograms.

### Generate new samples offline

Complete [TNEQ setup](tneq.md) and keep the pinned checkout on `PYTHONPATH`. The example includes the 1,072 fitted real parameters, so you can run the [adaptive sampler](../examples/04_applications/maze/sampling.py) immediately.

```bash
python examples/04_applications/mc_maze.py --simulate --per-state 128 --shots 8192 --output runs/maze.csv
python examples/04_applications/mc_maze.py --recorded runs/maze.csv
```

The two columns of generated samples use exact classical contraction and finite-shot optical simulation. Each method draws its own 32-bit patterns from the same sequence of uniform numbers. For batch `b` starting at 1, the drawing seed is `51000 + b` and the simulation seed is `61000 + b`. A full batch contains five draws per movement state. Changing the last batch size changes the random stream layout in that batch. Use `--per-state 5` for a quick check.

### Train from the public recording

Use the same TNEQ environment. Download the [Jenkins full train asset](https://api.dandiarchive.org/api/assets/26e85f09-39b7-480f-b337-278a8f034007/download/) from [DANDI 000128, version 0.220113.0400](https://dandiarchive.org/dandiset/000128/0.220113.0400). It contains the training and validation trials. No separate NLB arrays are required.

```bash
python -m pip install -e '.[applications]' 'h5py>=3.10'
mkdir -p runs
curl -fL --output runs/jenkins.nwb https://api.dandiarchive.org/api/assets/26e85f09-39b7-480f-b337-278a8f034007/download/
python examples/04_applications/mc_maze.py --train runs/jenkins.nwb --model-dir runs/maze-model
python examples/04_applications/mc_maze.py --simulate --model-dir runs/maze-model --output runs/refit.csv
python examples/04_applications/mc_maze.py --recorded runs/refit.csv --model-dir runs/maze-model
```

[Training](../examples/04_applications/maze/training.py) verifies the file SHA-256, orders the held-in units before the held-out units and bins spikes into 14 windows per trial. It selects the 32 neurons with the most spikes on training trials, orders the units by clustering their absolute correlations and fits eight hand velocity clusters. The three central bits encode cluster indices 0–7, most significant bit first.

We used seed 1729 and 344 internal development trials to select the number of L-BFGS steps. Selection uses its own neuron order and velocity centers fitted on the remaining 1,377 training trials. Our run selected 74 steps out of a maximum of 120. The final fit uses all 1,721 training trials. The 574 external validation trials stay separate. Use `--steps 2` only for a short training check.

Choose an empty model directory. The files `born_chi4.npz`, `validation.npz` and `training.json` contain the model, held-out windows and fit metadata. Use the same `--model-dir` for sampling and replay to preserve unit order and class definitions. The reference run used Python 3.12, NumPy 2.2.6, PyTorch 2.13.0, SciPy 1.13.1, scikit-learn 1.9.0 and h5py 3.14.0. Refitting can vary across versions and numerical libraries.

### Optional live MQC3 run

First check the device calibration and [trusted transport contract](hardware.md#trusted-transport-boundary). Configure credentials outside this checkout. Replace `my_adapter:create` with your deployment's zero-argument transport factory. This command **submits 11 jobs** for one batch, costing 90,112 shots on the device.

```bash
python examples/04_applications/mc_maze.py --submit --transport my_adapter:create \
    --per-state 5 --shots 8192 --output runs/maze-live.csv
```

The full run uses `--per-state 128`, **286 jobs and 2,342,912 device shots**. Each job contracts one block with the TNEQ `mqc` strategy and a calibrated `HardwareExecutor` with one copy and no classical fallback. Classical and simulated controls run alongside the hardware path. The script flushes complete batches to a new CSV and never retries failed submissions. If a run stops, analyze the completed batches with `--recorded`. Repeating the command with a new filename starts a new acquisition. Expect variation between hardware runs.

## Reading the animation

The cursor follows the recorded path in held-out trial 1665, slowed down for viewing. Each row in the strips represents a 50 ms window. The 32 columns represent the same neurons on both sides. The highlighted row shows the current window. A neuron counts as active if it fired at least once.

**B** shows all 14 recorded windows in order. **A** uses a separate generated pattern for each window, chosen by matching one of eight hand movement states. We paired each neural window with hand velocity measured 100 ms later. The animation illustrates a series of conditional samples. The model has no memory of previous windows, and the dots on the brain are schematic.

To inspect the 14 windows shown in the README after training, select trial 1665 in `validation.npz` and reshape `x` to `(-1, 14, 32)`. The movement states in order are `0 0 0 0 3 3 4 5 5 6 6 6 6 0`. In the published CSV, select the `qpu` column for these states and the corresponding zero-based draw indices `18 19 20 21 31 32 78 125 126 44 45 46 47 22`. The example plots the full experiment. The animated cursor and schematic brain artwork are separate README assets.

## What ran on the optical processor

We used 1,721 training trials to select and order the neurons, group hand velocities into eight states and train a real matrix product state with bond dimension 4. The network has 35 local tensors. Three central tensors encode the movement state in binary, with 16 neuron tensors on each side.

For each batch, one optical circuit contracted the three central tensors. Five circuits on each side then contracted blocks of three or four neuron tensors. The CPU decoded each measurement, sampled the next bits and passed the result to the next step.

We generated 128 patterns per state in 26 batches. The 286 circuits each used 8,192 shots, shared across the paths in that circuit. Samples from a batch can share measurement noise.

## Which neurons fired together?

We compared the generated patterns with 8,036 windows from 574 held-out trials. For each pair of neurons we computed the Pearson correlation of their binary activity within each movement state, then averaged the eight correlations with equal weight. This lets each movement state contribute equally, even though nearly 61% of recorded windows were in the slowest state.

![The largest positive correlation was between units 106 and 72 for both MQC3 and the held-out recordings.](figures/mc-maze-pair.png)

Of the 496 pairs, **106 and 72** had the largest positive correlation in both the recordings (0.174) and the MQC3 samples (0.158). We identified this pair after comparing all pairs. Across the full list, the correlation between the recorded and generated values was only **0.242**. The shared top pair is one example of agreement.

[Inspect all 496 pairs](../benchmarks/mc_maze_pairs.csv). The first two columns are zero-based unit indices in the original neural array. The remaining columns give the state-averaged correlations for the held-out recordings, classical sampling, finite-shot simulation and MQC3 sampling. Each generation method used 128 samples per state.
