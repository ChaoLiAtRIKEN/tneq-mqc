# Generating neural activity from hand movement

Given the speed and direction of a monkey’s hand, which neurons might fire together? We trained a TNEQ Born machine on [MC_Maze recordings from Jenkins](https://dandiarchive.org/dandiset/000128/0.220113.0400) and used MQC3 to generate 1,024 possible patterns.

## Reading the animation

The cursor follows the recorded path in held-out trial 1665, slowed down for viewing. Each row in the strips represents a 50 ms window. The 32 columns represent the same neurons on both sides. The highlighted row shows the current window. A neuron counts as active if it fired at least once.

**B** shows all 14 recorded windows in order. **A** uses a separate generated pattern for each window, chosen by matching one of eight hand movement states. We paired each neural window with hand velocity measured 100 ms later. The animation illustrates a series of conditional samples. The model has no memory of previous windows, and the dots on the brain are schematic.

## What ran on the optical processor

We used 1,721 training trials to select and order the neurons, group hand velocities into eight states and train a real matrix product state with bond dimension 4. The network has 35 local tensors. Three central tensors encode the movement state in binary, with 16 neuron tensors on each side.

For each batch, one optical circuit contracted the three central tensors. Five circuits on each side then contracted blocks of three or four neuron tensors. The CPU decoded each measurement, sampled the next bits and passed the result to the next step.

We generated 128 patterns per state in 26 batches. The 286 circuits each used 8,192 shots, shared across the paths in that circuit. Samples from a batch can share measurement noise.

## Which neurons fired together?

We compared the generated patterns with 8,036 windows from 574 held-out trials. For each pair of neurons we computed the Pearson correlation of their binary activity within each movement state, then averaged the eight correlations with equal weight. This lets each movement state contribute equally, even though nearly 61% of recorded windows were in the slowest state.

![The largest positive correlation was between units 106 and 72 for both MQC3 and the held-out recordings.](figures/mc-maze-pair.png)

Of the 496 pairs, **106 and 72** had the largest positive correlation in both the recordings (0.174) and the MQC3 samples (0.158). We identified this pair after comparing all pairs. Across the full list, the correlation between the recorded and generated values was only **0.242**. The shared top pair is one example of agreement.

[Inspect all 496 pairs](../benchmarks/mc_maze_pairs.csv). The first two columns are zero-based unit indices in the original neural array. The remaining columns give the state-averaged correlations for the held-out recordings, classical sampling, finite-shot simulation and MQC3 sampling. Each generation method used 128 samples per state.
