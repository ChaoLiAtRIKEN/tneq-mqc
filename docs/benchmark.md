# Slurm simulation report

The 400 small double-precision comparisons passed the relative L2 target of 1e-8. The largest error was 2.36e-16. The six stages produced 1,629 observations. All runs were offline. No QPU time or measured hardware accuracy is represented here.

## Execution and resources

Python 3.12.13, NumPy 2.2.6, MQC3 1.0.0. CPU stages ran on x86_64. The GPU reference used PyTorch 2.10.0+cu130 on NVIDIA GB200 MIG 1g.23gb with an aarch64 host. The optical simulator ran on the CPU in every stage. Each seed from 0 through 19 contributed one observation per core configuration.

| Stage | Rows | Coverage | Fallback | Circuits | Peak modes | Shots per circuit | Total draws | Median ms | Peak RSS MiB |
|---|---|---|---|---|---|---|---|---|---|
| core | 400 | 100% | 0% | 400 | 19 | exact, 256, 1024, 4096, 8192 | 1085440 | 1.90 | 36.0 |
| gpu | 480 | 100% | 0% | 560 | 100 | exact | 0 | 3.63 | 1109.6 |
| prefix | 600 | 100% | 0% | 700 | 100 | exact, 256, 1024, 4096, 8192 | 1899520 | 5.22 | 57.2 |
| sampling | 100 | 100% | 0% | 3200 | 94 | exact, 256, 1024, 4096, 8192 | 8683520 | 283.53 | 57.0 |
| wire | 12 | 100% | 0% | 14 | 100 | exact | 0 | 185.76 | 56.1 |
| stress | 37 | 100% | 0% | 559 | 98 | exact | 0 | 22.27 | 44.8 |

Coverage counts logical matrix products routed to optical circuits, including each member of a broadcast batch. Fused products count individually. Host reshaping, reductions, QR preparation, grid evaluation, normalization and draws are outside this denominator. Zero shots denotes analytic covariance. Each physical tile receives its own shot budget. Times cover compilation, execution and per-case scoring after input preparation. RSS is the Linux process high-water mark at that observation.

GPU references used synchronized device products, with median time 48.96 µs and peak PyTorch allocation 8.15 MiB. The device timings exclude transfers and optical scoring. These timings do not establish a speed advantage.

## Small numerical comparisons

The CPU matrix is a 5 × 4 by 4 × 3 product. GPU comparisons use S × 2 by 2 × 4 for all six batch sizes. Inputs are seeded standard normals with independent imaginary parts where applicable. The score is the Frobenius error divided by the reference norm, switching to absolute error below a reference norm of 1e-12.

| Dtype | CPU maximum L2 | GPU maximum L2 |
|---|---|---|
| float32 | 7.73e-08 | 8.3e-08 |
| float64 | 2.06e-16 | 1.39e-16 |
| complex64 | 1.13e-07 | 9.19e-08 |
| complex128 | 2.13e-16 | 1.64e-16 |

## Finite shots

Each ± gives a two-sided 95% Student t interval half-width for the mean over 20 seeds, using 19 degrees of freedom. Seeds vary both matrices and shot draws. Intervals are per cell. Fidelity is the squared absolute inner product of the normalized flattened outputs. Probability TV is half the L1 difference of their squared magnitudes.

| Dtype | Shots | Relative L2 | Fidelity | Probability TV |
|---|---|---|---|---|
| float32 | 256 | 0.2030 ± 0.0347 | 0.9651 ± 0.0120 | 0.1089 ± 0.0259 |
| float32 | 1024 | 0.0939 ± 0.0110 | 0.9921 ± 0.0019 | 0.0474 ± 0.0103 |
| float32 | 4096 | 0.0493 ± 0.0075 | 0.9976 ± 0.0007 | 0.0274 ± 0.0062 |
| float32 | 8192 | 0.0339 ± 0.0038 | 0.9989 ± 0.0002 | 0.0204 ± 0.0029 |
| float64 | 256 | 0.2030 ± 0.0347 | 0.9651 ± 0.0120 | 0.1089 ± 0.0259 |
| float64 | 1024 | 0.0939 ± 0.0110 | 0.9921 ± 0.0019 | 0.0474 ± 0.0103 |
| float64 | 4096 | 0.0493 ± 0.0075 | 0.9976 ± 0.0007 | 0.0274 ± 0.0062 |
| float64 | 8192 | 0.0339 ± 0.0038 | 0.9989 ± 0.0002 | 0.0204 ± 0.0029 |
| complex64 | 256 | 0.2012 ± 0.0191 | 0.9650 ± 0.0057 | 0.0933 ± 0.0122 |
| complex64 | 1024 | 0.0970 ± 0.0076 | 0.9910 ± 0.0016 | 0.0516 ± 0.0053 |
| complex64 | 4096 | 0.0522 ± 0.0056 | 0.9975 ± 0.0005 | 0.0276 ± 0.0049 |
| complex64 | 8192 | 0.0350 ± 0.0033 | 0.9989 ± 0.0002 | 0.0179 ± 0.0024 |
| complex128 | 256 | 0.2012 ± 0.0191 | 0.9650 ± 0.0057 | 0.0933 ± 0.0122 |
| complex128 | 1024 | 0.0970 ± 0.0076 | 0.9910 ± 0.0016 | 0.0516 ± 0.0053 |
| complex128 | 4096 | 0.0522 ± 0.0056 | 0.9975 ± 0.0005 | 0.0276 ± 0.0049 |
| complex128 | 8192 | 0.0350 ± 0.0033 | 0.9989 ± 0.0002 | 0.0179 ± 0.0024 |

## Prefix accuracy

For K = χ = 2, normalized real Gaussian prefix rows multiply the second right-canonical core of the example MPS. The score averages TV over the binary conditional distributions in each batch. It measures the error after local row normalization.

| Batch | Circuits | Modes | 256 shots | 1024 shots | 4096 shots | 8192 shots |
|---|---|---|---|---|---|---|
| 1 | 1 | 7 | 0.0199 ± 0.0082 | 0.0070 ± 0.0032 | 0.0031 ± 0.0014 | 0.0035 ± 0.0019 |
| 8 | 1 | 14 | 0.0594 ± 0.0111 | 0.0327 ± 0.0059 | 0.0150 ± 0.0034 | 0.0106 ± 0.0019 |
| 32 | 1 | 38 | 0.1267 ± 0.0098 | 0.0646 ± 0.0048 | 0.0307 ± 0.0022 | 0.0219 ± 0.0013 |
| 64 | 1 | 70 | 0.1733 ± 0.0105 | 0.0882 ± 0.0044 | 0.0442 ± 0.0024 | 0.0313 ± 0.0019 |
| 88 | 1 | 94 | 0.2101 ± 0.0100 | 0.1065 ± 0.0057 | 0.0538 ± 0.0023 | 0.0376 ± 0.0021 |
| 128 | 2 | 100 | 0.1890 ± 0.0069 | 0.0960 ± 0.0041 | 0.0483 ± 0.0019 | 0.0341 ± 0.0013 |

At 88 prefixes and 8,192 shots the relative L2 was 0.1043 ± 0.0021, with mean conditional TV 0.0376 ± 0.0021. The largest single-row TV was 0.232. For a practical mean TV target of 0.05 on this example, 32 prefixes at 4,096 shots or 88 at 8,192 are useful starting points. The 128-row batch uses two independent tiles. Its smaller average error than the 88-row batch at some budgets comes with twice as many shots. These results depend on the model and prefix distribution.

## Sampling

For each seed, four batches of 88 draws from the four-site example give 352 discrete and 352 continuous samples. Discrete TV compares all 16 strings with exact enumeration. Maximum CDF error and Wasserstein-1 compare the first continuous coordinate to its Hermite marginal on [−5, 5] with 10,001 reference points. The sampler uses 501 points per conditional. Wasserstein-1 integrates the absolute CDF difference. Pearson correlations use the first two sites. The targets are 0.7000 discrete and 0.2173 continuous on the full line. Even analytic covariance produces empirical sampling error.

| Shots | Discrete TV | CDF error | Wasserstein-1 | Discrete corr. | Continuous corr. |
|---|---|---|---|---|---|
| exact | 0.0650 ± 0.0083 | 0.0531 ± 0.0069 | 0.0993 ± 0.0131 | 0.6994 ± 0.0223 | 0.2271 ± 0.0398 |
| 256 | 0.1660 ± 0.0105 | 0.0542 ± 0.0067 | 0.1066 ± 0.0127 | 0.5148 ± 0.0221 | 0.1712 ± 0.0367 |
| 1024 | 0.0622 ± 0.0078 | 0.0525 ± 0.0073 | 0.0995 ± 0.0132 | 0.6931 ± 0.0206 | 0.2203 ± 0.0380 |
| 4096 | 0.0609 ± 0.0095 | 0.0531 ± 0.0068 | 0.0995 ± 0.0132 | 0.6979 ± 0.0221 | 0.2246 ± 0.0386 |
| 8192 | 0.0584 ± 0.0072 | 0.0535 ± 0.0068 | 0.0994 ± 0.0131 | 0.6941 ± 0.0205 | 0.2255 ± 0.0387 |

## Stress tests

Separate single-seed runs use open-boundary MPS amplitudes with orthogonal interior slices to limit conditioning effects. The largest error was 6.99e-15. The length sweep holds χ at 2 and requested fusion depth at 8. The depth sweep uses 32 sites. Values show the largest number of products actually fused per circuit after the capacity check.

| Sites | Circuits | Peak modes | Relative L2 | Seconds |
|---|---|---|---|---|
| 4 | 1 | 8 | 2.9e-16 | 0.004 |
| 8 | 1 | 16 | 0 | 0.001 |
| 16 | 2 | 19 | 5.3e-16 | 0.002 |
| 32 | 4 | 19 | 6.71e-16 | 0.004 |
| 64 | 8 | 19 | 1.23e-15 | 0.009 |
| 128 | 16 | 19 | 2.97e-16 | 0.018 |
| 256 | 32 | 19 | 7.37e-16 | 0.035 |
| 1024 | 128 | 19 | 6.99e-15 | 0.147 |

| Bond | 1 | 2 | 4 | 8 | 16 | 24 |
|---|---|---|---|---|---|---|
| 2 | 1 | 2 | 4 | 8 | 16 | 24 |
| 4 | 1 | 2 | 4 | 8 | 16 | 23 |
| 8 | 1 | 2 | 4 | 8 | 11 | 11 |
| 16 | 1 | 2 | 4 | 6 | 6 | 6 |
| 32 | 1 | 2 | 3 | 3 | 3 | 3 |

## Offline MQC3 routing and wire precision

Each tile went through a credential-free Job protobuf round trip, greedy graph placement and machinery conversion with 101 local macronodes. Readout counts matched the logical mode counts. Gaussian simulation of the deserialized circuit reached a maximum relative error of 5.02e-08. MQC3 stores parameters as float32. The double-precision threshold applies to the in-memory circuit. Placement checks connectivity only. The simulator does not model hardware loss, gain errors or the physical cluster state.

| Dtype | Batch | Circuits | Peak modes | Routed steps | L2 after serialization |
|---|---|---|---|---|---|
| float64 | 1 | 1 | 7 | 8 | 2.94e-08 |
| float64 | 8 | 1 | 14 | 15 | 3.43e-08 |
| float64 | 32 | 1 | 38 | 39 | 3.58e-08 |
| float64 | 64 | 1 | 70 | 71 | 4.16e-08 |
| float64 | 88 | 1 | 94 | 95 | 3.98e-08 |
| float64 | 128 | 2 | 100 | 141 | 2.96e-08 |
| complex128 | 1 | 1 | 13 | 10 | 5.02e-08 |
| complex128 | 8 | 1 | 20 | 17 | 2.89e-08 |
| complex128 | 32 | 1 | 44 | 41 | 3.26e-08 |
| complex128 | 64 | 1 | 76 | 73 | 2.79e-08 |
| complex128 | 88 | 1 | 100 | 96 | 3.15e-08 |
| complex128 | 128 | 2 | 100 | 145 | 3.58e-08 |

See [reproduction instructions](../benchmarks/README.md) and [per-seed data](../benchmarks/results/).
