# Hardware experiments behind the README

The [three figures](../README.md) use measurements from TNEQ-MQC 0.3.0 and MQC3 1.0.0. Each hardware run used 8,192 shots, one optical graph and no fallback to classical matrix multiplication. Host code prepared inputs and decoded the measured correlations.

These demonstrations used different inputs or runs from the [20-output validation campaign](qpu.md). The snippets below reproduce the classical references and ideal chain simulation offline. The numerical summaries describe recorded hardware runs. No device credentials or raw shots are included.

## Image reconstruction

![Comparison of the target image, a CPU fit, the QPU mean and the absolute QPU to CPU difference.](figures/mnist-reconstruction.png)

We used image 0 from the MNIST training split, a handwritten 5. We divided pixel intensities by 255, normalized the image to unit Frobenius norm and fitted two tensors with 1,000 Adam steps in float64. This experiment measures reconstruction of that one training image.

The cores have shapes `(7, 7, 8, 1)` and `(8, 1, 4, 4)`. Their shared bond has dimension 8. The contraction `ijax,axuv->iujv` yields a tensor of shape `(7, 4, 7, 4)`. Reshaping it restores the 28 × 28 image. The compiled product uses 16 + 8 + 49 = 73 logical modes.

We restored the original norm before scoring. We averaged the three decoded images pixel by pixel. Structural similarity (SSIM) uses a 7 × 7 window and data range 1. Relative error is the Frobenius norm of the difference divided by the norm of the reference.

| Estimate | Reference | Shots | SSIM | Relative error |
|---|---|---:|---:|---:|
| CPU fit | Original image | — | 0.9706 | 10.03% |
| QPU, first run | Original image | 8,192 | 0.9422 | 13.14% |
| QPU, mean of two | Original image | 16,384 | 0.9553 | 11.71% |
| QPU, mean of three | Original image | 24,576 | 0.9585 | 11.53% |
| QPU, mean of three | CPU fit | 24,576 | 0.9858 | 5.71% |

The first four rows include the error of fitting the image with two cores. The last row compares two executions of the same fitted network. The first three panels use a shared display range of 0 to 1. The orange panel uses 0 to 0.11 for the absolute pixel difference. All scores use the original floating-point values before display clipping.

## One circuit for a matrix chain

![Couplings for the two vectors and eleven orthogonal matrices in one optical graph.](figures/matrix-chain.png)

The two endpoints use one mode each. Twelve groups of eight intermediate modes bring the total to 98. Each of the eleven dense matrix blocks uses 64 controlled-Z couplings and the two vectors add eight each, for 720 in total. The diagram shows the logical coefficients before gate rescaling. Brighter, thicker lines indicate larger magnitudes.

The recorded run used an explicit depth of 12 with version 0.3.0. The current planner fits all 12 products in one circuit automatically. After [setting up TNEQ](tneq.md), use this code to check the ideal optical calculation from the same inputs.

```python
import numpy as np
from tneq_mqc import OpticalEngine
from tneq_mqc.tneq import contract_chain

rng = np.random.default_rng(42)
x = rng.uniform(-1, 1, (1, 8))
y = rng.uniform(-1, 1, (8, 1))
matrices = []
for _ in range(11):
    q, r = np.linalg.qr(rng.standard_normal((8, 8)))
    matrices.append(q * np.where(np.diag(r) < 0, -1.0, 1.0))

chain = [x, *matrices, y]
engine = OpticalEngine(max_circuits=1, allow_fallback=False)
result = contract_chain(chain, engine=engine)
np.testing.assert_allclose(result, np.linalg.multi_dot(chain), atol=1e-12, rtol=1e-12)
assert engine.stats.circuits == 1 and engine.stats.peak_modes == 98
print(result.item())  # approximately -1.154807
```

For the measured chain, NumPy gave −1.15480716. The fourth estimate landed on the opposite side of that reference from the first and third estimates.

| Run | QPU estimate | Individual relative error | Running mean |
|---:|---:|---:|---:|
| 1 | −1.262361 | 9.314% | −1.262361 |
| 2 | −1.148831 | 0.517% | −1.205596 |
| 3 | −1.260400 | 9.144% | −1.223864 |
| 4 | −0.949125 | 17.811% | −1.155179 |

## Shot budget

![Running relative errors for three fixed inputs at four shot budgets.](figures/shot-budget.png)

We kept the inputs and optical graph fixed within each row. Each column adds a run, averages the decoded outputs with equal weights and then computes relative error against NumPy. We used the Frobenius norm for matrices and absolute values for scalars.

| Fixed input | 8,192 shots | 16,384 shots | 24,576 shots | 32,768 shots |
|---|---:|---:|---:|---:|
| 33 × 33 matrix product | 13.162% | 9.881% | 8.556% | 7.620% |
| 98-dimensional inner product | 2.662% | 0.092% | 1.923% | 1.236% |
| 11-matrix chain | 9.314% | 4.398% | 5.980% | 0.032% |

The columns share earlier runs. Each row represents one input, so these curves cannot predict the accuracy of a new input. In particular, the final chain estimate benefited from cancellation. Pooling all raw shots before decoding instead gave a relative error of 1.68% for that chain.

The following code recreates the other two NumPy references. The 33 × 33 example here uses seed 20261231 and four runs. The [separate experiment in the validation report](qpu.md) used a different input and three runs.

```python
import numpy as np

a, b = np.random.default_rng(20261231).uniform(-1, 1, (2, 33, 33))
u, v = np.random.default_rng(42).uniform(-1, 1, (2, 98))
print(np.linalg.norm(a @ b))  # approximately 63.119295
print(u @ v)                  # approximately 4.761771
```
