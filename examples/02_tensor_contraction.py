"""A shared batch index, a contracted index and a nonstandard output order."""

import numpy as np

from tneq_mqc import OpticalEngine

rng = np.random.default_rng(41)
engine = OpticalEngine(max_modes=12)
a, b = rng.normal(size=(3, 2, 4)), rng.normal(size=(3, 4, 3))
for x in (a, a + 1j * rng.normal(size=a.shape)):
    y = engine.einsum("bij,bjk->kbi", x.conj(), b)
    np.testing.assert_allclose(y, np.einsum("bij,bjk->kbi", x.conj(), b), atol=1e-12)
    print(y.dtype, y.shape, "first slice\n", y[0])
print(engine.stats)
