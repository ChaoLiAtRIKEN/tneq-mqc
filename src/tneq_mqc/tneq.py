"""Optional TNEQ entry points for matrix networks and batched Born sampling.

Importing this module requires the TNEQ checkout described in docs/tneq.md.
"""

from .networks import contract_chain
from .strategy import as_mps, preserve_measurements
from .tneq_born import born_machine_from_mps, sample, sample_discrete

__all__ = [
    "as_mps",
    "born_machine_from_mps",
    "contract_chain",
    "preserve_measurements",
    "sample",
    "sample_discrete",
]
