"""V3 extension contracts. V2 has no automatic differentiation or online adaptation."""

from collections.abc import Sequence
from typing import Protocol, TypeVar

import numpy as np

from .compiler import OpticalPlan

Tensor = TypeVar("Tensor")


class GradientStrategy(Protocol[Tensor]):
    def pullback(
        self, equation: str, inputs: Sequence[Tensor], cotangent: Tensor
    ) -> Sequence[Tensor]:
        """Return a gradient per input on the selected classical backend."""
        ...


class Calibration(Protocol):
    def correct(self, plan: OpticalPlan, measured: np.ndarray) -> np.ndarray:
        """Correct covariance in terminal measurement order using a calibration snapshot."""
        ...


class ShotAllocator(Protocol):
    def allocate(self, plans: Sequence[OpticalPlan], budget: int) -> Sequence[int]:
        """Allocate a fixed total shot budget across physical circuits."""
        ...


class PathPlanner(Protocol):
    def plan(self, equation: str, shapes: Sequence[tuple[int, ...]]) -> Sequence[tuple[int, int]]:
        """Return pairs of current operand positions, appending each result."""
        ...


class FusionPolicy(Protocol):
    def depth(self, widths: Sequence[int], max_modes: int) -> int:
        """Choose how many products to fuse before reading out an accumulator."""
        ...
