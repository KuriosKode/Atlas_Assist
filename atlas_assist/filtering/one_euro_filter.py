"""Subsystem 2: Vectorized One Euro (1€) Filter (Casiez, Roussel & Vogel, CHI 2012).

Adaptive low-pass filter that attenuates high-frequency tremor/jitter during
stationary holds (cutoff -> min_cutoff) while increasing cutoff proportionally
to movement speed (cutoff = min_cutoff + beta * |dx_hat|) to eliminate phase lag
during rapid sweeps.

Operates on full (21, 3) float32 NumPy landmark arrays in a single vectorized
pass with zero Python loops over joints.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np


class OneEuroFilterND:
    """Vectorized N-dimensional One Euro (1€) adaptive low-pass filter."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.05,
        d_cutoff: float = 1.0,
    ) -> None:
        """Initialize the vectorized 1€ filter.

        Args:
            min_cutoff: Minimum cutoff frequency in Hz (> 0). Lower values
                increase stationary jitter attenuation.
            beta: Speed coefficient (>= 0). Higher values reduce lag during
                fast movements.
            d_cutoff: Cutoff frequency in Hz (> 0) for smoothing the raw
                derivative estimate.
        """
        if min_cutoff <= 0.0:
            raise ValueError(f"min_cutoff must be > 0.0, got {min_cutoff}")
        if beta < 0.0:
            raise ValueError(f"beta must be >= 0.0, got {beta}")
        if d_cutoff <= 0.0:
            raise ValueError(f"d_cutoff must be > 0.0, got {d_cutoff}")

        self.min_cutoff: float = float(min_cutoff)
        self.beta: float = float(beta)
        self.d_cutoff: float = float(d_cutoff)

        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    @staticmethod
    def _smoothing_factor(
        t_e: float,
        cutoff: Union[np.ndarray, float],
    ) -> Union[np.ndarray, float]:
        """Compute exponential smoothing factor alpha in (0, 1) from cutoff (Hz)."""
        r = 2.0 * np.pi * cutoff * t_e
        return r / (r + 1.0)

    def reset(self) -> None:
        """Clear filter state so tracking re-entry never causes a velocity spike."""
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def filter(self, x: np.ndarray, timestamp: float) -> np.ndarray:
        """Filter a landmark array ``x`` (e.g., shape ``(21, 3)``) at ``timestamp``.

        Args:
            x: Input NumPy array (e.g. ``(21, 3)`` float32 landmarks).
            timestamp: Monotonic sample timestamp in seconds.

        Returns:
            Filtered ``float32`` NumPy array with the same shape as ``x``.
        """
        x_arr = np.asarray(x, dtype=np.float32)
        ts = float(timestamp)

        if self._x_prev is None or self._dx_prev is None or self._t_prev is None:
            self._x_prev = x_arr.copy()
            self._dx_prev = np.zeros_like(x_arr, dtype=np.float32)
            self._t_prev = ts
            return self._x_prev.copy()

        if x_arr.shape != self._x_prev.shape:
            raise ValueError(
                f"Input shape {x_arr.shape} does not match initialized filter "
                f"shape {self._x_prev.shape}; call reset() if shape changes."
            )

        # 1. Dynamic sample period (clamped to avoid division by zero)
        t_e = max(ts - self._t_prev, 1e-4)

        # 2. Smooth the raw derivative with d_cutoff
        a_d = self._smoothing_factor(t_e, self.d_cutoff)
        dx = (x_arr - self._x_prev) / np.float32(t_e)
        dx_hat = (a_d * dx + (1.0 - a_d) * self._dx_prev).astype(np.float32, copy=False)

        # 3. Speed-adaptive cutoff frequency per coordinate
        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)

        # 4. Smooth signal with adaptive cutoff
        a = self._smoothing_factor(t_e, cutoff)
        x_hat = (a * x_arr + (1.0 - a) * self._x_prev).astype(np.float32, copy=False)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = ts
        return x_hat.copy()
