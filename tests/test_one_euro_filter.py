"""Week 10 Unit Tests: Vectorized One Euro (1€) Filter (Subsystem 2)."""

from __future__ import annotations

import numpy as np
import pytest

from atlas_assist.filtering.one_euro_filter import OneEuroFilterND


def _static_ema(signal: np.ndarray, alpha: float) -> np.ndarray:
    """Reference first-order static EMA filter."""
    out = np.empty_like(signal, dtype=np.float64)
    out[0] = signal[0]
    for k in range(1, signal.shape[0]):
        out[k] = alpha * signal[k] + (1.0 - alpha) * out[k - 1]
    return out


def test_stationary_5hz_tremor_attenuation() -> None:
    """Stationary 5 Hz tremor is attenuated by > 75% (RMSE reduction)."""
    fps = 30.0
    duration_s = 4.0
    t = np.arange(0.0, duration_s, 1.0 / fps, dtype=np.float64)

    baseline = np.full((21, 3), 0.5, dtype=np.float32)
    tremor_wave = (0.02 * np.sin(2.0 * np.pi * 5.0 * t)).astype(np.float32)

    flt = OneEuroFilterND(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    filtered = np.empty((t.size, 21, 3), dtype=np.float32)
    raw = np.empty((t.size, 21, 3), dtype=np.float32)

    for i, ts in enumerate(t):
        sample = baseline + tremor_wave[i]
        raw[i] = sample
        filtered[i] = flt.filter(sample, float(ts))

    # Measure steady-state RMSE after initial 0.5s settling
    steady = t >= 0.5
    rmse_raw = float(np.sqrt(np.mean((raw[steady] - baseline) ** 2)))
    rmse_flt = float(np.sqrt(np.mean((filtered[steady] - baseline) ** 2)))

    reduction = 1.0 - (rmse_flt / rmse_raw)
    assert reduction > 0.75, f"Expected >75% RMSE reduction, got {reduction * 100:.1f}%"


def test_rapid_ramp_phase_lag_vs_static_ema() -> None:
    """Rapid ramp produces < 25 ms phase lag vs. > 150 ms for static EMA (alpha=0.1)."""
    fps = 30.0
    dt = 1.0 / fps
    t = np.arange(0.0, 3.0, dt, dtype=np.float64)

    # Rapid ramp in pixel-scale units (300 px/s) where beta=0.05 adapts cutoff > 15 Hz
    slope = 300.0
    ramp_1d = slope * t
    ramp_landmarks = np.broadcast_to(ramp_1d[:, None, None], (t.size, 21, 3)).astype(np.float32)

    flt = OneEuroFilterND(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)
    one_euro_out = np.empty_like(ramp_landmarks)
    for i, ts in enumerate(t):
        one_euro_out[i] = flt.filter(ramp_landmarks[i], float(ts))

    ema_out = _static_ema(ramp_1d, alpha=0.1)

    # Steady-state ramp lag: tau = (x_true(t) - x_filtered(t)) / slope
    steady = t >= 1.5
    lag_1e_ms = float(np.mean(ramp_1d[steady] - one_euro_out[steady, 0, 0]) / slope) * 1000.0
    lag_ema_ms = float(np.mean(ramp_1d[steady] - ema_out[steady]) / slope) * 1000.0

    assert lag_1e_ms < 25.0, f"Expected 1€ ramp lag < 25 ms, got {lag_1e_ms:.2f} ms"
    assert lag_ema_ms > 150.0, f"Expected EMA(0.1) ramp lag > 150 ms, got {lag_ema_ms:.2f} ms"


def test_reset_prevents_nan_and_spike_after_dropout() -> None:
    """Calling reset() prevents NaN or velocity spikes after a 2-second tracking dropout."""
    flt = OneEuroFilterND(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)

    # Initial tracking segment near 0.1
    x_init = np.full((21, 3), 0.1, dtype=np.float32)
    for i in range(10):
        out = flt.filter(x_init, i * (1.0 / 30.0))
        assert np.all(np.isfinite(out))

    # 2-second tracking dropout, then hand re-appears at 0.9
    flt.reset()
    t_reentry = 10 * (1.0 / 30.0) + 2.0
    x_reentry = np.full((21, 3), 0.9, dtype=np.float32)
    out_reentry = flt.filter(x_reentry, t_reentry)

    assert out_reentry.shape == (21, 3)
    assert out_reentry.dtype == np.float32
    assert np.all(np.isfinite(out_reentry))
    assert np.allclose(out_reentry, x_reentry, atol=1e-6)

    # Next frame should remain bounded and free of overshoot/spikes
    x_next = np.full((21, 3), 0.905, dtype=np.float32)
    out_next = flt.filter(x_next, t_reentry + (1.0 / 30.0))
    assert np.all(np.isfinite(out_next))
    assert np.all(out_next >= 0.899) and np.all(out_next <= 0.906)
