"""
Signal filtering utilities for lateral control.
"""

import math
from collections import deque
from dataclasses import dataclass, field


class LowPassFilter:
    """First-order low-pass filter (discrete)."""

    def __init__(self, cutoff_hz: float, dt: float):
        self._alpha = self._compute_alpha(cutoff_hz, dt)
        self._value: float = 0.0
        self._initialized: bool = False

    @staticmethod
    def _compute_alpha(cutoff_hz: float, dt: float) -> float:
        rc = 1.0 / (2.0 * math.pi * cutoff_hz)
        return dt / (rc + dt)

    def update(self, raw: float) -> float:
        if not self._initialized:
            self._value = raw
            self._initialized = True
        else:
            self._value += self._alpha * (raw - self._value)
        return self._value

    def reset(self, value: float = 0.0):
        self._value = value
        self._initialized = value != 0.0

    @property
    def value(self) -> float:
        return self._value


class RateLimiter:
    """Limits the rate of change of a signal."""

    def __init__(self, max_rate: float, dt: float):
        self._max_delta = max_rate * dt
        self._value: float = 0.0
        self._initialized: bool = False

    def update(self, target: float) -> float:
        if not self._initialized:
            self._value = target
            self._initialized = True
            return self._value

        delta = target - self._value
        delta = max(-self._max_delta, min(self._max_delta, delta))
        self._value += delta
        return self._value

    def reset(self, value: float = 0.0):
        self._value = value
        self._initialized = value != 0.0

    @property
    def value(self) -> float:
        return self._value


class MovingAverage:
    """Simple moving average filter."""

    def __init__(self, window_size: int):
        self._window_size = window_size
        self._buffer: deque = deque(maxlen=window_size)
        self._sum: float = 0.0

    def update(self, value: float) -> float:
        if len(self._buffer) == self._window_size:
            self._sum -= self._buffer[0]
        self._buffer.append(value)
        self._sum += value
        return self._sum / len(self._buffer)

    def reset(self):
        self._buffer.clear()
        self._sum = 0.0

    @property
    def value(self) -> float:
        if len(self._buffer) == 0:
            return 0.0
        return self._sum / len(self._buffer)


class DerivativeEstimator:
    """Filtered derivative estimator using backward difference."""

    def __init__(self, dt: float, filter_cutoff_hz: float = 10.0):
        self._dt = dt
        self._prev_value: float = 0.0
        self._initialized: bool = False
        self._filter = LowPassFilter(filter_cutoff_hz, dt)

    def update(self, value: float) -> float:
        if not self._initialized:
            self._prev_value = value
            self._initialized = True
            return 0.0

        raw_derivative = (value - self._prev_value) / self._dt
        self._prev_value = value
        return self._filter.update(raw_derivative)

    def reset(self):
        self._prev_value = 0.0
        self._initialized = False
        self._filter.reset()
