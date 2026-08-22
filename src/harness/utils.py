from __future__ import annotations

import random
import time
from typing import Callable, TypeVar

T = TypeVar("T")


class CircuitBreaker:
    def __init__(self, name: str, failure_threshold: int = 3, cooldown_s: float = 15.0):
        self.name = name
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._failures = 0
        self._open_until = 0.0

    @property
    def open(self) -> bool:
        if time.monotonic() > self._open_until:
            self._failures = 0
            return False
        return self._failures >= self.failure_threshold

    def record_success(self) -> None:
        self._failures = 0

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._open_until = time.monotonic() + self.cooldown_s

    def call(self, fn: Callable[[], T]) -> T:
        if self.open:
            raise RuntimeError(f"circuit_open:{self.name}")
        try:
            result = fn()
            self.record_success()
            return result
        except Exception:
            self.record_failure()
            raise


def retry_with_backoff(
    fn: Callable[[], T],
    attempts: int = 3,
    base_delay_s: float = 0.25,
    exceptions: tuple[type[Exception], ...] = (Exception,),
) -> T:
    last: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except exceptions as e:
            last = e
            if attempt == attempts - 1:
                break
            time.sleep(min(base_delay_s * (2**attempt) + random.random() * 0.1, 3.0))
    raise last  # type: ignore[misc]
