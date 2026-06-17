"""Small stderr progress helper for long-running CLIs."""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from typing import Any


def progress_enabled(progress: bool | None, *, stream=None) -> bool:
    if progress is not None:
        return progress
    stream = sys.stderr if stream is None else stream
    return bool(getattr(stream, "isatty", lambda: False)())


@dataclass
class ProgressBar:
    total: int
    label: str
    enabled: bool = False
    stream: Any = sys.stderr

    def __post_init__(self) -> None:
        self._started = time.perf_counter()
        self._last_render = 0.0
        self._current = 0
        self._closed = False
        if self.enabled:
            self.render(0)

    def update(self, current: int, *, postfix: str | None = None) -> None:
        self._current = current
        if not self.enabled:
            return
        now = time.perf_counter()
        if current < self.total and now - self._last_render < 0.1:
            return
        self._last_render = now
        self.render(current, postfix=postfix)

    def render(self, current: int | None = None, *, postfix: str | None = None) -> None:
        if not self.enabled or self._closed:
            return
        if current is None:
            current = self._current
        percent = 100.0 if self.total <= 0 else min(100.0, (current / self.total) * 100.0)
        bar_width = 24
        filled = bar_width if self.total <= 0 else min(bar_width, int(math.floor(bar_width * current / self.total)))
        bar = "#" * filled + "-" * (bar_width - filled)
        elapsed = time.perf_counter() - self._started
        parts = [f"\r{self.label} [{bar}] {current}/{self.total} {percent:5.1f}% ({elapsed:.1f}s)"]
        if postfix:
            parts.append(f" {postfix}")
        self.stream.write("".join(parts))
        self.stream.flush()

    def close(self) -> None:
        if self.enabled and not self._closed:
            self.render(self.total)
            self.stream.write("\n")
            self.stream.flush()
        self._closed = True
