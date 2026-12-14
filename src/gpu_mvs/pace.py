"""Share the GPU with the desktop: short jobs, and gaps between them while another program wants it.

NVK cannot preempt a running compute job, so the desktop's next frame waits until our job ends.
So each job covers only a block of tiles: the largest power of two whose jobs take at most
`target` seconds (2 ms; see Pacer.resize). Waiting after every job would leave the GPU idle for
each round trip, so the jobs go out in batches of about one 60 Hz frame (16 ms) of work. The GPU
still runs other programs' work between two of our jobs.

To notice another program on the GPU, the pacer times a probe (a one-thread job) every
`probe_every` seconds, sent when our own work is done. On a free GPU it takes about 0.2 ms. A
video player or the compositor makes it wait behind their short jobs, often over 1 ms; those
programs stay smooth anyway, since our jobs are short. A program that holds the GPU longer than
one of our jobs (a game, a render) makes the probe take over `busy_margin` more than the fastest
probe seen; then the GPU counts as busy. The pacer then sleeps after each
batch, up to `max_backoff` times the batch's own time, so it then uses at most
1 / (1 + max_backoff) of the GPU's time. The sleep halves for each `half_life` seconds in which
the probes find the GPU free.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

FIRST_BACKOFF = 0.25  # sleep / job time after the first slow probe
MIN_BACKOFF = 0.05  # below this the sleep stops
FIRST_TILES = 32  # tiles per job before a pass of that kind has been timed
MAX_TILES = 1 << 20
CEILING_PASSES = 64  # passes until a job size found too long is tried again (about 4 views)

Block = tuple[int, int, int, int]  # col0, row0, width, height in pixels


def layout(width: int, height: int, tiles: int, tile: tuple[int, int]) -> list[Block]:
    """Cut the image into jobs of about `tiles` tiles: whole tile rows when a row is small."""
    tw, th = tile
    across = -(-width // tw)
    if tiles >= across:
        rows = (tiles // across) * th
        return [(0, y, width, min(rows, height - y)) for y in range(0, height, rows)]
    cols = tiles * tw
    return [
        (x, y, min(cols, width - x), min(th, height - y))
        for y in range(0, height, th)
        for x in range(0, width, cols)
    ]


@dataclass
class Pacer:
    target: float = 0.002  # seconds per job
    batch: float = 0.016  # seconds of jobs sent before each wait (one frame at 60 Hz)
    probe_every: float = 0.02
    busy_margin: float = 0.002  # a probe this much slower than the fastest = GPU busy
    max_backoff: float = 4.0
    half_life: float = 1.0
    probe: Callable[[], None] = lambda: None  # runs the probe job and waits for it (Gpu sets it)
    clock: Callable[[], float] = time.perf_counter
    sleep: Callable[[float], None] = time.sleep
    backoff: float = 0.0
    waits: int = 0
    probes: int = 0
    busy_probes: int = 0
    slept: float = 0.0
    _tiles: dict[str, int] = field(default_factory=dict)  # tiles per job, per kind of job
    _ceiling: dict[str, tuple[int, int]] = field(default_factory=dict)  # tiles, passes left
    _busy_at_begin: int = 0
    _last_probe: float | None = None
    _fastest: float = float("inf")  # fastest probe so far: the round trip on a free GPU
    _mark: float | None = None

    def tiles(self, kind: str) -> int:
        """Tiles per job of `kind` (a power of two)."""
        return self._tiles.get(kind, FIRST_TILES)

    def resize(self, kind: str, mean: float) -> None:
        """After a pass whose jobs took `mean` s each: double or halve the jobs of `kind`.

        A job takes at least about 1 ms, and up to a few hundred tiles take about as long as
        one: the GPU runs them side by side. So the time of a bigger job cannot be guessed from
        a smaller one; the pacer tries it. Jobs longer than `target` halve, and that size becomes
        a ceiling for `CEILING_PASSES` passes; otherwise they double up to the ceiling. Jobs of
        one pass differ in cost with the image content, so a whole pass decides. A pass in which
        a probe found the GPU busy decides nothing: its jobs waited for other programs.
        """
        if self.busy_probes != self._busy_at_begin:
            return
        tiles = self.tiles(kind)
        ceiling, passes = self._ceiling.get(kind, (MAX_TILES, 0))
        if mean > self.target:
            if tiles > 1:
                self._tiles[kind] = tiles // 2
                self._ceiling[kind] = (tiles // 2, CEILING_PASSES)
            return
        if passes > 0:
            self._ceiling[kind] = (ceiling, passes - 1)
        else:
            ceiling = MAX_TILES
        self._tiles[kind] = min(tiles * 2, ceiling)

    def per_wait(self) -> int:
        """Jobs to send before each wait: about one `batch` of work, so the wait costs little."""
        return max(1, round(self.batch / self.target))

    def begin(self) -> None:
        """Start timing a pass."""
        self._mark = self.clock()
        self._busy_at_begin = self.busy_probes

    def settle(self, wait: Callable[[], None]) -> float:
        """Wait for the jobs sent since the last settle, probe the GPU now and then, and sleep
        while it is shared. Returns the time those jobs took (sleep and probe not counted).
        """
        wait()
        now = self.clock()
        seconds = now - (now if self._mark is None else self._mark)
        self.waits += 1
        if self._last_probe is None or now - self._last_probe >= self.probe_every:
            self._check(now)
        gap = self.backoff * seconds
        if gap > 0:
            self.sleep(gap)
            self.slept += gap
        self._mark = self.clock()
        return seconds

    def _check(self, now: float) -> None:
        since = 0.0 if self._last_probe is None else now - self._last_probe
        self.probe()
        self._last_probe = self.clock()
        took = self._last_probe - now
        self.probes += 1
        self._fastest = min(self._fastest, took)
        if took > self._fastest + self.busy_margin:
            self.busy_probes += 1
            self.backoff = min(self.max_backoff, max(FIRST_BACKOFF, self.backoff * 2.0))
            return
        self.backoff *= 0.5 ** (since / self.half_life)
        if self.backoff < MIN_BACKOFF:
            self.backoff = 0.0

    def summary(self) -> dict[str, float]:
        return {
            "waits": self.waits,
            "probes": self.probes,
            "busy_probes": self.busy_probes,
            "slept": round(self.slept, 3),
        }
