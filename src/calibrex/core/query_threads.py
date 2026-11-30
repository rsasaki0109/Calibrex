"""How many threads the nearest-neighbour queries of the LiDAR estimators use.

This is an execution setting, not a method option: a KD-tree query answers each point on
its own, so the thread count changes how long a query takes and nothing else. It is
therefore kept out of the estimator options, the artifacts and the cache keys.

The setting is process-wide. ``calibrex check``, ``estimate`` and ``drift`` set it from
``--threads``; a library caller sets it with :func:`query_threads` or the
``CALIBREX_QUERY_THREADS`` environment variable. Unset, queries run on one thread, as
they always did.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager

ENV = "CALIBREX_QUERY_THREADS"
_threads: int | None = None


def available_threads() -> int:
    """The CPUs this process may run on."""

    if sys.platform == "linux":  # the affinity mask, which a container or taskset narrows
        return max(len(os.sched_getaffinity(0)), 1)
    return max(os.cpu_count() or 1, 1)


def _from_environment() -> int:
    text = os.environ.get(ENV, "").strip()
    if not text:
        return 1
    try:
        count = int(text)
    except ValueError:
        raise ValueError(f"{ENV} must be an integer, got {text!r}") from None
    return available_threads() if count <= 0 else count


PARALLEL_MIN_QUERIES = 2048
"""Below this many query points a KD-tree query runs on one thread.

scipy starts a Python thread per worker on every query, and the LiDAR estimators issue
many small queries (the normals of a few newly touched points): on a 30 s Livox bag the
check started some 170,000 threads, whose start and join cost more than the queries.
"""


def query_workers(configured: int = 1, queries: int | None = None) -> int:
    """``workers=`` for a KD-tree query of ``queries`` points.

    An estimator option that asks for more than one worker is kept as given; the default
    of one follows the process setting. A query of fewer than ``PARALLEL_MIN_QUERIES``
    points runs on one thread whatever the setting: each point is answered on its own, so
    the result is the same, and a small query is faster without starting threads.
    """

    if configured != 1:
        return configured
    if queries is not None and queries < PARALLEL_MIN_QUERIES:
        return 1
    return _threads if _threads is not None else _from_environment()


@contextmanager
def query_threads(count: int | None) -> Iterator[None]:
    """Run the enclosed queries on ``count`` threads (0 or less: every available CPU).

    ``None`` leaves the setting as it is.
    """

    global _threads
    previous = _threads
    if count is not None:
        _threads = available_threads() if count <= 0 else count
    try:
        yield
    finally:
        _threads = previous
