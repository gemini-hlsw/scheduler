# Copyright (c) 2016-2026 Association of Universities for Research in Astronomy, Inc. (AURA)
# For license information see LICENSE or https://opensource.org/licenses/BSD-3-Clause
from threading import Lock
from typing import FrozenSet, Iterable

__all__ = [
    'IgnoredObservations',
    'ignored_observations',
]


class IgnoredObservations:
    """
    The observations the operators chose to leave out of the operation plans, held in memory.

    Each entry is an observation label (G-2026B-0331-Q-0001) or a program label (G-2026B-0331-Q),
    which ignores every observation of that program.

    A threading Lock and not an asyncio one: the GraphQL mutations write here from the server's
    event loop, while the operation run reads it from its own loop in a worker thread.
    """

    def __init__(self) -> None:
        self._ignored: FrozenSet[str] = frozenset()
        self._lock = Lock()

    def get(self) -> FrozenSet[str]:
        with self._lock:
            return self._ignored

    def set_ignored(self, ids: Iterable[str], ignored: bool) -> FrozenSet[str]:
        with self._lock:
            if ignored:
                self._ignored = self._ignored.union(ids)
            else:
                self._ignored = self._ignored.difference(ids)
            return self._ignored

    def reset(self) -> FrozenSet[str]:
        with self._lock:
            self._ignored = frozenset()
            return self._ignored


ignored_observations = IgnoredObservations()  # Singleton
