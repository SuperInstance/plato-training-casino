"""Stochastic training data generator with curriculum ordering."""

from __future__ import annotations

import hashlib
import random
import time
from typing import Optional


class TrainingCasino:
    """Deals training rows out of the fleet knowledge tables.

    Every instance owns its own RNG, so two casinos created with the same
    seed produce the same sequence of deals.
    """

    TABLES = {
        "deadband_p0": ["P0: validate before scoring", "P0: reject if confidence < 0.3", "P0: content must be >= 10 chars"],
        "tile_ops": ["validate, score, dedup, store, search, rank", "tiles are discrete knowledge units", "tile pipeline has 14 steps"],
        "i2i": ["I2I protocol: git-based messaging", "bottles in for-fleet/ directories", "beachcomb every 30 minutes"],
        "constraint_theory": ["Pythagorean triples snap exactly", "zero drift, every machine", "CT is 4% faster than float"],
        "boundary": ["confidence threshold is 0.3", "keyword gating at 0.01 overlap", "temporal freshness: 7-day window"],
    }

    def __init__(self, seed: Optional[int] = None):
        # `seed or ...` would discard a seed of 0, so the check has to be
        # against None: 0 is a perfectly valid seed.
        self.seed = int(time.time() * 1000) % (2**32) if seed is None else int(seed)
        self._rng = random.Random(self.seed)

    def _hash(self, table: str, index: int) -> int:
        return int(hashlib.sha256(f"{table}:{index}:{self.seed}".encode()).hexdigest(), 16)

    def deal(self, table: str, count: int = 1) -> list[str]:
        """Deal ``count`` rows from ``table``.

        Unknown tables deal nothing, and a non-positive count deals nothing.
        """
        rows = self.TABLES.get(table, [])
        if not rows:
            return []
        dealt = []
        for i in range(count):
            idx = self._hash(table, i) % len(rows)
            dealt.append(rows[idx])
        return dealt

    def deal_curriculum(self, count: int = 10) -> list[tuple[str, str]]:
        """Deal ``count`` (table, row) pairs in a shuffled curriculum order."""
        order = list(self.TABLES.keys())
        self._rng.shuffle(order)
        # Round the per-table quota up, otherwise a request that is not a
        # multiple of the table count comes up short (12 rows over 5 tables
        # used to deal only 10).
        per_table = max(1, -(-count // len(order)))
        result = []
        for table in order:
            for item in self.deal(table, per_table):
                result.append((table, item))
        self._rng.shuffle(result)
        return result[:count]

    def weighted_deal(self, weights: dict[str, float], count: int = 5) -> list[tuple[str, str]]:
        """Deal ``count`` (table, row) pairs, choosing tables by ``weights``.

        Tables that are not part of :data:`TABLES` have no rows to deal and
        are skipped, so the result can be shorter than ``count``.
        """
        if not weights:
            raise ValueError("weights must not be empty")
        tables = list(weights.keys())
        w = [float(weights[t]) for t in tables]
        if any(x < 0 for x in w):
            raise ValueError("weights must be non-negative")
        if sum(w) <= 0:
            raise ValueError("weights must sum to a positive value")
        result = []
        for _ in range(count):
            table = self._rng.choices(tables, weights=w, k=1)[0]
            items = self.deal(table, 1)
            if items:
                result.append((table, items[0]))
        return result

    @property
    def table_names(self) -> list[str]:
        return list(self.TABLES.keys())

    def table_size(self, table: str) -> int:
        return len(self.TABLES.get(table, []))
