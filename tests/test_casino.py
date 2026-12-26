"""Tests for the `plato_training_casino.casino` module.

The suite is fully deterministic: every casino under test is created with an
explicit seed, and no test depends on wall-clock time, the network or sleep.
"""

import pytest

from plato_training_casino import TrainingCasino


ALL_TABLES = (
    "deadband_p0",
    "tile_ops",
    "i2i",
    "constraint_theory",
    "boundary",
)


# --------------------------------------------------------------------------
# Table catalogue
# --------------------------------------------------------------------------


def test_every_table_has_rows():
    for name, rows in TrainingCasino.TABLES.items():
        assert rows, f"table {name} has no rows"
        assert all(isinstance(row, str) and row for row in rows)


def test_catalogue_holds_the_five_known_tables():
    assert set(TrainingCasino.TABLES) == set(ALL_TABLES)


def test_table_names_lists_all_tables():
    casino = TrainingCasino(seed=1)
    assert casino.table_names == list(ALL_TABLES)


def test_table_names_is_a_copy():
    casino = TrainingCasino(seed=1)
    names = casino.table_names
    names.append("mutated")
    assert "mutated" not in casino.table_names
    assert "mutated" not in TrainingCasino.TABLES


def test_table_size_for_known_table():
    casino = TrainingCasino(seed=1)
    for name in ALL_TABLES:
        assert casino.table_size(name) == len(TrainingCasino.TABLES[name])


def test_table_size_for_unknown_table_is_zero():
    casino = TrainingCasino(seed=1)
    assert casino.table_size("no_such_table") == 0


# --------------------------------------------------------------------------
# deal()
# --------------------------------------------------------------------------


def test_deal_returns_requested_count():
    casino = TrainingCasino(seed=7)
    for count in (1, 2, 3, 5, 10):
        assert len(casino.deal("tile_ops", count)) == count


def test_deal_returns_rows_of_the_requested_table():
    casino = TrainingCasino(seed=7)
    rows = casino.deal("i2i", 6)
    assert rows
    for row in rows:
        assert row in TrainingCasino.TABLES["i2i"]


def test_deal_defaults_to_a_single_row():
    casino = TrainingCasino(seed=7)
    assert len(casino.deal("boundary")) == 1


def test_deal_unknown_table_returns_empty_list():
    casino = TrainingCasino(seed=7)
    assert casino.deal("no_such_table", 5) == []


def test_deal_zero_count_returns_empty_list():
    casino = TrainingCasino(seed=7)
    assert casino.deal("tile_ops", 0) == []


def test_deal_negative_count_returns_empty_list():
    casino = TrainingCasino(seed=7)
    assert casino.deal("tile_ops", -3) == []


def test_deal_is_deterministic_for_the_same_seed():
    first = TrainingCasino(seed=42).deal("deadband_p0", 3)
    second = TrainingCasino(seed=42).deal("deadband_p0", 3)
    assert first == second


def test_deal_is_stable_across_calls_on_one_instance():
    casino = TrainingCasino(seed=42)
    assert casino.deal("deadband_p0", 3) == casino.deal("deadband_p0", 3)


def test_deal_can_repeat_a_row_when_count_exceeds_table_size():
    casino = TrainingCasino(seed=11)
    rows = casino.deal("boundary", 9)
    assert len(rows) == 9
    assert len(set(rows)) <= len(TrainingCasino.TABLES["boundary"])


# --------------------------------------------------------------------------
# deal_curriculum()
# --------------------------------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 3, 5, 7, 10, 12, 20, 33])
def test_deal_curriculum_length_matches_count(count):
    # Regression: the per-table quota used to truncate the request, so
    # count=12 over five tables dealt only 10 rows.
    casino = TrainingCasino(seed=3)
    assert len(casino.deal_curriculum(count)) == count


def test_deal_curriculum_zero_count_is_empty():
    casino = TrainingCasino(seed=3)
    assert casino.deal_curriculum(0) == []


def test_deal_curriculum_pairs_are_well_formed():
    casino = TrainingCasino(seed=3)
    for table, item in casino.deal_curriculum(10):
        assert table in TrainingCasino.TABLES
        assert item in TrainingCasino.TABLES[table]


def test_deal_curriculum_covers_every_table():
    casino = TrainingCasino(seed=3)
    tables = [table for table, _ in casino.deal_curriculum(10)]
    assert set(tables) == set(ALL_TABLES)


def test_deal_curriculum_is_deterministic_for_the_same_seed():
    first = TrainingCasino(seed=99).deal_curriculum(10)
    second = TrainingCasino(seed=99).deal_curriculum(10)
    assert first == second


def test_deal_curriculum_varies_across_seeds():
    curricula = {
        tuple(TrainingCasino(seed=seed).deal_curriculum(10)) for seed in range(20)
    }
    assert len(curricula) > 1


def test_deal_curriculum_does_not_mutate_the_catalogue():
    casino = TrainingCasino(seed=3)
    before = dict(TrainingCasino.TABLES)
    casino.deal_curriculum(10)
    assert TrainingCasino.TABLES == before


# --------------------------------------------------------------------------
# weighted_deal()
# --------------------------------------------------------------------------


def test_weighted_deal_length_matches_count():
    casino = TrainingCasino(seed=5)
    weights = {"deadband_p0": 1.0, "tile_ops": 2.0, "i2i": 3.0}
    assert len(casino.weighted_deal(weights, 7)) == 7


def test_weighted_deal_zero_count_is_empty():
    casino = TrainingCasino(seed=5)
    assert casino.weighted_deal({"tile_ops": 1.0}, 0) == []


def test_weighted_deal_pairs_are_well_formed():
    casino = TrainingCasino(seed=5)
    weights = {"deadband_p0": 1.0, "i2i": 1.0}
    for table, item in casino.weighted_deal(weights, 10):
        assert table in TrainingCasino.TABLES
        assert item in TrainingCasino.TABLES[table]


def test_weighted_deal_only_uses_tables_with_rows():
    casino = TrainingCasino(seed=5)
    weights = {"deadband_p0": 1.0, "no_such_table": 1.0}
    for table, _ in casino.weighted_deal(weights, 10):
        assert table == "deadband_p0"


def test_weighted_deal_skips_tables_without_rows():
    casino = TrainingCasino(seed=5)
    assert casino.weighted_deal({"no_such_table": 1.0}, 5) == []


def test_weighted_deal_never_picks_a_zero_weight_table():
    casino = TrainingCasino(seed=5)
    weights = {"deadband_p0": 0.0, "tile_ops": 1.0}
    for table, _ in casino.weighted_deal(weights, 20):
        assert table == "tile_ops"


def test_weighted_deal_is_deterministic_for_the_same_seed():
    weights = {"deadband_p0": 1.0, "tile_ops": 2.0}
    first = TrainingCasino(seed=21).weighted_deal(weights, 10)
    second = TrainingCasino(seed=21).weighted_deal(weights, 10)
    assert first == second


def test_weighted_deal_varies_across_seeds():
    weights = {"deadband_p0": 1.0, "tile_ops": 1.0, "i2i": 1.0}
    deals = {
        tuple(TrainingCasino(seed=seed).weighted_deal(weights, 10))
        for seed in range(20)
    }
    assert len(deals) > 1


def test_weighted_deal_rejects_empty_weights():
    casino = TrainingCasino(seed=5)
    with pytest.raises(ValueError):
        casino.weighted_deal({}, 5)


def test_weighted_deal_rejects_all_zero_weights():
    casino = TrainingCasino(seed=5)
    with pytest.raises(ValueError):
        casino.weighted_deal({"deadband_p0": 0.0}, 5)


def test_weighted_deal_rejects_negative_weights():
    casino = TrainingCasino(seed=5)
    with pytest.raises(ValueError):
        casino.weighted_deal({"deadband_p0": -1.0, "tile_ops": 1.0}, 5)


# --------------------------------------------------------------------------
# Seeding
# --------------------------------------------------------------------------


def test_explicit_seed_is_preserved():
    assert TrainingCasino(seed=12345).seed == 12345


def test_seed_zero_is_honoured():
    # Regression: `seed or ...` treated 0 as "no seed given" and fell back
    # to the wall clock, so seed 0 was not reproducible.
    casino = TrainingCasino(seed=0)
    assert casino.seed == 0
    assert casino.deal_curriculum(10) == TrainingCasino(seed=0).deal_curriculum(10)


def test_seed_is_coerced_to_int():
    assert TrainingCasino(seed=3.9).seed == 3


def test_missing_seed_generates_a_bounded_int():
    casino = TrainingCasino()
    assert isinstance(casino.seed, int)
    assert 0 <= casino.seed < 2**32


def test_two_instances_do_not_share_rng_state():
    first = TrainingCasino(seed=8)
    second = TrainingCasino(seed=8)
    first.deal_curriculum(10)
    # The second casino must still be at the start of its own sequence.
    assert second.deal_curriculum(10) == TrainingCasino(seed=8).deal_curriculum(10)