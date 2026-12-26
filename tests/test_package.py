"""Tests for the `plato_training_casino` package surface."""

import plato_training_casino
from plato_training_casino import TrainingCasino
from plato_training_casino.casino import TrainingCasino as CasinoTrainingCasino


def test_package_exports_training_casino():
    assert plato_training_casino.TrainingCasino is TrainingCasino


def test_package_and_module_export_the_same_class():
    assert TrainingCasino is CasinoTrainingCasino


def test_all_lists_the_public_names():
    assert plato_training_casino.__all__ == ["TrainingCasino"]


def test_version_is_a_non_empty_string():
    assert isinstance(plato_training_casino.__version__, str)
    assert plato_training_casino.__version__


def test_public_api_is_available():
    for attribute in ("deal", "deal_curriculum", "weighted_deal", "table_size"):
        assert callable(getattr(TrainingCasino, attribute))
    assert isinstance(TrainingCasino.table_names, property)


def test_tables_are_shared_class_state():
    assert TrainingCasino.TABLES is TrainingCasino.TABLES
    assert len(TrainingCasino.TABLES) == 5