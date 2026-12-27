import random

import numpy as np

from experiments._common import seed_everything, seed_values
from experiments.phase4_real_data import DigitContinualTrainer
from baselines import DynamicSparseNetwork, FixedMLP


def test_seed_everything_reproduces_python_numpy_and_generator_streams() -> None:
    first_rng = seed_everything(413)
    first = (random.random(), float(np.random.random()), float(first_rng.random()))
    second_rng = seed_everything(413)
    second = (random.random(), float(np.random.random()), float(second_rng.random()))
    assert first == second


def test_seed_range_requires_at_least_three_runs() -> None:
    assert seed_values(7, 3) == [7, 8, 9]
    try:
        seed_values(7, 2)
    except ValueError as error:
        assert "at least 3 seeds" in str(error)
    else:
        raise AssertionError("seed range smaller than three should be rejected")


def test_digit_evaluation_resets_hidden_state_between_examples() -> None:
    trainer = DigitContinualTrainer(seed=13, quick=True)
    first = trainer.evaluate(0)
    second = trainer.evaluate(0)
    assert first == second


def test_sparse_baseline_preserves_fixed_baseline_parameter_and_mac_budget() -> None:
    fixed = FixedMLP(2, 16, 3, seed=31, density=0.68)
    sparse = DynamicSparseNetwork(2, 16, 3, seed=31, density=0.68)
    budget = (fixed.active_parameters, fixed.macs_per_sample)
    assert (sparse.active_parameters, sparse.macs_per_sample) == budget
    for _ in range(5):
        sparse.rewire()
        assert (sparse.active_parameters, sparse.macs_per_sample) == budget
