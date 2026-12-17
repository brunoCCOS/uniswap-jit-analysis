"""Timing and score propagation through the actual bridge, without a pool replay."""
from decimal import Decimal

import pytest

from src import optimizers as opt
from src.enricher import _empty_swap_record


@pytest.mark.parametrize('kind', ['positive', 'empty'])
def test_wrapper_timing_and_selection_score(monkeypatch, optimizer_args, utility_stub, kind):
    utility = utility_stub(kind)
    monkeypatch.setattr(opt, '_build_jit_objects', lambda *args: (utility, Decimal(10)))
    kh = opt.run_analytical_optimizer(**optimizer_args)
    comb = opt.run_simulation_optimizer(**optimizer_args, time_constrain=None)
    assert kh is not None and comb is not None
    assert kh['kh_optimal_utility_usd'] == (0 if kind == 'empty' else 1.5)
    assert 0 <= kh['kh_selection_elapsed_s'] <= kh['kh_total_elapsed_s']
    assert kh['kh_selection_utility_analytical_usd'] == 1.4
    assert 0 <= comb['comb_selection_elapsed_s'] <= comb['comb_total_elapsed_s']
    assert comb['comb_candidate_count'] == 2
    assert comb['optimal_jit_liquidity'] == 20


def test_output_schema_contains_timing_and_scores():
    record = _empty_swap_record()
    for name in ('kh_selection_elapsed_s', 'kh_total_elapsed_s',
                 'kh_selection_utility_analytical_usd', 'kh_selection_score_status',
                 'comb_selection_elapsed_s', 'comb_total_elapsed_s', 'comb_selection_utility_usd'):
        assert name in record
