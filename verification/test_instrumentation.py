"""Candidate-cap metadata and liquidity scaling, without machine-specific paths."""
from decimal import Decimal

import pytest

from src import optimizers as opt
from src.enricher import _empty_swap_record
from optimization.utility import Utility
from uniswap_utils.state import State
from uniswap_utils.swap import Swap
from uniswap_utils.utils import get_sqrt_price_from_tick


@pytest.mark.parametrize('kind', ['zero', 'positive'])
def test_wrapper_preserves_status_and_scaled_liquidity(monkeypatch, optimizer_args, utility_stub, kind):
    utility = utility_stub(kind, status='candidate_cap')
    monkeypatch.setattr(opt, '_build_jit_objects', lambda *args: (utility, Decimal(10)))
    result = opt.run_simulation_optimizer(**optimizer_args, time_constrain=20)
    assert result is not None
    assert result['comb_status'] == 'candidate_cap'
    assert result['comb_candidate_count'] == 2 and result['comb_truncated'] is True
    assert result['optimal_utility_usd'] == (0 if kind == 'zero' else 1.5)
    assert result['optimal_jit_liquidity'] == (0 if kind == 'zero' else 20)


@pytest.mark.parametrize('cap', [1, 2, 5, 100])
def test_real_optimizer_candidate_cap(cap):
    state = State(get_sqrt_price_from_tick(0, 18, 18)*Decimal('1.0002'),
                  {k*10: Decimal(100) for k in range(-60, 61)}, 10, Decimal('.003'), 18, 18)
    utility = Utility(Swap(Decimal('.5'), True, state), 1, 1)
    utility.optimize(10, method='combinatorial', time_constrain=None,
                     max_number_pos=cap, max_iter=5)
    meta = utility.last_optimizer_metadata
    assert meta['candidate_count'] == min(cap, meta['search_space_size'])
    truncated = cap < meta['search_space_size']
    assert meta['status'] == ('candidate_cap' if truncated else 'completed')
    assert meta['truncated'] == truncated
    assert not meta['timed_out']


def test_pipeline_schema_exposes_instrumentation():
    record = _empty_swap_record()
    for key in ('comb_status', 'comb_candidate_count', 'comb_elapsed_s',
                'comb_timed_out', 'comb_truncated', 'comb_time_limit_s'):
        assert key in record
