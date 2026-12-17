"""Real optimizer smoke tests: budget, scoring, and diagnostics in both directions."""
from decimal import Decimal
import time

import pytest

from optimization.utility import Utility
from uniswap_utils.state import State
from uniswap_utils.swap import Swap
from uniswap_utils.utils import get_sqrt_price_from_tick


@pytest.mark.parametrize('zero_for_one', [True, False])
@pytest.mark.parametrize('method', ['analytical', 'combinatorial'])
def test_real_selection_and_reported_score(zero_for_one, method):
    state = State(get_sqrt_price_from_tick(0, 18, 18)*Decimal('1.0002'),
                  {k*10: Decimal(100) for k in range(-60, 61)}, 10, Decimal('.003'), 18, 18)
    utility = Utility(Swap(Decimal('.5'), zero_for_one, state), 1, 1)
    options = dict(time_constrain=None, max_number_pos=100, max_iter=5) if method == 'combinatorial' else {}
    started = time.perf_counter()
    positions = utility.optimize(10, method=method, **options)
    elapsed = time.perf_counter()-started
    assert elapsed >= 0 and positions
    components = utility.positions_utility_components(positions)
    assert components['initial_value_usd'] <= 10*(1+1e-10)
    assert components['fees_usd'] + components['inventory_pnl_usd'] == pytest.approx(components['utility_usd'])
    assert float(utility.positions_utility(positions)) == pytest.approx(components['utility_usd'])
    if method == 'analytical':
        meta = utility.last_analytical_metadata
        assert meta['selection_model'] == 'KH_closed_form'
        assert meta['candidate_pairs'] > 0
        assert meta['analytical_score_status'] == 'ranked_pairwise_candidates'
        assert meta['analytical_selection_utility_usd'] is not None
    else:
        meta = utility.last_optimizer_metadata
        assert meta['status'] == 'completed' and meta['candidate_count'] > 1
        assert float(meta['best_utility']) == pytest.approx(components['utility_usd'])
