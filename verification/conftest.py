"""Portable fixtures for the optimizer bridge verification tests."""
from dataclasses import dataclass
from decimal import Decimal

import pytest


@dataclass
class StubPosition:
    liq: Decimal
    lower_tick: int = 0
    upper_tick: int = 10


class StubUtility:
    def __init__(self, kind='positive', status='completed'):
        self.kind = kind
        self.score = 0. if kind == 'zero' else 1.5
        self.last_optimizer_metadata = dict(
            status=status, candidate_count=2, elapsed_s=.02, timed_out=False,
            truncated=status == 'candidate_cap', best_utility=self.score)
        self.last_analytical_metadata = dict(
            selection_model='KH_closed_form', analytical_selection_utility_usd=1.4,
            analytical_score_status='ranked_pairwise_candidates', candidate_pairs=1)

    def optimize(self, budget, method, **kwargs):
        if method == 'analytical' and self.kind == 'empty':
            return []
        return [StubPosition(Decimal(0 if self.kind == 'zero' else 2))]

    def positions_utility_components(self, positions, *, psi=1.):
        return dict(utility_usd=self.score, fees_usd=self.score, inventory_pnl_usd=0.,
                    initial_value_usd=0., final_value_usd=0.)


@pytest.fixture
def optimizer_args():
    return dict(state=None, initial_sqrt=1, initial_tick=0, active_liq_start=0,
                jit=None, cfg=None, p0=1, p1=1, direction_up=True,
                amount_in_raw=1, no_jit_final_tick=0, budget=100)


@pytest.fixture
def utility_stub():
    return StubUtility
