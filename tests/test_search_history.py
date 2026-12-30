"""Offline valuation must not change the elapsed times published by the search."""

import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import polars as pl

from src.detector import JITSandwich
from src.enricher import run_search_history


class TestHistoryValuation(TestCase):
    def test_values_every_event_after_search_and_reuses_identical_allocations(self):
        allocation = [{"lower_tick": 0, "upper_tick": 60, "liquidity": 1.0}]
        records = [
            {"elapsed_s": 0.0, "selection_score": 0.0, "allocation": []},
            {"elapsed_s": 0.1, "selection_score": 1.0, "allocation": allocation},
            {"elapsed_s": 0.2, "selection_score": 2.0, "allocation": allocation},
        ]
        for index, record in enumerate(records):
            record.update(
                candidates_evaluated=index * 2,
                search_space_size=4,
                search_units_resolved=index,
                search_space_unit="test_units",
            )
        test = self

        class FakeUtility:
            finished = False
            evaluations = 0

            def optimize_with_history(self, *args, **kwargs):
                self.finished = True
                return {
                    "status": "deadline",
                    "search_completed": False,
                    "optimality_certified": False,
                    "history": records,
                    "candidates_evaluated": 7,
                    "search_space_size": 4,
                    "search_units_resolved": 3,
                    "search_space_unit": "test_units",
                }

            def positions_utility_components(self, positions, psi):
                test.assertTrue(self.finished)
                self.evaluations += 1
                return {"utility_usd": 3.0, "fees_usd": 4.0, "inventory_pnl_usd": -1.0}

        utility = FakeUtility()
        jit = JITSandwich(1, "owner", "mint", 0, "burn", 2, 0, 60, 1, 1, "full", 0)
        args = {
            "state": {
                "tick": 0,
                "sqrt_x96": 1 << 96,
                "active_liq": 1,
                "tick_deltas": {},
            },
            "jit": asdict(jit),
            "amount_in_raw": 1,
            "direction_up": False,
            "p0": 1,
            "p1": 1,
            "active_liq_start": 1,
            "budget": 10,
        }
        inputs = pl.DataFrame(
            {"swap_id": ["swap"], "payload": [json.dumps({"args": args})]}
        )
        with patch("src.enricher._build_jit_objects", return_value=(utility, None)):
            history, runs = run_search_history(
                inputs, SimpleNamespace(), "analytical", 0.8, 1, 1
            )
        self.assertEqual(history["elapsed_s"].to_list(), [0, 0.1, 0.2])
        self.assertEqual(history["utility_usd"].to_list(), [0, 3, 3])
        self.assertEqual(utility.evaluations, 1)
        self.assertEqual(history["candidates_evaluated"].to_list(), [0, 2, 4])
        self.assertEqual(runs["candidates_evaluated"][0], 7)
        self.assertFalse(runs["search_completed"][0])
        self.assertFalse(runs["optimality_certified"][0])
        self.assertFalse(any("elapsed" in name for name in runs.columns))
