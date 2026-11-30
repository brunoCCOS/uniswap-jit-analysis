"""Schema/aggregation regressions for reusable analysis scripts."""
import importlib.util
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'scripts' / 'analysis' / 'compare_optimizer_performance.py'
spec=importlib.util.spec_from_file_location('compare_optimizer_performance',SOURCE)
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class TestAnalysis(unittest.TestCase):
    def test_repeats_are_not_multiple_economic_swaps(self):
        r=dict(pool_id='pool_a',block_number='1',transaction_hash='0xabc',
               observed_utility_usd='-2',kh_utility_usd='0',combinatorial_utility_usd='0',
               kh_selection_elapsed_s='0.1',comb_selection_elapsed_s='0.4',comb_candidate_count='2')
        rows=[dict(r,repeat='0'),dict(r,repeat='1',kh_selection_elapsed_s='0.3',comb_selection_elapsed_s='0.9')]
        m=mod.summarize(rows,.01)
        self.assertEqual(m['comparable_swaps'],1)
        self.assertEqual(m['gain_sum_usd'],2)
        self.assertEqual(m['timed_executions'],2)
        self.assertAlmostEqual(m['kh_selection_elapsed_s_median'],.2)
        self.assertEqual(m['kh_comb_agree_swaps'],1)
    def test_missing_not_equated_to_zero(self):
        rows=[{'pool_id':'pool_a','block_number':'2','transaction_hash':'0xdef',
              'observed_utility_usd':'-1', 'kh_utility_usd':'','combinatorial_utility_usd':'0'}]
        m=mod.summarize(rows,.01)
        self.assertEqual(m['comparable_swaps'],0)
        self.assertEqual(m['unpaired_swaps'],1)
    def test_no_nan_is_accepted(self):
        self.assertIsNone(mod.num({'value':'NaN'},'value'))
        self.assertIsNone(mod.num({'value':'Infinity'},'value'))
    def test_duplicate_files_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.csv'
            p.write_text('pool_id,block_number,transaction_hash,observed_utility_usd,kh_utility_usd,combinatorial_utility_usd\npool,1,0xabc,1,1,1\n')
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                mod.read_csvs([p,p])

if __name__=='__main__': unittest.main()

class TestRepeatedRunQuality(unittest.TestCase):
    def test_per_swap_median_and_consistency(self):
        base=dict(pool_id='p',block_number='1',transaction_hash='0xabc',
                  observed_utility_usd='-4',kh_utility_usd='0',
                  combinatorial_utility_usd='0',comb_candidate_count='3')
        rows=[dict(base,repeat=str(i),kh_selection_elapsed_s=str(t),
                   comb_selection_elapsed_s=str(t*2)) for i,t in enumerate([.1,.2,.3])]
        m=mod.summarize(rows,.01)
        self.assertEqual(m['comparable_swaps'],1)
        self.assertEqual(m['timed_executions'],3)
        self.assertEqual(m['repetitions_min'],3)
        self.assertEqual(m['repetitions_max'],3)
        self.assertEqual(m['economic_repeat_inconsistency_swaps'],0)
        self.assertEqual(m['candidate_count_repeat_inconsistency_swaps'],0)
        self.assertAlmostEqual(m['kh_selection_elapsed_s_per_swap_median_of_medians'],.2)
        self.assertEqual(m['kh_selection_elapsed_s_repeatable_swaps_n'],1)
    def test_detect_changed_solution(self):
        base=dict(pool_id='p',block_number='1',transaction_hash='0xabc',
                  observed_utility_usd='-4',kh_utility_usd='0',
                  combinatorial_utility_usd='0',comb_candidate_count='3')
        m=mod.summarize([dict(base,repeat='0'),dict(base,repeat='1',kh_utility_usd='1',comb_candidate_count='4')],.01)
        self.assertEqual(m['economic_repeat_inconsistency_swaps'],1)
        self.assertEqual(m['candidate_count_repeat_inconsistency_swaps'],1)
