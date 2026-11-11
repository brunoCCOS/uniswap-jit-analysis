"""Regression tests for economic-only optimizer comparison."""
import csv
import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'scripts' / 'analysis' / 'compare_optimizer_performance.py'
spec = importlib.util.spec_from_file_location('compare_optimizer_performance', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

COLUMNS = ['pool_id','block_number','transaction_hash','is_jit',
           'actual_utility_usd','kh_optimal_utility_usd','optimal_utility_usd',
           'kh_selection_elapsed_s']


class EconomicAnalysisTests(unittest.TestCase):
    def test_zero_is_valid_missing_is_not(self):
        rows = [dict(pool_id='p', observed=-2, kh=None, combinatorial=0),
                dict(pool_id='p', observed=4, kh=4, combinatorial=4)]
        result = module.summarize(rows, .01)
        self.assertEqual(result['jit_swaps'], 2)
        self.assertEqual(result['three_way_comparable_n'], 1)
        self.assertEqual(result['observed_vs_combinatorial_n'], 2)
        self.assertEqual(result['combinatorial_gain_sum_usd'], 2)
        self.assertEqual(result['kh_vs_combinatorial_tied_n'], 1)

    def test_only_jit_rows_are_compared_and_no_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'swaps.csv'
            with f.open('w',newline='') as fh:
                writer=csv.DictWriter(fh,fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerow(dict(pool_id='p',block_number=1,transaction_hash='0xa',is_jit=True,
                                     actual_utility_usd=-2,kh_optimal_utility_usd=0,optimal_utility_usd=0,
                                     kh_selection_elapsed_s=.1))
                writer.writerow(dict(pool_id='p',block_number=2,transaction_hash='0xb',is_jit=False,
                                     actual_utility_usd=100,kh_optimal_utility_usd=100,optimal_utility_usd=100))
            out=Path(tmp)/'result'
            module.main([str(f),'--output-dir',str(out)])
            summary=json.loads((out/'optimizer_utility_summary.json').read_text())
            self.assertEqual(summary['overall']['jit_swaps'],1)
            self.assertEqual(summary['overall']['combinatorial_gain_sum_usd'],2)
            self.assertNotIn('kh_selection_elapsed_s_median',summary['overall'])
            self.assertTrue((out/'optimizer_utility_report.md').exists())

    def test_gzip_and_duplicate_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'events.csv.gz'
            with gzip.open(p,'wt',newline='') as fh:
                writer=csv.DictWriter(fh,fieldnames=COLUMNS)
                writer.writeheader()
                writer.writerow(dict(pool_id='p',block_number=1,transaction_hash='0xa',is_jit='true',
                                     actual_utility_usd='-1',kh_optimal_utility_usd='',optimal_utility_usd='0'))
            self.assertEqual(len(module.read_enriched([p])),1)
            with self.assertRaisesRegex(ValueError,'Duplicate'):
                module.read_enriched([p,p])

    def test_nonfinite_values_missing(self):
        self.assertIsNone(module._number('nan'))
        self.assertIsNone(module._number('inf'))
        self.assertIsNone(module._number(''))

if __name__=='__main__': unittest.main()
