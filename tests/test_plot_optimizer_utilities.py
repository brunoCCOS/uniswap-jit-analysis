"""Unit and integration checks for plot_optimizer_utilities.py."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from plot_optimizer_utilities import generate, reference_rmse, EXPECTED

class TestUtilities(unittest.TestCase):
    def test_rmse_and_undefined_nrmse(self):
        x=np.array([1.,2.,3.,4.]);y=x+2
        s=reference_rmse(x,y)
        self.assertAlmostEqual(s['rmse_usd'],2)
        self.assertAlmostEqual(s['reference_iqr_usd'],1.5)
        self.assertAlmostEqual(s['nrmse_iqr'],4/3)
        self.assertIsNone(reference_rmse(np.array([0.,0.]),np.array([1.,2.]))['nrmse_iqr'])
    def test_complete_outputs_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d)
            data=pd.DataFrame({'pool_id':['1']*5,'is_jit':[True]*5,
              'observed_utility_usd':[-10,0,1,2,5],
              'kh_utility_usd':[0,0,2,2,6],
              'combinatorial_utility_usd':[0,0,2,2,float('nan')]})
            src=d/'input.csv';data.to_csv(src,index=False)
            summary,manifest=generate(src,d/'output',pool='1')
            self.assertEqual(summary['n_jit_rows'],5)
            self.assertEqual(summary['n_matched_swaps'],4)
            self.assertEqual(manifest['verified_count'],len(EXPECTED))
            self.assertTrue(all((d/'output'/name).stat().st_size>0 for name in EXPECTED))
            self.assertEqual(summary['agreement']['tie'],4)
            t=pd.read_csv(d/'output'/'utility_descriptive_statistics.csv')
            self.assertEqual(len(t),3)
            self.assertIn('p95_usd',t.columns)
    def test_historical_enriched_schema(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);src=d/'historical.csv'
            pd.DataFrame({'is_jit':[True,False,True],
              'actual_utility_usd':[-1,2,5],
              'kh_optimal_utility_usd':[0,9,None],
              'optimal_utility_usd':[0,9,6]}).to_csv(src,index=False)
            summ,_=generate(src,d/'o')
            self.assertEqual((summ['n_jit_rows'],summ['n_matched_swaps']),(2,1))
            self.assertTrue(summ['input_is_historical_enriched'])

if __name__=='__main__':unittest.main()
