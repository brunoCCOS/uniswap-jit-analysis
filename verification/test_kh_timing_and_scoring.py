"""Instrumented (not algorithmically modified) KH vs combinatorial smoke tests."""
from decimal import Decimal
from pathlib import Path
import sys, time, json, contextlib, io
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'JITUniswapOptimization')]
from uniswap_utils.state import State
from uniswap_utils.swap import Swap
from uniswap_utils.utils import get_sqrt_price_from_tick
from optimization.utility import Utility
from optimization.analytical import AnalyticalOptimizer
from uniswap_utils.position import Position

records=[]
st=State(get_sqrt_price_from_tick(0,18,18)*Decimal('1.0002'),{k*10:Decimal('100') for k in range(-60,61)},10,Decimal('.003'),18,18)
for direction in (True,False):
    for method in ('analytical','combinatorial'):
        u=Utility(Swap(Decimal('0.5'), direction, st),1,1)
        t=time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            positions=u.optimize(10.0,method=method,**({'time_constrain':None,'max_number_pos':100,'max_iter':5} if method=='combinatorial' else {}))
        elapsed=time.perf_counter()-t
        report=float(u.positions_utility(positions)) if positions else 0.0
        meta=u.last_analytical_metadata if method=='analytical' else u.last_optimizer_metadata
        assert elapsed>=0 and meta
        if method=='analytical':
            assert meta['selection_model']=='KH_closed_form'
            assert meta['candidate_pairs']>0
            assert meta['analytical_score_status']=='ranked_pairwise_candidates'
            assert meta['analytical_selection_utility_usd'] is not None
            selected=float(meta['analytical_selection_utility_usd'])
        else:
            assert meta['status']=='completed' and meta['candidate_count']>1
            selected=float(meta['best_utility'])
        records.append({'direction':'zeroForOne' if direction else 'oneForZero','method':method,'elapsed_s':elapsed,'internal_selection_score_usd':selected,'reported_simulation_utility_usd':report,'difference_usd':selected-report,'candidate_count':meta.get('candidate_count'),'candidate_pairs':meta.get('candidate_pairs')})
for direction in ('zeroForOne','oneForZero'):
    x=[r for r in records if r['direction']==direction]
    assert abs(x[0]['reported_simulation_utility_usd']-x[1]['reported_simulation_utility_usd'])<1e-8
out = ROOT / 'output' / 'verification' / 'kh_timing_and_scoring_smoke.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(records,indent=2)+'\n')
print('PASS 4 instrumented executions, both directions; selection objective and reported simulation utility stored separately')
for x in records:print(x)
