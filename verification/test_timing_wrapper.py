import sys
from pathlib import Path
from decimal import Decimal
from unittest.mock import patch
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base),str(base/'JITUniswapOptimization')]
from src import optimizers as opt

class Pos:
 def __init__(self,liq=0):self.liq=liq;self.lower_tick=0;self.upper_tick=10
class Util:
 def __init__(self,method):
  self.method=method
  self.last_optimizer_metadata={'status':'completed','candidate_count':2,'elapsed_s':.02,'timed_out':False,'truncated':False,'best_utility':Decimal('1.5')}
  self.last_analytical_metadata={'analytical_selection_utility_usd':1.4,'analytical_score_status':'ranked_pairwise_candidates','candidate_pairs':1}
 def optimize(self,budget,method,**kw):return [Pos(2)] if method=='combinatorial' else ([] if self.method=='empty' else [Pos(2)])
 def positions_utility(self,positions):return Decimal('1.5')
args=dict(state=None,initial_sqrt=1,initial_tick=0,active_liq_start=0,jit=None,cfg=None,p0=1,p1=1,direction_up=True,amount_in_raw=1,no_jit_final_tick=0,budget=100)
for kind in ('positive','empty'):
 with patch.object(opt,'_build_jit_objects',return_value=(Util(kind),-2,Decimal('10'))):
  kh=opt.run_analytical_optimizer(**args)
  c=opt.run_simulation_optimizer(**args,time_constrain=None)
  assert kh['kh_optimal_utility_usd']==(0 if kind=='empty' else 1.5),kh
  assert kh['kh_selection_elapsed_s']>=0 and kh['kh_total_elapsed_s']>=kh['kh_selection_elapsed_s']
  assert kh['kh_selection_utility_analytical_usd']==1.4
  assert c['comb_selection_elapsed_s']>=0 and c['comb_total_elapsed_s']>=c['comb_selection_elapsed_s']
  assert c['comb_candidate_count']==2
  print('PASS wrapper',kind)
import ast
source=(base/'src/enricher.py').read_text()
module=ast.parse(source)
function=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='_empty_swap_record')
namespace={}
exec(compile(ast.Module(body=[function],type_ignores=[]),'enricher_schema','exec'),namespace)
rec=namespace['_empty_swap_record']()
for x in ('kh_selection_elapsed_s','kh_total_elapsed_s','kh_selection_utility_analytical_usd','kh_selection_score_status','comb_selection_elapsed_s','comb_total_elapsed_s','comb_selection_utility_usd'):
 assert x in rec,x
print('PASS output schema')
