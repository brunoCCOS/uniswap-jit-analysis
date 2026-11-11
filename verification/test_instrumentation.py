from pathlib import Path
import ast, sys, types, importlib.util
from decimal import Decimal
BASE=Path('/mnt/data/rq1_working_next')
root=Path('/mnt/data/kh_user_check/JITUniswapOptimization')
sys.path.insert(0,str(root))
src=types.ModuleType('src'); src.__path__=[]; sys.modules['src']=src
for name,cls in [('detector','JITSandwich'),('config','PoolConfig'),('state','PoolState')]:
 m=types.ModuleType('src.'+name); setattr(m,cls,type(cls,(),{})); sys.modules[m.__name__]=m
spec=importlib.util.spec_from_file_location('src.optimizers',BASE/'optimizers.py')
m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m)
class P:
 def __init__(self,L,lo,hi): self.liq=L; self.lower_tick=lo; self.upper_tick=hi
class U:
 def __init__(self,mode): self.mode=mode; self.last_optimizer_metadata={'status':'candidate_cap','candidate_count':2,'elapsed_s':0.1,'timed_out':False,'truncated':True}
 def optimize(self,budget,**kwargs): return [P(0,0,10)] if self.mode=='zero' else [P(2,0,10)]
 def positions_utility(self,p): return Decimal('0') if p.liq==0 else Decimal('1.5')
args=dict(state=None,initial_sqrt=1,initial_tick=0,active_liq_start=0,jit=None,cfg=None,p0=1,p1=1,direction_up=True,amount_in_raw=1,no_jit_final_tick=0,budget=100,time_constrain=20)
for mode in ('zero','positive'):
 m._build_jit_objects=lambda *args:(U(mode),-3.,10.)
 r=m.run_simulation_optimizer(**args)
 assert r['comb_status']=='candidate_cap' and r['comb_candidate_count']==2 and r['comb_truncated'] is True,r
 assert r['optimal_utility_usd']==(0 if mode=='zero' else 1.5)
 assert r['optimal_jit_liquidity']==(0 if mode=='zero' else 20)
 print('PASS wrapper',mode)
# Confirm underlying utility metadata matches recorded status in the actual optimizer implementation.
from uniswap_utils.state import State
from uniswap_utils.swap import Swap
from optimization.utility import Utility
from uniswap_utils.utils import get_sqrt_price_from_tick
st=State(get_sqrt_price_from_tick(0,18,18)*Decimal('1.0002'),{k*10:Decimal('100') for k in range(-60,61)},10,Decimal('.003'),18,18)
for cap in (1,2,5,100):
 u=Utility(Swap(Decimal('0.5'),True,st),1,1)
 sol=u.optimize(Decimal('10'),method='combinatorial',time_constrain=None,max_number_pos=cap,max_iter=5)
 meta=u.last_optimizer_metadata
 assert meta['candidate_count']<=cap and meta['status'] in ('completed','candidate_cap')
 assert meta['status']=='candidate_cap' if cap<66 else meta['status']=='completed',meta
 print('PASS optimizer cap',cap,meta['candidate_count'],meta['status'])
# Pipeline output keys match instrumentation and no unconditional overwrite.
source=(BASE/'enricher.py').read_text()
for key in ('comb_status','comb_candidate_count','comb_elapsed_s','comb_timed_out','comb_truncated','comb_time_limit_s'):
 assert source.count('"'+key+'"')>=2,key
ast.parse(source)
print('PASS static enricher schema and syntax')
