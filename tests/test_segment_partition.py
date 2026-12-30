"""Regression tests for liquidity changes at initialized boundaries."""
from pathlib import Path
import pytest
from src.config import PoolConfig
from src.detector import JITSandwich
from src.enricher import _walk_segments, _handle_swap
from src.price import tick_to_sqrt_x96, segment_amounts
from src.state import PoolState
CFG=PoolConfig('test',Path('/tmp'),'0x2260fac5e5542a773aa44fbcfedf7c193bc2c599','0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48',60,3000)
def walk(a,b,it,ft,up,state,jit=None):
    return _walk_segments(state,a,b,it,ft,up,jit,CFG,.003,43751.15,.9997,'swap',[])
def jit(lower=60300,upper=60360,L=111416277692464):
    return JITSandwich(1,'owner','mint',0,'burn',2,lower,upper,L,L,'full',0)
@pytest.mark.parametrize('up',[True,False])
def test_intra_tick_price_movement_is_not_discarded(up):
    a=tick_to_sqrt_x96(101)+1000;b=a+10**20
    if not up:a,b=b,a
    state=PoolState(active_liq=10**12);state._add_delta(101,123)
    segs=walk(a,b,101,101,up,state)
    assert len(segs)==1 and int(segs[0]['sqrt_price_start'])==a and int(segs[0]['sqrt_price_end'])==b
    assert state.active_liq==10**12
@pytest.mark.parametrize('up',[True,False])
def test_residual_piece_uses_post_crossing_liquidity(up):
    state=PoolState(active_liq=10**12);state._add_delta(120,2*10**12)
    a,b=tick_to_sqrt_x96(100),tick_to_sqrt_x96(140)
    if not up:a,b=b,a;state.active_liq=3*10**12
    segs=walk(a,b,100 if up else 140,140 if up else 100,up,state)
    assert len(segs)==2
    assert [s['total_liquidity'] for s in segs]==([10**12,3*10**12] if up else [3*10**12,10**12])
    assert segs[0]['sqrt_price_end']==segs[1]['sqrt_price_start']==str(tick_to_sqrt_x96(120))
    assert int(segs[-1]['sqrt_price_end'])==b
    assert all(s['segment_volume_usd']>0 for s in segs)
def test_downward_start_boundary_crosses_before_fees():
    state=PoolState(active_liq=3*10**12);state._add_delta(120,2*10**12)
    segs=walk(tick_to_sqrt_x96(120),tick_to_sqrt_x96(119),120,119,False,state,jit(120,180,2*10**12))
    assert len(segs)==1 and segs[0]['total_liquidity']==10**12
    assert segs[0]['jit_liquidity']==0 and state.active_liq==10**12
@pytest.mark.parametrize('up',[True,False])
def test_final_boundary_crosses_once_without_empty_segment(up):
    state=PoolState(active_liq=10**12 if up else 3*10**12);state._add_delta(120,2*10**12)
    segs=walk(tick_to_sqrt_x96(100 if up else 140),tick_to_sqrt_x96(120),100 if up else 140,120 if up else 119,up,state)
    assert len(segs)==1 and state.active_liq==(3*10**12 if up else 10**12)
def test_endpoint_without_initialized_ticks():
    state=PoolState(active_liq=10**12)
    segs=walk(tick_to_sqrt_x96(100),tick_to_sqrt_x96(130)+12345,100,130,True,state)
    assert len(segs)==1 and state.active_liq==10**12
def test_real_2697647_crossing_restores_jit_piece_and_counterfactual(monkeypatch):
    start=1610394587505622701556328632397;end=1615204119467057800921978982576
    state=PoolState(tick=60241,sqrt_x96=start,active_liq=1565888816425)
    state._add_delta(60300,111521009976759);state._add_delta(60360,-111408636151316)
    j=jit();segs=walk(start,end,60241,60300,True,state,j)
    assert len(segs)==2 and [s['jit_liquidity'] for s in segs]==[0,j.jit_liquidity]
    assert state.active_liq==113086898793184
    net=sum(segment_amounts(int(s['sqrt_price_start']),int(s['sqrt_price_end']),s['total_liquidity'],True)[1] for s in segs)
    assert net==175844969474 and segs[1]['fees_to_jit']>0
    monkeypatch.setattr('src.enricher._run_experiments',lambda *a: ({},None,None,None))
    state.active_liq=1565888816425
    row=dict(tick=60300,sqrtPriceX96=str(end),liquidity='113086898793184',amount0='-423781454',amount1='176374090995',token0_price_usd=43751.15,token1_price_usd=.9997,transaction_hash='swap',block_number=18926738,log_index=42,transaction_index=7)
    records=[];segments=[];_handle_swap(row,state,CFG,{'swap':j},records,segments);r=records[0]
    assert abs(r['no_jit_price_impact_pct'])==pytest.approx(1.0641190653,abs=1e-8)
    assert abs(r['no_jit_price_impact_pct'])>abs(r['price_impact_pct']) and r['legacy_fees_to_jit_usd']>0
    assert sum(s['fees_total'] for s in segments if not s['is_counterfactual'])==pytest.approx(r['volume_usd']*.003)

def test_downward_entry_uses_lower_side_for_jit_membership():
    state=PoolState(active_liq=10**12);state._add_delta(120,-2*10**12)
    j=jit(60,120,2*10**12)
    segs=walk(tick_to_sqrt_x96(140),tick_to_sqrt_x96(100),140,100,False,state,j)
    assert [s['jit_liquidity'] for s in segs]==[0,2*10**12]
    assert segs[1]['total_liquidity']==3*10**12
    assert segs[1]['fees_to_jit']/segs[1]['fees_total']==pytest.approx(2/3)
