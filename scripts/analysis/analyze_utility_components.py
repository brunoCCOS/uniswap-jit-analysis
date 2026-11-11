#!/usr/bin/env python3
"""RQ2 — Decompose simulated KH JIT utility into fee revenue and inventory value change.

Requirements: python3 -m pip install pandas numpy matplotlib
Usage: python3 analyze_rq2.py results.csv --pool 2697765 --output-dir reports/rq2/2697765

Required per-swap columns (export from the *same* simulator replay of the chosen KH position):
  kh_fee_revenue_usd, kh_inventory_change_usd, kh_optimal_utility_usd
The script intentionally REFUSES to infer KH fees from observed `fees_to_jit_usd`.
Optional columns: is_jit, block_number, transaction_hash, kh_range-0_jit_liquidity,
                  kh_range-1_jit_liquidity, pool_id.
Produces precisely 10 files (6 plots, 2 CSVs, summary JSON, manifest JSON).
"""
import argparse
import csv
import polars as pl
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FIGS = ['components_scatter.png', 'utility_decomposition_scatter.png',
        'component_ecdf.png', 'component_histograms.png',
        'aggregate_components.png', 'utility_sign_components.png']
FILES = FIGS + ['rq2_per_swap.csv', 'rq2_descriptive_statistics.csv',
                'rq2_summary.json', 'rq2_manifest.json']
REQ = ['kh_fee_revenue_usd', 'kh_inventory_change_usd', 'kh_optimal_utility_usd']

def read(path):
    if path.name.lower().endswith('.parquet'):
        try:
            return pl.read_parquet(path)
        except Exception as exc:
            raise RuntimeError('Parquet read failed. Export to CSV using Polars if high-precision integers block PyArrow.') from exc
    return pd.read_csv(path, low_memory=False)

def stat(s):
    s = np.asarray(s, dtype=float)
    return dict(n=len(s), minimum=float(np.min(s)), p05=float(np.percentile(s, 5)),
                p25=float(np.percentile(s,25)), median=float(np.median(s)),
                p75=float(np.percentile(s,75)), p95=float(np.percentile(s,95)),
                maximum=float(np.max(s)), mean=float(np.mean(s)),
                std=float(np.std(s,ddof=1)) if len(s)>1 else 0.0,
                sum=float(np.sum(s)), negative_n=int(np.sum(s < -0.005)),
                near_zero_n=int(np.sum(np.abs(s) <= 0.005)),
                positive_n=int(np.sum(s > 0.005)))

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('input',type=Path)
    p.add_argument('--pool',required=True)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--tolerance-usd',type=float,default=0.01)
    args=p.parse_args()
    if args.tolerance_usd < 0: p.error('--tolerance-usd must be nonnegative')
    df=read(args.input)
    missing=[c for c in REQ if c not in df.columns]
    if missing:
        p.error('Required KH utility decomposition columns absent: '+', '.join(missing) +
                '. Re-evaluate the selected KH positions in the common simulator and export the components. '
                'Do NOT substitute observed fees_to_jit_usd.')
    if 'pool_id' in df:
        df=df.loc[df['pool_id'].astype(str)==str(args.pool)].copy()
    if 'is_jit' in df:
        df=df.loc[df['is_jit'].astype(str).str.lower().isin(['true','1','yes'])].copy()
    n_input=len(df)
    for c in REQ: df[c]=pd.to_numeric(df[c],errors='coerce')
    good=np.isfinite(df[REQ].to_numpy(dtype=float)).all(axis=1)
    df=df.loc[good].copy()
    if len(df)==0:p.error('No finite KH utility decomposition records for selected pool.')
    residual=df['kh_optimal_utility_usd']-(df['kh_fee_revenue_usd']+df['kh_inventory_change_usd'])
    invalid=np.abs(residual)>args.tolerance_usd
    if invalid.any():
        examples=df.loc[invalid, [c for c in ['block_number','transaction_hash'] if c in df.columns]+REQ].head(3).to_dict('records')
        p.error(f'Accounting identity violated in {int(invalid.sum())} swaps; max error ${np.max(np.abs(residual)):.6g}. Examples: {examples}')
    df['rq2_residual_usd']=residual
    fees=df[REQ[0]].to_numpy(float); inventory=df[REQ[1]].to_numpy(float); util=df[REQ[2]].to_numpy(float)
    # Legitimate no-allocation KH outcomes are retained and identified separately.
    liq=[c for c in ['kh_range-0_jit_liquidity','kh_range-1_jit_liquidity'] if c in df]
    has_liq=bool(liq)
    if has_liq:
        total_liq=sum((pd.to_numeric(df[c],errors='coerce').fillna(0) for c in liq))
        df['kh_participates']=total_liq>0
    else:
        df['kh_participates']=np.nan
    sign=np.select([util<-.005,util>.005],['negative utility','positive utility'],default='near-zero utility')
    df['kh_utility_group']=sign
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    fields=[c for c in ['pool_id','block_number','transaction_hash','is_jit'] if c in df]+REQ+['rq2_residual_usd','kh_participates','kh_utility_group']
    df[fields].to_csv(out/'rq2_per_swap.csv',index=False)
    desc=[]
    for name,v in [('Fee revenue',fees),('Inventory-value change',inventory),('KH utility',util)]:
        desc.append({'component':name,**stat(v)})
    pd.DataFrame(desc).to_csv(out/'rq2_descriptive_statistics.csv',index=False)
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/name,dpi=180,bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5)); ax.scatter(inventory,fees,s=18,alpha=.7)
    ax.axvline(0,color='gray',ls='--',lw=.8);ax.axhline(0,color='gray',ls='--',lw=.8)
    ax.set(xlabel='Inventory-value change (USD)',ylabel='Fee revenue (USD)',title='KH: fee revenue versus inventory change');save(fig,FIGS[0])
    fig,ax=plt.subplots(figsize=(7,5));ax.scatter(inventory,util,s=18,alpha=.7)
    ax.axvline(0,color='gray',ls='--',lw=.8);ax.axhline(0,color='gray',ls='--',lw=.8)
    ax.set(xlabel='Inventory-value change (USD)',ylabel='Total KH utility (USD)',title='KH: inventory change versus total utility');save(fig,FIGS[1])
    fig,ax=plt.subplots(figsize=(7,5));
    for label,v in [('Fees',fees),('Inventory change',inventory),('Utility',util)]:
        ss=np.sort(v);ax.step(ss,np.arange(1,len(ss)+1)/len(ss),where='post',label=label)
    ax.axvline(0,color='gray',ls='--',lw=.8);ax.set(xlabel='USD per swap',ylabel='Empirical cumulative probability',title='KH utility components — ECDF');ax.legend();save(fig,FIGS[2])
    fig,axes=plt.subplots(1,3,figsize=(12,3.7));
    for ax,(label,v) in zip(axes,[('Fees',fees),('Inventory change',inventory),('Utility',util)]):
        a,b=np.percentile(v,[1,99]); cropped=v[(v>=a)&(v<=b)]
        ax.hist(cropped,bins=min(35,max(5,int(np.sqrt(len(cropped))))));ax.set(title=label,xlabel='USD per swap',ylabel='Frequency')
    fig.suptitle('KH components (1st–99th percentile display only)');save(fig,FIGS[3])
    fig,ax=plt.subplots(figsize=(7,5));
    labels=['Fees','Inventory change','Utility'];values=[float(fees.sum()),float(inventory.sum()),float(util.sum())]
    ax.bar(labels,values);ax.axhline(0,color='gray',lw=.8);ax.set(ylabel='Aggregate USD',title='KH: total economic components');save(fig,FIGS[4])
    fig,ax=plt.subplots(figsize=(8,5));groups=['negative utility','near-zero utility','positive utility']
    x=np.arange(3); width=.35
    ax.bar(x-width/2,[float(fees[sign==g].sum()) for g in groups],width,label='Fees')
    ax.bar(x+width/2,[float(inventory[sign==g].sum()) for g in groups],width,label='Inventory change')
    ax.set_xticks(x,groups);ax.set(ylabel='Aggregate USD',title='KH components by utility sign');ax.legend();save(fig,FIGS[5])
    summary={'pool':str(args.pool),'input':str(args.input),'input_rows_after_filters':n_input,
             'analyzed_swaps':len(df),'excluded_nonfinite_rows':int(n_input-len(df)),
             'tolerance_usd':args.tolerance_usd,'max_abs_accounting_residual_usd':float(np.max(np.abs(residual))),
             'kh_participation_available':has_liq,'kh_participating_swaps':int(df['kh_participates'].sum()) if has_liq else None,
             'kh_zero_liquidity_swaps':int((~df['kh_participates']).sum()) if has_liq else None,
             'components':{r['component']:r for r in desc},
             'fee_positive_inventory_negative_swaps':int(np.sum((fees>0)&(inventory<0))),
             'fees_cover_negative_inventory_swaps':int(np.sum((fees>0)&(inventory<0)&(util>=0))),
             'fees_fail_to_cover_negative_inventory_swaps':int(np.sum((fees>0)&(inventory<0)&(util<0))) }
    (out/'rq2_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    manifest={'expected_files':FILES,'actual_files':sorted(p.name for p in out.iterdir() if p.name in FILES),
              'sha256':{n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in FILES if n!='rq2_manifest.json'},
              'all_present':all((out/n).exists() for n in FILES if n!='rq2_manifest.json')}
    (out/'rq2_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    assert set(FILES)=={p.name for p in out.iterdir() if p.name in FILES}
    assert manifest['all_present']
    print(json.dumps({'pool':args.pool,'n':len(df),'output':str(out),'validated_files':len(FILES)},indent=2))

if __name__=='__main__':main()
