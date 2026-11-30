#!/usr/bin/env python3
"""
Reproducible, per-pool economic comparison of observed JIT, KH and combinatorial.

Input:
    Normalized optimizer results (.csv/.csv.gz), or 
    enriched optimizer results (.csv/.csv.gz/.parquet).

Scope:
    How Does the Analytical Optimizer Compare with the
    Combinatorial Optimizer and Observed JIT Strategies?

    Compares the simulated economic utility of the three strategies:
        U = Swap fees + Change in inventory value

    Only economic utility is analyzed. This script does not execute optimization.

DEPENDENCIES
    python3 -m pip install numpy pandas matplotlib polars

USAGE
    python3 plot_optimizer_utilities.py INPUT_FILE \
        --pool POOL_ID \
        --output-dir OUTPUT_DIRECTORY

OUTPUTS
    Nine figures:
        utility_scatter_pairs.png
        utility_scatter_zoom.png
        utility_boxplot.png
        utility_ecdf.png
        utility_paired_differences.png
        optimizer_win_tie_counts_analytical_vs_combinatorial.png
        optimizer_win_tie_counts_analytical_vs_observed.png
        'optimizer_win_tie_counts_combinatorial_vs_observed.png
        utility_gain_by_observed_sign.png

    Two CSV tables:
        utility_descriptive_statistics.csv
        optimizer_agreement.csv
        filter_audit.csv

    Two JSON files:
        utility_analysis_summary.json
        analysis_manifest.json
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

KEYS = ('observed_utility_usd', 'kh_utility_usd', 'combinatorial_utility_usd')
LABELS = ('Observed JIT', 'Analytical (KH)', 'Combinatorial')
COLORS = ('#B9774D', '#24788A', '#786AA4')
FIGURES = (
    'utility_scatter_pairs.png',
    'utility_scatter_zoom.png',
    'utility_boxplot.png',
    'utility_ecdf.png',
    'utility_paired_differences.png',
    'optimizer_win_tie_counts_analytical_vs_combinatorial.png',
    'optimizer_win_tie_counts_analytical_vs_observed.png',
    'optimizer_win_tie_counts_combinatorial_vs_observed.png',
    'utility_gain_by_observed_sign.png',
)
TABLES = ('utility_descriptive_statistics.csv', 'optimizer_agreement.csv', 'filter_audit.csv')
OTHERS = ('utility_analysis_summary.json', 'analysis_manifest.json')
EXPECTED = FIGURES + TABLES + OTHERS


# These are the only input fields required for RQ1. In particular, do not load
# Uniswap v3 liquidity / fee-growth integers (some exceed signed 64-bit range).
# Values used by the plotter are *already computed* USD utilities.
PARQUET_COLUMNS = (
    'pool_id', 'is_jit', 'block_number', 'transaction_hash', 'log_index',
    'observed_utility_usd', 'kh_utility_usd', 'combinatorial_utility_usd',
    'actual_utility_usd', 'kh_actual_utility_usd', 'kh_optimal_utility_usd', 'optimal_utility_usd',
)


def read_input(path: Path) -> pd.DataFrame:
    """Read just analytical utility fields; never cast raw Uniswap integers.

    Some Parquet files contain unsigned logical integer annotations wider than
    64 bits. PyArrow rejects the schema itself, before column projection.
    Prefer Polars' independent Parquet reader, then try PyArrow as a fallback.
    """
    s = path.name.lower()
    if s.endswith(('.csv', '.csv.gz')):
        return pd.read_csv(path, low_memory=False)
    if not s.endswith('.parquet'):
        raise ValueError('Input must be .csv, .csv.gz, or .parquet')

    failures = []
    try:
        import polars as pl
        # The projection is applied before materializing rows, so we never
        # convert irrelevant large on-chain integers into pandas/float.
        scan = pl.scan_parquet(str(path))
        available = set(scan.collect_schema().names())
        wanted = [c for c in PARQUET_COLUMNS if c in available]
        if wanted:
            frame = scan.select([pl.col(c) for c in wanted]).collect()
            # Convert only the selected supported columns to pandas without
            # requiring PyArrow for the conversion.
            return pd.DataFrame(frame.to_dict(as_series=False))
        raise ValueError('No recognized RQ1 fields found in the Parquet file')
    except Exception as exc:
        failures.append(f'Polars: {type(exc).__name__}: {exc}')

    try:
        import pyarrow.parquet as pq
        # PyArrow may fail opening the *schema* on some files; that is why
        # Polars is attempted first rather than simply projecting here.
        reader = pq.ParquetFile(str(path))
        available = set(reader.schema.names)
        wanted = [c for c in PARQUET_COLUMNS if c in available]
        if not wanted:
            raise ValueError('No recognized RQ1 fields found in the Parquet file')
        return reader.read(columns=wanted).to_pandas()
    except Exception as exc:
        failures.append(f'PyArrow: {type(exc).__name__}: {exc}')

    raise RuntimeError(
        'No supported Parquet reader could open this schema. '
        'Try `python -m pip install -U polars` inside the project venv. '
        'If Polars also rejects the file, export the utility fields to CSV '
        'from the original pipeline and use that CSV as input; do not '
        'coerce Uniswap liquidity or fee-growth integer fields to float. '
        'Reader errors: ' + ' | '.join(failures)
    )

def load(path: Path, pool: str | None, exclude_outliers=False, outlier_iqr_multiplier=3.0):
    df = read_input(path)
    audit = [{'stage':'input','remaining':len(df)}]
    if 'pool_id' in df.columns:
        df['pool_id'] = df['pool_id'].astype(str)
        if pool is not None:
            df = df[df['pool_id'] == str(pool)].copy()
    elif pool is not None:
        # Allows a single-pool enriched file that does not have an explicit pool column.
        df['pool_id'] = str(pool)
    audit.append({'stage':'pool_selection','remaining':len(df)})
    if 'is_jit' in df.columns:
        is_jit = df['is_jit'].astype(str).str.lower().isin(('true', '1', 't', 'yes'))
        df = df.loc[is_jit].copy()
    audit.append({'stage':'is_jit_true','remaining':len(df)})
    aliases = {
        'observed_utility_usd': 'kh_actual_utility_usd' if 'kh_actual_utility_usd' in df.columns else 'actual_utility_usd',
        'kh_utility_usd': 'kh_optimal_utility_usd',
        'combinatorial_utility_usd': 'optimal_utility_usd',
    }
    historical = any(k not in df.columns for k in KEYS)
    for key, alias in aliases.items():
        if key not in df.columns and alias in df.columns:
            df[key] = df[alias]
    missing = [k for k in KEYS if k not in df.columns]
    if missing:
        raise ValueError(f'Missing utility columns: {missing}')
    if len(df) == 0:
        raise ValueError('No rows remain after pool/JIT selection')
    if pool is None and 'pool_id' in df.columns and df['pool_id'].nunique() > 1:
        raise ValueError('Multiple pools found. Use --pool for a per-pool analysis.')
    for key in KEYS:
        df[key] = pd.to_numeric(df[key], errors='coerce')
    n_jit = len(df)
    outlier_rules = {}
    n_outliers = 0
    if exclude_outliers:
        df, outlier_rules, n_outliers = remove_utility_outliers(df, outlier_iqr_multiplier)
    audit.append({'stage':'outlier_filter' if exclude_outliers else 'outlier_filter_disabled',
                  'remaining':len(df), 'removed':n_outliers})
    observed_pair = df.loc[np.isfinite(df[['observed_utility_usd', 'kh_utility_usd']].to_numpy(dtype=float)).all(axis=1)].copy()
    comparable = df.loc[np.isfinite(df[list(KEYS)].to_numpy(dtype=float)).all(axis=1)].copy()
    comb_observed_pair = df.loc[np.isfinite(df[['combinatorial_utility_usd', 'observed_utility_usd']].to_numpy(dtype=float)).all(axis=1)].copy()
    if len(observed_pair) == 0:
        raise ValueError('No rows have finite utilities for both KH and observed JIT')
    if len(comparable) == 0:
        raise ValueError('No rows have finite utilities for all three strategies (required by existing three-strategy plots)')
    # No duplicates by swap identifier when present; duplicates would bias all statistics.
    id_cols = [col for col in ('pool_id', 'block_number', 'transaction_hash', 'log_index') if col in comparable.columns]
    if 'transaction_hash' in id_cols:
        if comparable.duplicated(subset=id_cols).any():
            raise ValueError(f'Duplicate swap identifiers in input; checked columns {id_cols}')
    audit.extend([{'stage':'finite_kh_and_observed','remaining':len(observed_pair)},
                  {'stage':'finite_all_three','remaining':len(comparable)}])
    return comparable, observed_pair, comb_observed_pair, n_jit, historical, audit, outlier_rules, n_outliers


def remove_utility_outliers(df: pd.DataFrame, multiplier: float = 3.0):
    """Remove whole swaps outside Tukey fences for any available utility.

    Fences are fitted separately per strategy using its finite observations,
    before any pairwise selection. Missing combinatorial utility is ignored,
    not interpreted as an outlier. Zero-IQR columns are left unfiltered.
    """
    keep = np.ones(len(df), dtype=bool)
    rules = {}
    for key in KEYS:
        values = df[key].to_numpy(dtype=float)
        finite = np.isfinite(values)
        valid = values[finite]
        if len(valid) < 4:
            rules[key] = {'n_finite':len(valid), 'applied':False, 'reason':'fewer than 4 finite values'}
            continue
        q1, q3 = np.percentile(valid, [25, 75])
        iqr = q3 - q1
        if iqr <= 0:
            rules[key] = {'n_finite':len(valid), 'applied':False, 'reason':'zero IQR'}
            continue
        lower, upper = q1 - multiplier*iqr, q3 + multiplier*iqr
        bad = finite & ((values < lower) | (values > upper))
        keep &= ~bad
        rules[key] = {'n_finite':len(valid), 'applied':True,
                      'q1_usd':float(q1), 'q3_usd':float(q3),
                      'lower_usd':float(lower), 'upper_usd':float(upper),
                      'outside_fences':int(bad.sum())}
    return df.loc[keep].copy(), rules, int((~keep).sum())


def style():
    plt.rcParams.update({
        'font.family':'DejaVu Sans', 'font.size':10,
        'axes.titlesize':12, 'axes.titleweight':'bold', 'axes.labelsize':10,
        'axes.spines.top':False, 'axes.spines.right':False,
        'axes.edgecolor':'#C4CFD6', 'axes.labelcolor':'#283844',
        'xtick.color':'#566875', 'ytick.color':'#566875',
        'text.color':'#253745', 'figure.facecolor':'white',
        'axes.facecolor':'white', 'savefig.facecolor':'white',
        'grid.color':'#DAE1E5', 'grid.linewidth':.7,
    })


def save(fig, path):
    fig.savefig(path, dpi=220, bbox_inches='tight', pad_inches=.18)
    plt.close(fig)


def reference_rmse(x, y):
    """RMSE in USD, and NRMSE normalized by IQR of X (the reference values).

    If IQR is zero, NRMSE is undefined rather than silently picking a scale.
    """
    rmse = float(np.sqrt(np.mean(np.square(y-x))))
    iqr = float(np.percentile(x, 75)-np.percentile(x,25))
    return {'rmse_usd':rmse, 'reference_iqr_usd':iqr,
            'nrmse_iqr': rmse/iqr if iqr > 0 else None}


def annotation(n, errors):
    nr = errors['nrmse_iqr']
    nr_s = 'undefined (IQR = 0)' if nr is None else f'{nr:.3g}'
    return f'n = {n:,}\nRMSE = ${errors["rmse_usd"]:,.3g}\nNRMSE / IQR = {nr_s}'


def scatter_panels(df, path, zoom=False, observed_pair=None, comb_observed_pair=None):
    """Three pairwise scatter panels, each with its own finite-value sample."""
    fig, axs = plt.subplots(1, 3, figsize=(18.0, 5.8), layout='constrained')
    specs = [
        (observed_pair if observed_pair is not None else df,
         'observed_utility_usd', 'kh_utility_usd',
         'Observed JIT', 'Analytical (KH)', COLORS[0]),
        (df, 'combinatorial_utility_usd', 'kh_utility_usd',
         'Combinatorial', 'Analytical (KH)', COLORS[2]),
        (comb_observed_pair if comb_observed_pair is not None else df,
         'observed_utility_usd', 'combinatorial_utility_usd',
         'Observed JIT', 'Combinatorial', COLORS[2]),
    ]
    for ax, (sample, xkey, ykey, xlabel, ylabel, color) in zip(axs, specs):
        x = sample[xkey].to_numpy(dtype=float)
        y = sample[ykey].to_numpy(dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]
        if not len(x):
            ax.text(.5, .5, 'No paired observations', ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f'{ylabel} vs. {xlabel}')
            continue
        vals = np.concatenate([x, y])
        if zoom:
            lo, hi = np.percentile(vals, [5, 95])
        else:
            lo, hi = float(vals.min()), float(vals.max())
        span = max(hi - lo, 1.)
        lo -= .07 * span
        hi += .07 * span
        ax.plot([lo, hi], [lo, hi], ls='--', lw=1.35, color='#647580', zorder=1)
        ax.scatter(x, y, s=24, alpha=.57, c=color, linewidth=0, rasterized=True, zorder=2)
        ax.set(xlim=(lo, hi), ylim=(lo, hi),
               xlabel=f'{xlabel} utility (USD)', ylabel=f'{ylabel} utility (USD)')
        ax.set_aspect('equal', adjustable='box')
        ax.grid(alpha=.7)
        ax.set_title(f'{ylabel} vs. {xlabel}')
        ax.text(.025, .97, annotation(len(x), reference_rmse(x, y)),
                va='top', ha='left', transform=ax.transAxes, fontsize=9,
                bbox={'boxstyle':'round,pad=.55', 'facecolor':'white',
                      'edgecolor':'#DAE1E5', 'alpha':.94})
        if zoom:
            ax.text(.98, .025, 'Axes zoomed; metrics use all paired swaps',
                    ha='right', va='bottom', transform=ax.transAxes,
                    fontsize=7.5, color='#586A76')
    fig.suptitle('Individual-swap utility comparison' +
                 (' — central 90% view' if zoom else ''),
                 fontsize=15, fontweight='bold')
    save(fig, path)


def describe(df):
    rows=[]
    for key,label in zip(KEYS,LABELS):
        x=df[key].to_numpy(dtype=float)
        row={'strategy':label,'n':len(x),'min_usd':float(x.min()),
             'p05_usd':float(np.percentile(x,5)),'p25_usd':float(np.percentile(x,25)),
             'median_usd':float(np.median(x)),'p75_usd':float(np.percentile(x,75)),
             'p95_usd':float(np.percentile(x,95)),'max_usd':float(x.max()),
             'mean_usd':float(x.mean()),'std_usd':float(x.std(ddof=1)) if len(x)>1 else 0.,
             'sum_usd':float(x.sum()),'negative_n':int((x<0).sum()),'zero_n':int((x==0).sum()),
             'positive_n':int((x>0).sum())}
        rows.append(row)
    return pd.DataFrame(rows)


def boxplot(df,path):
    vals=[df[k].to_numpy(dtype=float) for k in KEYS]
    fig,ax=plt.subplots(figsize=(9.2,5.7),layout='constrained')
    bp=ax.boxplot(vals, tick_labels=LABELS,patch_artist=True,widths=.51,showfliers=False,whis=(5,95),
                  medianprops={'color':'#182B39','linewidth':2},
                  whiskerprops={'color':'#788993','linewidth':1.3},
                  capprops={'color':'#788993','linewidth':1.3},
                  boxprops={'linewidth':1.1,'edgecolor':'#647580'})
    for patch,c in zip(bp['boxes'],COLORS):patch.set_facecolor(c);patch.set_alpha(.42)
    ax.axhline(0,color='#667786',linestyle='--',linewidth=1.1)
    ax.grid(axis='y',alpha=.75);ax.set_axisbelow(True)
    ax.set_ylabel('Modeled utility per swap (USD)')
    ax.set_title('Utility distributions across strategies')
    ax.text(.01,-.17,'Whiskers: P5–P95. Outliers omitted from the plot only; all values are included in the statistics table.',
            transform=ax.transAxes,fontsize=8.5,color='#627482')
    save(fig,path)


def ecdf(df,path):
    fig,axs=plt.subplots(1,2,figsize=(12.6,5.35),layout='constrained')
    allvals=np.concatenate([df[k].to_numpy(dtype=float) for k in KEYS])
    lo,hi=np.percentile(allvals,[5,95]);span=max(hi-lo,1)
    for ax,zoom in zip(axs,(False,True)):
        for key,label,color in zip(KEYS,LABELS,COLORS):
            vals=np.sort(df[key].to_numpy(dtype=float)); yy=np.arange(1,len(vals)+1)/len(vals)
            ax.step(vals,yy,where='post',color=color,lw=2.05,label=label)
        ax.axvline(0,color='#647580',lw=1,ls='--')
        ax.set(xlabel='Modeled utility per swap (USD)', ylabel='Cumulative share of swaps',ylim=(0,1.02))
        if zoom: ax.set_xlim(lo-.07*span,hi+.07*span)
        ax.grid(alpha=.75);ax.set_axisbelow(True)
        ax.set_title('Central range (P5–P95)' if zoom else 'Full sample')
    axs[1].legend(frameon=False,loc='lower right')
    fig.suptitle('Empirical CDFs — all three strategies',fontsize=15,fontweight='bold')
    save(fig,path)


def differences(df,path):
    g=(df['kh_utility_usd']-df['observed_utility_usd']).to_numpy(dtype=float)
    d=(df['kh_utility_usd']-df['combinatorial_utility_usd']).to_numpy(dtype=float)
    fig,axs=plt.subplots(1,2,figsize=(12.6,4.9),layout='constrained')
    for ax,vals,title,xlabel,color in [
        (axs[0],g,'KH − observed JIT','Utility difference (USD)',COLORS[1]),
        (axs[1],d,'KH − combinatorial','Utility difference (USD)',COLORS[2])]:
        nontrivial=abs(vals).max()>1e-10
        if nontrivial:
            ax.hist(vals,bins=35,color=color,alpha=.82,edgecolor='white',linewidth=.4)
        else:
            ax.bar([0],[len(vals)],width=1,color=color,alpha=.82)
        ax.axvline(0,color='#54616D',ls='--',lw=1.2)
        ax.set(xlabel=xlabel,ylabel='Swap count',title=title)
        ax.grid(axis='y',alpha=.7);ax.set_axisbelow(True)
    fig.suptitle('Paired utility differences',fontsize=15,fontweight='bold')
    save(fig,path)


def agreement(df, path, eps, competitor_key='combinatorial_utility_usd'):
    """Count paired KH wins, ties, and competitor wins with USD tolerance."""
    if competitor_key not in ('combinatorial_utility_usd', 'observed_utility_usd'):
        raise ValueError(f'Unsupported competitor: {competitor_key}')
    competitor_label = ('Combinatorial' if competitor_key == 'combinatorial_utility_usd'
                        else 'Observed JIT')
    competitor_color = COLORS[2] if competitor_key == 'combinatorial_utility_usd' else COLORS[0]
    d = (df['kh_utility_usd'] - df[competitor_key]).to_numpy(dtype=float)
    counts = [int((d > eps).sum()), int((np.abs(d) <= eps).sum()), int((d < -eps).sum())]
    labels = ['KH higher', 'Tie', f'{competitor_label} higher']
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout='constrained')
    bars = ax.bar(labels, counts, color=[COLORS[1], '#A9B5BD', competitor_color], width=.55)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*.025 + .2,
                f'{n} ({100*n/len(df):.1f}%)', ha='center', va='bottom', fontweight='bold')
    ax.set_ylim(0, max(counts)*1.18 + 1)
    ax.set_ylabel('Number of swaps')
    ax.grid(axis='y', alpha=.7)
    ax.set_axisbelow(True)
    ax.set_title(f'Analytical vs. {competitor_label.lower()} — utility agreement (± ${eps:g})')
    save(fig, path)
    return counts


def combinatorial_vs_observed(df, path, eps):
    """Pairwise comparison requiring only combinatorial and observed utilities."""
    delta = (df['combinatorial_utility_usd'] - df['observed_utility_usd']).to_numpy(dtype=float)
    counts = [int((delta > eps).sum()), int((np.abs(delta) <= eps).sum()), int((delta < -eps).sum())]
    labels = ['Combinatorial higher', 'Tie', 'Observed JIT higher']
    fig, ax = plt.subplots(figsize=(8.6, 4.8), layout='constrained')
    bars = ax.bar(labels, counts, color=[COLORS[2], '#A9B5BD', COLORS[0]], width=.55)
    for bar, n in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*.025 + .2,
                f'{n} ({100*n/len(df):.1f}%)', ha='center', va='bottom', fontweight='bold')
    ax.set_ylim(0, max(counts)*1.18 + 1)
    ax.set_ylabel('Number of swaps')
    ax.grid(axis='y', alpha=.7)
    ax.set_axisbelow(True)
    ax.set_title(f'Combinatorial vs. observed JIT — utility agreement (± ${eps:g})')
    save(fig, path)
    return counts


def gain_by_sign(df,path):
    observed=df[KEYS[0]].to_numpy(dtype=float)
    gain=df[KEYS[1]].to_numpy(dtype=float)-observed
    groups=[gain[observed < 0],gain[observed == 0],gain[observed > 0]]
    names=['Observed < 0','Observed = 0','Observed > 0']
    totals=[float(a.sum()) for a in groups]
    fig,ax=plt.subplots(figsize=(9.3,5.0),layout='constrained')
    bars=ax.bar(names,totals,color=[COLORS[0],'#A9B5BD',COLORS[1]],width=.52)
    top=max(abs(np.array(totals)).max(),1)
    for b,n,t in zip(bars,map(len,groups),totals):
        ax.annotate(f'${t:,.0f}\nn = {n}',(b.get_x()+b.get_width()/2,t),xytext=(0,8 if t>=0 else -8),
                    textcoords='offset points',ha='center',va='bottom' if t>=0 else 'top',fontsize=10)
    ax.axhline(0,color='#71828C',lw=1)
    ax.set_ylim(min(0,min(totals))-.14*top,max(0,max(totals))+.2*top)
    ax.set_ylabel('Sum of KH − observed utility (USD)')
    ax.set_title('Total improvement by observed-JIT outcome')
    ax.grid(axis='y',alpha=.7);ax.set_axisbelow(True)
    save(fig,path)
    return [{'observed_group':name,'n':len(g),'total_gain_usd':total} for name,g,total in zip(names,groups,totals)]


def generate(path,output,pool=None,tie_eps=.01,exclude_outliers=False,outlier_iqr_multiplier=3.0):
    if tie_eps < 0:raise ValueError('tie tolerance cannot be negative')
    if not np.isfinite(outlier_iqr_multiplier) or outlier_iqr_multiplier <= 0:
        raise ValueError('outlier IQR multiplier must be finite and positive')
    df,observed_pair,comb_observed_pair,n_source,historical,audit,outlier_rules,n_outliers=load(path,pool,exclude_outliers,outlier_iqr_multiplier)
    output.mkdir(parents=True,exist_ok=True)
    style()
    scatter_panels(df,output/FIGURES[0],False,observed_pair,comb_observed_pair)
    scatter_panels(df,output/FIGURES[1],True,observed_pair,comb_observed_pair)
    boxplot(df,output/FIGURES[2])
    ecdf(df,output/FIGURES[3])
    differences(df,output/FIGURES[4])
    wins=agreement(df,output/FIGURES[5],tie_eps)
    observed_wins=agreement(observed_pair,output/FIGURES[6],tie_eps,'observed_utility_usd')
    comb_obs_wins=combinatorial_vs_observed(comb_observed_pair,output/FIGURES[7],tie_eps)
    gain_sign=gain_by_sign(observed_pair,output/FIGURES[8])
    stats=describe(df)
    stats.to_csv(output/TABLES[0],index=False,float_format='%.12g')
    compare=pd.DataFrame([
        {'comparison':'KH vs combinatorial','kh_higher':wins[0],'tie':wins[1],'combinatorial_higher':wins[2],
         'observed_higher':None,'n':len(df),'tie_eps_usd':tie_eps},
        {'comparison':'KH vs observed JIT','kh_higher':observed_wins[0],'tie':observed_wins[1],
         'combinatorial_higher':None,'observed_higher':observed_wins[2],
         'n':len(observed_pair),'tie_eps_usd':tie_eps},
        {'comparison':'Combinatorial vs observed JIT','kh_higher':None,'tie':comb_obs_wins[1],
         'combinatorial_higher':comb_obs_wins[0],'observed_higher':comb_obs_wins[2],
         'n':len(comb_observed_pair),'tie_eps_usd':tie_eps},
    ])
    compare.to_csv(output/TABLES[1],index=False)
    pd.DataFrame(audit).to_csv(output/TABLES[2],index=False)
    x_obs=df[KEYS[0]].to_numpy(dtype=float);x_comb=df[KEYS[2]].to_numpy(dtype=float);y=df[KEYS[1]].to_numpy(dtype=float)
    summary={
        'source_file':str(path),'pool_id':pool or (str(df['pool_id'].iloc[0]) if 'pool_id' in df else None),
        'input_is_historical_enriched':historical,'n_jit_rows':n_source,
        'n_matched_swaps':len(df),'n_missing_any_utility':n_source-len(df),
        'n_kh_observed_pairs':len(observed_pair),
        'n_combinatorial_observed_pairs':len(comb_observed_pair),
        'tie_eps_usd':tie_eps,
        'outliers':{'enabled':exclude_outliers,'iqr_multiplier':outlier_iqr_multiplier,
                    'removed_swaps':n_outliers,'per_utility_fences':outlier_rules},
        'filter_audit':audit,
        'scatter_metrics':{'kh_vs_observed':reference_rmse(observed_pair[KEYS[0]].to_numpy(dtype=float),observed_pair[KEYS[1]].to_numpy(dtype=float)),
                           'kh_vs_combinatorial':reference_rmse(x_comb,y),
                           'combinatorial_vs_observed':reference_rmse(comb_observed_pair[KEYS[0]].to_numpy(dtype=float),comb_observed_pair[KEYS[2]].to_numpy(dtype=float))},
        'agreement':{'kh_higher':wins[0],'tie':wins[1],'combinatorial_higher':wins[2]},
        'agreement_combinatorial_vs_observed':{'combinatorial_higher':comb_obs_wins[0], 'tie':comb_obs_wins[1], 'observed_higher':comb_obs_wins[2], 'n':len(comb_observed_pair)},
        'agreement_vs_observed':{'kh_higher':observed_wins[0],'tie':observed_wins[1],
                                 'observed_higher':observed_wins[2], 'n':len(observed_pair)},
        'observed_sign_gain_groups':gain_sign,
        'total_gain_kh_vs_observed_usd':float(np.sum(observed_pair['kh_utility_usd']-observed_pair['observed_utility_usd'])),
        'descriptive_stats':stats.to_dict(orient='records'),
        'methodology':{
            'outliers':'Optional row-wise exclusion: for each utility independently, fit Q1 and Q3 on finite JIT values; flag values outside [Q1 - k*IQR, Q3 + k*IQR], k=3 by default. Exclude a swap if ANY available utility is flagged. Missing values do not flag swaps; zero-IQR or fewer-than-four-value columns are not filtered. Fences are fitted before pairwise matching.',
            'rmse':'sqrt(mean((KH - X)^2)) in USD; measured vertically from y=x.',
            'nrmse_iqr':'RMSE divided by IQR of X reference utilities; null if IQR equals zero.',
            'ecdf':'Step ECDF of absolute utilities for observed, KH and combinatorial.',
            'sample_selection':'Scatter and win/tie comparisons use separate finite-value pairwise samples: KH/observed, KH/combinatorial, and combinatorial/observed. Three-strategy distribution plots use swaps with all three utilities finite. Missing values are never replaced with zero.',
            'interpretation':'Descriptive outputs only; no automated scientific interpretation.'
        }
    }
    (output/OTHERS[0]).write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    # Validate promised outputs, PNG decode, summary count, finite stats.
    missing=[name for name in EXPECTED if name!='analysis_manifest.json' and not (output/name).is_file()]
    empty=[name for name in EXPECTED if name!='analysis_manifest.json' and (output/name).is_file() and (output/name).stat().st_size==0]
    for name in FIGURES:
        with open(output/name,'rb') as stream:
            if stream.read(8)!=b'\x89PNG\r\n\x1a\n':
                raise AssertionError('Not a valid PNG header: '+name)
    if missing or empty:raise AssertionError(f'Missing {missing}, empty {empty}')
    if sum(wins)!=len(df):raise AssertionError('KH/combinatorial win/tie counts do not sum to comparable swaps')
    if sum(comb_obs_wins)!=len(comb_observed_pair):raise AssertionError('Combinatorial/observed counts do not sum to paired swaps')
    if sum(observed_wins)!=len(observed_pair):raise AssertionError('KH/observed win/tie counts do not sum to comparable swaps')
    if not math.isclose(float(stats['sum_usd'][1]),float(y.sum()),abs_tol=1e-8):raise AssertionError('Bad aggregation')
    manifest={'status':'passed','expected_outputs':list(EXPECTED),
              'verified_count':len(EXPECTED),
              'png_count':len(FIGURES),'table_count':len(TABLES),
              'summary_count':1,'manifest_count':1,
              'n_jit':n_source,'n_matched':len(df),'n_kh_observed_pairs':len(observed_pair),
              'files_bytes':{name:(output/name).stat().st_size for name in EXPECTED if name!='analysis_manifest.json'}}
    (output/OTHERS[1]).write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    if not all((output/name).is_file() and (output/name).stat().st_size>0 for name in EXPECTED):
        raise AssertionError('Manifest file verification failed')
    return summary,manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('--pool',default=None)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--tie-eps',type=float,default=.01)
    parser.add_argument('--exclude-outliers',action='store_true',help='Exclude swaps outside 3*IQR fences on any available utility (disabled by default)')
    parser.add_argument('--outlier-iqr-multiplier',type=float,default=3.0,help='Tukey IQR fence multiplier (default: 3.0)')
    args=parser.parse_args()
    summary,manifest=generate(args.input,args.output_dir,args.pool,args.tie_eps,args.exclude_outliers,args.outlier_iqr_multiplier)
    print(f'PASS: {manifest["verified_count"]}/{len(EXPECTED)} expected outputs; '
          f'{summary["n_matched_swaps"]} matched / {summary["n_jit_rows"]} JIT rows')
    print('Filter audit:', json.dumps(summary['filter_audit'],indent=2))
    print(json.dumps(summary['scatter_metrics'],indent=2))

if __name__=='__main__':
    main()
