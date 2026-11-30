#!/usr/bin/env python3
"""Analyze observed JIT, analytical, and combinatorial outcomes across pools.

Input: one or more CSV files from benchmark_optimizers.py; can also read a
legacy normalized per-swap CSV with columns observed_utility_usd,
kh_utility_usd, combinatorial_utility_usd. No third-party dependencies.
Outputs: machine-readable per-pool/overall summary and Markdown report.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs', type=Path, nargs='+', help='One or more benchmark/normalized CSVs')
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--tie-eps', type=float, default=0.01, help='USD threshold for ties')
    a = p.parse_args(argv)
    if a.tie_eps < 0: p.error('--tie-eps must be nonnegative')
    return a


def num(row, name):
    x = row.get(name)
    if x is None or str(x).strip() == '': return None
    try: v = float(x)
    except ValueError: return None
    return v if math.isfinite(v) else None


def summarize(rows, eps):
    # A repeated benchmark must not multiply the economic sample size.
    by_swap = defaultdict(list)
    for r in rows:
        by_swap[(r['pool_id'],r['block_number'],r['transaction_hash'].lower())].append(r)
    paired = []
    failures = 0
    repeat_counts = []
    economic_repeat_inconsistencies = 0
    candidate_count_repeat_inconsistencies = 0
    for key, items in by_swap.items():
        good = [r for r in items if all(num(r,k) is not None for k in
                 ('observed_utility_usd','kh_utility_usd','combinatorial_utility_usd'))]
        if not good:
            failures += 1; continue
        # Economic outcome: first complete repetition. Timings: all complete repetitions.
        r = sorted(good, key=lambda r:int(r.get('repeat') or 0))[0]
        o,h,c = (num(r,k) for k in ('observed_utility_usd','kh_utility_usd','combinatorial_utility_usd'))
        repeat_counts.append(len(good))
        if any(any(abs(num(g,k) - num(r,k)) > 1e-6 for k in
                   ('observed_utility_usd','kh_utility_usd','combinatorial_utility_usd')) for g in good):
            economic_repeat_inconsistencies += 1
        counts = [num(g,'comb_candidate_count') for g in good]
        if len({x for x in counts if x is not None}) > 1:
            candidate_count_repeat_inconsistencies += 1
        paired.append({'pool_id':key[0],'observed':o,'kh':h,'comb':c,'gain':c-o,
                       'kh_minus_comb':h-c,'rows':good})
    gain = [r['gain'] for r in paired]
    metrics = {
        'unique_swaps':len(by_swap),'comparable_swaps':len(paired),'unpaired_swaps':failures,
        'repetitions_min':min(repeat_counts) if repeat_counts else None,
        'repetitions_max':max(repeat_counts) if repeat_counts else None,
        'economic_repeat_inconsistency_swaps':economic_repeat_inconsistencies,
        'candidate_count_repeat_inconsistency_swaps':candidate_count_repeat_inconsistencies,
        'observed_utility_sum_usd':sum(r['observed'] for r in paired),
        'kh_utility_sum_usd':sum(r['kh'] for r in paired),
        'combinatorial_utility_sum_usd':sum(r['comb'] for r in paired),
        'gain_sum_usd':sum(gain),
        'gain_mean_usd':statistics.mean(gain) if gain else None,
        'gain_median_usd':statistics.median(gain) if gain else None,
        'improved_swaps':sum(g>eps for g in gain),
        'tied_observed_swaps':sum(abs(g)<=eps for g in gain),
        'worse_swaps':sum(g<-eps for g in gain),
        'kh_comb_agree_swaps':sum(abs(r['kh_minus_comb'])<=eps for r in paired),
        'kh_comb_max_abs_gap_usd':max((abs(r['kh_minus_comb']) for r in paired),default=None),
        'comb_zero_allocation_proxy_n':sum(abs(r['comb'])<1e-9 for r in paired),
        'observed_negative_n':sum(r['observed'] < 0 for r in paired),
    }
    timed = [item for p in paired for item in p['rows']]
    for name in ('kh_selection_elapsed_s','kh_total_elapsed_s','comb_selection_elapsed_s','comb_total_elapsed_s','comb_candidate_count'):
        values = [v for r in timed if (v:=num(r,name)) is not None]
        metrics[name+'_median'] = statistics.median(values) if values else None
        metrics[name+'_p90'] = sorted(values)[math.ceil(.9*len(values))-1] if values else None
        metrics[name+'_n'] = len(values)
    # Per-swap medians give each swap equal weight even when repeat counts differ.
    # Compute the coefficient of variation within each swap to show timing noise.
    for name in ('kh_selection_elapsed_s','comb_selection_elapsed_s',
                 'kh_total_elapsed_s','comb_total_elapsed_s'):
        per_swap_medians = []
        per_swap_cvs = []
        for p in paired:
            values = [v for row in p['rows'] if (v:=num(row,name)) is not None]
            if values:
                per_swap_medians.append(statistics.median(values))
            if len(values) >= 2 and statistics.mean(values) > 0:
                per_swap_cvs.append(statistics.pstdev(values)/statistics.mean(values))
        metrics[name+'_per_swap_median_of_medians'] = (
            statistics.median(per_swap_medians) if per_swap_medians else None)
        metrics[name+'_within_swap_cv_median'] = (
            statistics.median(per_swap_cvs) if per_swap_cvs else None)
        metrics[name+'_repeatable_swaps_n'] = len(per_swap_cvs)
    ratios = []
    for r in timed:
        kh, comb = num(r,'kh_selection_elapsed_s'), num(r,'comb_selection_elapsed_s')
        if kh is not None and kh > 0 and comb is not None: ratios.append(comb/kh)
    metrics['paired_selection_time_ratio_median'] = statistics.median(ratios) if ratios else None
    metrics['comb_status_counts'] = dict(Counter(str(r.get('comb_status')) for r in timed if r.get('comb_status')))
    metrics['comb_timeout_count'] = sum(str(r.get('comb_timed_out','')).lower() in ('true','1') for r in timed)
    metrics['comb_truncated_count'] = sum(str(r.get('comb_truncated','')).lower() in ('true','1') for r in timed)
    metrics['analytical_scores_present_n'] = sum(num(r,'kh_selection_utility_analytical_usd') is not None for r in timed)
    metrics['timed_executions'] = len(timed)
    return metrics


def read_csvs(paths):
    rows = []
    for p in paths:
        with p.open('r',newline='',encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            required={'pool_id','block_number','transaction_hash','observed_utility_usd','kh_utility_usd','combinatorial_utility_usd'}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f'{p}: required columns missing: {sorted(required-set(reader.fieldnames or []))}')
            rows += list(reader)
    # Disallow ambiguity if same pool, swap, repetition appears in multiple input files.
    seen=set()
    for r in rows:
        key=(r['pool_id'],r['block_number'],r['transaction_hash'].lower(),r.get('repeat') or '0')
        if key in seen: raise ValueError(f'Duplicate measurement across input files: {key}')
        seen.add(key)
    return rows


def format_num(n): return 'n/a' if n is None else f'{n:,.4f}'


def main(argv=None):
    a = parse_args(argv)
    rows = read_csvs(a.inputs)
    pools = sorted({r['pool_id'] for r in rows})
    grouped={pid: [r for r in rows if r['pool_id']==pid] for pid in pools}
    summary={'assumptions':['Per-swap unit of analysis','Modeled utility in USD, not verified realized P&L',
              'No protocol fee retention','Repeated runs counted once for economics, all for timing',
              'KH internal analytical score is not equivalent to the final simulated utility'],
             'tie_eps_usd':a.tie_eps,'overall':summarize(rows,a.tie_eps),
             'by_pool':{p:summarize(rs,a.tie_eps) for p,rs in grouped.items()}}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/'optimizer_performance_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    md=['# JIT optimizer performance comparison','',
        'All utilities are **modeled net utility in USD**, not confirmed realized on-chain LP profit.',
        'The analytical method retains its internal decision score; reported KH utility is the common simulator evaluation.',
        f'Paired utility ties use an absolute tolerance of USD {a.tie_eps:g}.','',
        '## Per-pool summary','',
        '| Pool | Paired swaps | Observed (USD) | KH (USD) | Combinatorial (USD) | Gain (USD) | KH–comb ties |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for p,m in summary['by_pool'].items():
        md.append(f"| {p} | {m['comparable_swaps']} | {format_num(m['observed_utility_sum_usd'])} | {format_num(m['kh_utility_sum_usd'])} | {format_num(m['combinatorial_utility_sum_usd'])} | {format_num(m['gain_sum_usd'])} | {m['kh_comb_agree_swaps']} |")
    m=summary['overall']
    md += ['', '## Combined results','',
           f"- Comparable JIT swaps: **{m['comparable_swaps']}** of {m['unique_swaps']} ({m['unpaired_swaps']} missing a complete comparison).",
           f"- Modeled gain: **USD {format_num(m['gain_sum_usd'])}**; mean USD {format_num(m['gain_mean_usd'])}; median USD {format_num(m['gain_median_usd'])}.",
           f"- Improved / tied / worse versus observed: {m['improved_swaps']} / {m['tied_observed_swaps']} / {m['worse_swaps']}.",
           f"- KH–combinatorial ties: {m['kh_comb_agree_swaps']} / {m['comparable_swaps']}.",
           '', '## Repeated-run quality checks', '',
           f"- Valid runs per swap (min/max): {m['repetitions_min']} / {m['repetitions_max']}.",
           f"- Swaps with inconsistent economic utility across repeats (tolerance $0.000001): {m['economic_repeat_inconsistency_swaps']}.",
           f"- Swaps with varying number of combinatorial candidates: {m['candidate_count_repeat_inconsistency_swaps']}.",
           '', '## Timing (only rows where all three utility results are available)', '',
           '| Metric | Median | p90 | Measurements |','|---|---:|---:|---:|']
    for k in ('kh_selection_elapsed_s','comb_selection_elapsed_s','kh_total_elapsed_s','comb_total_elapsed_s','comb_candidate_count'):
        md.append(f"| {k} | {format_num(m[k+'_median'])} | {format_num(m[k+'_p90'])} | {m[k+'_n']} |")
    md += ['', 'Median of per-swap median timings (seconds; each swap has equal weight):', '',
           '| Timing metric | Median of per-swap medians | Median within-swap CV | Swaps with ≥2 runs |',
           '|---|---:|---:|---:|']
    for k in ('kh_selection_elapsed_s','comb_selection_elapsed_s','kh_total_elapsed_s','comb_total_elapsed_s'):
        cv=m[k+'_within_swap_cv_median']
        md.append(f"| {k} | {format_num(m[k+'_per_swap_median_of_medians'])} | {format_num(cv) if cv is not None else 'n/a'} | {m[k+'_repeatable_swaps_n']} |")
    md += ['', f"Paired median combinatorial/KH selection-time ratio: **{format_num(m['paired_selection_time_ratio_median'])}×**.",
           f"Analytical selection score available in {m['analytical_scores_present_n']} timed records (do not interpret it as final utility).",
           f"Combinatorial terminations: {m['comb_status_counts']}; timeouts: {m['comb_timeout_count']}; truncations: {m['comb_truncated_count']}.",
           '', '## Methodological limitations', '',
           '- A time- or candidate-limited combinatorial incumbent is not necessarily the global optimum.',
           '- Optimization/runtime comparisons are hardware- and load-dependent; repeat runs and record environment.',
           '- A missing KH result must not be interpreted as utility zero; zero is valid only when explicitly returned.',
           '- This report does not establish real protocol-fee distributions or global optimality.', '']
    (a.output_dir/'optimizer_performance_report.md').write_text('\n'.join(md))
    print(f"Analyzed {m['comparable_swaps']} comparable swaps across {len(pools)} pool(s)")
    return 0

if __name__=='__main__': raise SystemExit(main())
