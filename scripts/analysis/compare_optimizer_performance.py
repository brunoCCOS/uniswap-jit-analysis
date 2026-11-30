#!/usr/bin/env python3
"""Compare modeled JIT utility for observed, KH and combinatorial positions.

Reads original swaps_enriched.parquet or .csv / .csv.gz for one or multiple
pools. Economic analysis ONLY: no optimizer timing or benchmark repetitions.
A missing utility is not equivalent to the valid zero-liquidity utility 0.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED = {'block_number', 'transaction_hash', 'is_jit',
            'actual_utility_usd', 'kh_optimal_utility_usd', 'optimal_utility_usd'}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path,
                        help='One or more swaps_enriched.parquet / .csv / .csv.gz files')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tie-eps', type=float, default=.01,
                        help='Absolute USD tolerance for a utility tie (default: 0.01)')
    parser.add_argument('--pool-ids', nargs='*', default=None,
                        help='Optional pool IDs for input files in the same order (otherwise parent folder or pool_id column)')
    args = parser.parse_args(argv)
    if not math.isfinite(args.tie_eps) or args.tie_eps < 0:
        parser.error('--tie-eps must be finite and nonnegative')
    if args.pool_ids is not None and len(args.pool_ids) != len(args.inputs):
        parser.error('--pool-ids must provide one ID per input file')
    return args


def _read_rows(path):
    name = path.name.lower()
    if name.endswith('.parquet'):
        try:
            import polars as pl
        except ImportError as exc:
            raise RuntimeError('Reading Parquet requires Polars: pip install polars') from exc
        df = pl.read_parquet(path)
        cols = set(df.columns)
        missing = REQUIRED - cols
        if missing:
            raise ValueError(f'{path}: required columns missing: {sorted(missing)}')
        wanted = list(REQUIRED | ({'pool_id', 'volume_usd', 'direction'} & cols))
        return df.select(wanted).iter_rows(named=True)
    if name.endswith('.csv.gz') or name.endswith('.csv'):
        opener = gzip.open if name.endswith('.gz') else open
        def iterator():
            with opener(path, 'rt', newline='', encoding='utf-8-sig') as fh:
                reader = csv.DictReader(fh)
                missing = REQUIRED - set(reader.fieldnames or ())
                if missing:
                    raise ValueError(f'{path}: required columns missing: {sorted(missing)}')
                yield from reader
        return iterator()
    raise ValueError(f'{path}: expected .parquet, .csv or .csv.gz')


def _number(x):
    if x is None or str(x).strip() == '':
        return None
    try:
        value = float(x)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _boolean(x):
    if isinstance(x, bool):
        return x
    val = str(x).strip().lower()
    if val in ('true', '1', 'yes'):
        return True
    if val in ('false', '0', 'no', ''):
        return False
    raise ValueError(f'Invalid is_jit value: {x!r}')


def read_enriched(paths, pool_ids=None):
    selected = []
    seen = set()
    for idx, path in enumerate(paths):
        explicit_pool = pool_ids[idx] if pool_ids is not None else None
        fallback_pool = path.parent.name if path.parent.name not in ('.', '') else path.stem
        for row in _read_rows(path):
            if not _boolean(row['is_jit']):
                continue
            pool = explicit_pool or str(row.get('pool_id') or fallback_pool)
            block = str(row['block_number'])
            tx = str(row['transaction_hash']).lower()
            key = (pool, block, tx)
            if key in seen:
                raise ValueError(f'Duplicate JIT swap in input files: {key}')
            seen.add(key)
            selected.append({'pool_id':pool, 'block_number':block, 'transaction_hash':tx,
                             'direction':row.get('direction'), 'volume_usd':_number(row.get('volume_usd')),
                             'observed':_number(row['actual_utility_usd']),
                             'kh':_number(row['kh_optimal_utility_usd']),
                             'combinatorial':_number(row['optimal_utility_usd'])})
    return selected


def summarize(rows, eps):
    paired = [r for r in rows if all(r[k] is not None for k in ('observed','kh','combinatorial'))]
    obs_comb = [r for r in rows if r['observed'] is not None and r['combinatorial'] is not None]
    obs_kh = [r for r in rows if r['observed'] is not None and r['kh'] is not None]
    gains = [r['combinatorial']-r['observed'] for r in obs_comb]
    gain_pair = [r['combinatorial']-r['observed'] for r in paired]
    def sum_col(rs,k): return sum(r[k] for r in rs)
    return {
        'jit_swaps':len(rows),
        'observed_available':sum(r['observed'] is not None for r in rows),
        'kh_available':sum(r['kh'] is not None for r in rows),
        'combinatorial_available':sum(r['combinatorial'] is not None for r in rows),
        'observed_vs_combinatorial_n':len(obs_comb),
        'observed_vs_kh_n':len(obs_kh),
        'three_way_comparable_n':len(paired),
        'three_way_missing_n':len(rows)-len(paired),
        'observed_sum_usd_on_three_way':sum_col(paired,'observed'),
        'kh_sum_usd_on_three_way':sum_col(paired,'kh'),
        'combinatorial_sum_usd_on_three_way':sum_col(paired,'combinatorial'),
        'combinatorial_gain_sum_usd':sum(gains),
        'combinatorial_gain_mean_usd':statistics.mean(gains) if gains else None,
        'combinatorial_gain_median_usd':statistics.median(gains) if gains else None,
        'combinatorial_improved_n':sum(g > eps for g in gains),
        'combinatorial_tied_n':sum(abs(g) <= eps for g in gains),
        'combinatorial_worse_n':sum(g < -eps for g in gains),
        'kh_vs_combinatorial_tied_n':sum(abs(r['kh']-r['combinatorial']) <= eps for r in paired),
        'kh_vs_combinatorial_max_abs_diff_usd':max((abs(r['kh']-r['combinatorial']) for r in paired),default=None),
        'observed_negative_n':sum(r['observed'] is not None and r['observed'] < 0 for r in rows),
        'combinatorial_zero_utility_n':sum(r['combinatorial'] == 0 for r in rows),
        'paired_gain_sum_usd':sum(gain_pair),
    }


def _fmt(n):
    return 'n/a' if n is None else f'{n:,.2f}'


def main(argv=None):
    args = parse_args(argv)
    rows = read_enriched(args.inputs, args.pool_ids)
    groups = defaultdict(list)
    for row in rows: groups[row['pool_id']].append(row)
    summary = {'methodology': {
        'unit':'swap', 'utility':'modeled net JIT utility in USD',
        'protocol_fee_retention':'assumed zero', 'tie_eps_usd':args.tie_eps,
        'input':'persisted optimizer outcomes (not a fresh optimization run)',
        'timing_included':False,
        'missing_values':'missing KH/combinatorial outcomes excluded pairwise, never set to zero'},
        'overall':summarize(rows,args.tie_eps),
        'by_pool':{k:summarize(v,args.tie_eps) for k,v in sorted(groups.items())}}
    args.output_dir.mkdir(parents=True,exist_ok=True)
    (args.output_dir/'optimizer_utility_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    lines = ['# Comparison of JIT allocation utility', '',
             'Values are **modeled net utility (USD)**, not independently verified realized LP profit.',
             'Each swap is analyzed once. KH and combinatorial are compared using their **reported simulated** utilities, not the KH internal analytical score.',
             f'Absolute tie tolerance: USD {args.tie_eps:g}. No protocol fee retention is assumed.', '',
             '## Coverage and results by pool', '',
             '| Pool | JIT swaps | Three-way paired | Missing KH | Observed USD (paired) | KH USD (paired) | Combinatorial USD (paired) | Combinatorial gain USD (all available) |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for pool, val in summary['by_pool'].items():
        lines.append(f"| {pool} | {val['jit_swaps']} | {val['three_way_comparable_n']} | {val['jit_swaps']-val['kh_available']} | {_fmt(val['observed_sum_usd_on_three_way'])} | {_fmt(val['kh_sum_usd_on_three_way'])} | {_fmt(val['combinatorial_sum_usd_on_three_way'])} | {_fmt(val['combinatorial_gain_sum_usd'])} |")
    s=summary['overall']
    lines += ['', '## Overall', '',
              f"- JIT swaps: **{s['jit_swaps']}**; complete three-way comparisons: **{s['three_way_comparable_n']}**.",
              f"- Observed vs combinatorial comparisons: **{s['observed_vs_combinatorial_n']}**; gain **USD {_fmt(s['combinatorial_gain_sum_usd'])}**.",
              f"- Improved / tied / worse (combinatorial vs observed): **{s['combinatorial_improved_n']} / {s['combinatorial_tied_n']} / {s['combinatorial_worse_n']}**.",
              f"- KH vs combinatorial ties among complete cases: **{s['kh_vs_combinatorial_tied_n']} / {s['three_way_comparable_n']}**.",
              f"- Observed negative-utility swaps: **{s['observed_negative_n']}**; combinatorial zero-utility outcomes: **{s['combinatorial_zero_utility_n']}**.",
              '', '## Important interpretation', '',
              '- A missing KH outcome is **not** a zero-utility position; coverage and denominators are explicit.',
              '- Aggregate totals for three-way comparisons use only rows where all three utilities exist.',
              '- The gain column uses the larger observed/combinatorial matched sample, which may differ from the three-way sample.',
              '- The script reads persisted results; it does not reoptimize or certify their provenance or optimality.',
              '- Execution time and candidate-search convergence belong to a separate computational analysis.', '']
    (args.output_dir/'optimizer_utility_report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f"JIT swaps: {s['jit_swaps']}; 3-way comparisons: {s['three_way_comparable_n']}; observed/combinatorial comparisons: {s['observed_vs_combinatorial_n']}")
    print(f"Report: {args.output_dir/'optimizer_utility_report.md'}")
    return 0


if __name__=='__main__':
    raise SystemExit(main())
