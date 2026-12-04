"""
CLI entry point.

Usage:
    python -m scripts.process 2697600
    python -m scripts.process --all
    python -m scripts.process --all --parallel
"""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import click

# Ensure project root is on sys.path when run as a script
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import ALL_POOLS, POOL_BY_ID, PoolConfig
from src.enricher import enrich_pool_datasets, EnrichmentOptions
from src.loader import load_events

OUTPUT_ROOT = Path(__file__).parent.parent / "output"

def run_pool(cfg: PoolConfig, options: EnrichmentOptions | None = None, output_root: Path = OUTPUT_ROOT) -> dict:
    t0 = time.time()
    out_dir = output_root / cfg.pool_id
    out_dir.mkdir(parents=True, exist_ok=True)

    click.echo(f"[{cfg.pool_id}] Loading {cfg.total_csv.name} …")
    df = load_events(cfg)
    click.echo(f"[{cfg.pool_id}] {len(df):,} events loaded")

    options = options or EnrichmentOptions()
    result = enrich_pool_datasets(df, cfg, options)
    for name, frame in (
        ("swaps_shared.parquet", result.shared),
        ("jit_observed.parquet", result.observed_jit),
        ("analytical.parquet", result.analytical),
        ("combinatorial.parquet", result.combinatorial),
        ("swap_tick_segments.parquet", result.segments),
        ("jit_sandwiches.parquet", result.sandwiches),
        ("optimizer_summary.parquet", result.summary),
    ):
        if frame.height:
            frame.write_parquet(out_dir / name)
        elif (out_dir / name).exists():
            (out_dir / name).unlink()  # do not leave stale output from another run
    swaps_df, jit_df = result.shared, result.sandwiches

    elapsed = time.time() - t0
    stats = {
        "pool_id": cfg.pool_id,
        "pair": cfg.pair_label,
        "fee_bps": cfg.fee_millionths / 100,
        "total_events": len(df),
        "total_swaps": len(swaps_df),
        "jit_count": len(jit_df),
        "elapsed_s": round(elapsed, 1),
        "experiment_config": {
            "deadlines_s": list(options.combinatorial_deadlines),
            "analytical_psis": list(options.analytical_psis),
            "analytical_repetitions": options.analytical_repetitions,
            "combinatorial_repetitions": options.combinatorial_repetitions,
            "run_analytical": options.run_analytical,
            "run_combinatorial": options.run_combinatorial,
            "deadline_only": options.deadline_only,
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(stats, indent=2))
    click.echo(
        f"[{cfg.pool_id}] Done — {stats['total_swaps']:,} swaps, "
        f"{stats['jit_count']} JIT sandwiches ({elapsed:.1f}s)"
    )
    return stats


def _prompt_bool(label: str, default: bool) -> bool:
    return click.confirm(label, default=default)


def _parse_deadlines(raw: str) -> tuple[float, ...]:
    try:
        values = tuple(float(value.strip()) for value in raw.split(","))
    except ValueError as exc:
        raise click.BadParameter("Use comma-separated numbers, e.g. 3,10,20") from exc
    if not values or any(value <= 0 for value in values):
        raise click.BadParameter("Deadlines must be positive")
    return values


def _parse_psis(raw: str) -> tuple[float, ...]:
    try:
        values = tuple(float(value.strip()) for value in raw.split(","))
    except ValueError as exc:
        raise click.BadParameter("Use comma-separated numbers, e.g. 0.2,0.5,1") from exc
    if not values or any(not math.isfinite(v) or not 0 < v <= 1 for v in values):
        raise click.BadParameter("Psi values must satisfy 0 < psi <= 1")
    return tuple(dict.fromkeys(1.0 if math.isclose(v, 1.0) else v for v in values))


@click.command()
@click.argument("pool_id", required=False)
@click.option("--all", "process_all", is_flag=True, help="Process all pools.")
@click.option("--parallel", is_flag=True, help="Parallelize pools (with --all).")
@click.option("--deadlines", default=None, help="Comma-separated combinatorial deadlines in seconds; e.g. 3,10,20.")
@click.option("--combinatorial-runs", "combinatorial_runs", type=click.IntRange(min=1), default=None, help="Repeated combinatorial runs per deadline.")
@click.option("--psi", "--psis", default=None, help="Comma-separated analytical fee-sharing exponents; e.g. 0.2,0.5,1 (default: 1).")
@click.option("--analytical-runs", "analytical_runs", type=click.IntRange(min=1), default=None, help="Repeated analytical runs.")
@click.option("--analytical/--no-analytical", default=None, help="Enable/disable analytical optimizer.")
@click.option("--combinatorial/--no-combinatorial", default=None, help="Enable/disable combinatorial optimizer.")
@click.option("--deadline-only/--candidate-cap", default=None, help="Deadline only or legacy 10k candidate cap.")
@click.option("--data-root", type=click.Path(file_okay=False, path_type=Path), default=None, help="Root directory of raw pool CSV folders.")
@click.option("--output-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Root directory for generated Parquet datasets.")
@click.option("--interactive/--no-interactive", default=None, help="Guided prompts, or defaults for missing values.")
def main(pool_id: str | None, process_all: bool, parallel: bool, deadlines: str | None, psi: str | None,
         combinatorial_runs: int | None, analytical_runs: int | None, analytical: bool | None, combinatorial: bool | None,
         deadline_only: bool | None, data_root: Path | None, output_dir: Path | None,
         interactive: bool | None) -> None:
    """Produce common, observed-JIT, analytical and combinatorial datasets."""
    # Never prompt in automation; automatically guide only on a real terminal.
    guide = sys.stdin.isatty() if interactive is None else interactive
    if process_all:
        pools = ALL_POOLS
    elif pool_id:
        if pool_id not in POOL_BY_ID:
            raise click.BadParameter(f"Unknown pool '{pool_id}'. Valid: {list(POOL_BY_ID)}")
        pools = [POOL_BY_ID[pool_id]]
    elif guide:
        selected = click.prompt("Pool ID (or 'all')", default=ALL_POOLS[0].pool_id)
        if selected.lower() == "all":
            pools = ALL_POOLS
        elif selected in POOL_BY_ID:
            pools = [POOL_BY_ID[selected]]
        else:
            raise click.BadParameter(f"Unknown pool '{selected}'")
    else:
        raise click.UsageError("Supply a pool_id or --all in noninteractive mode")

    if guide:
        if deadlines is None:
            deadlines = click.prompt("Deadlines in seconds (comma-separated)", default="20")
        if combinatorial_runs is None:
            combinatorial_runs = click.prompt("Combinatorial runs per deadline", default=3, type=click.IntRange(min=1))
        if analytical_runs is None:
            analytical_runs = click.prompt("Analytical runs", default=3, type=click.IntRange(min=1))
        if analytical is None:
            analytical = _prompt_bool("Run analytical optimizer?", True)
        if analytical and psi is None:
            psi = click.prompt("Analytical psi values (comma-separated)", default="1")
        if combinatorial is None:
            combinatorial = _prompt_bool("Run combinatorial optimizer?", True)
        if deadline_only is None:
            deadline_only = _prompt_bool("Use deadline only (no candidate cap)?", True)

    if data_root is not None:
        pools = [replace(cfg, pool_dir=data_root / cfg.pool_dir.name) for cfg in pools]

    options = EnrichmentOptions(
        combinatorial_deadlines=_parse_deadlines(deadlines or "20"),
        analytical_psis=_parse_psis(psi if psi is not None else "1"),
        combinatorial_repetitions=combinatorial_runs or 3,
        analytical_repetitions=analytical_runs or 3,
        run_analytical=True if analytical is None else analytical,
        run_combinatorial=True if combinatorial is None else combinatorial,
        deadline_only=True if deadline_only is None else deadline_only,
    )
    if parallel and len(pools) > 1:
        with ProcessPoolExecutor(max_workers=len(pools)) as ex:
            futures = {ex.submit(run_pool, cfg, options, output_dir or OUTPUT_ROOT): cfg.pool_id for cfg in pools}
            failures = []
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:
                    failures.append((futures[fut], exc))
                    click.echo(f"[{futures[fut]}] FAILED: {exc}", err=True)
            if failures:
                raise click.ClickException(f"{len(failures)} pool(s) failed")
    else:
        for cfg in pools:
            run_pool(cfg, options, output_dir or OUTPUT_ROOT)


if __name__ == "__main__":
    main()
