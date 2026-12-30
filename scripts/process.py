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
from src.enricher import enrich_pool_datasets, EnrichmentOptions, experiments_from_inputs, _analytical_frame, _frame
import polars as pl
import hashlib
import os
import tempfile

from src.enricher import run_search_history
from src.loader import load_events

OUTPUT_ROOT = Path(__file__).parent.parent / "output"

def _write_bundle(path, frames, metadata):
    """Publish a complete bundle; never delete unrelated partitions."""
    path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path) as tmp:
        tmp = Path(tmp)
        for name, frame in frames.items():
            if not frame.width:
                frame = pl.DataFrame(schema={"swap_id": pl.String})
            frame.write_parquet(tmp / name)
        (tmp / "metadata.json").write_text(json.dumps(metadata, indent=2))
        for name in frames:
            os.replace(tmp / name, path / name)
        os.replace(tmp / "metadata.json", path / "metadata.json")


def run_pool(cfg, options=None, output_root=OUTPUT_ROOT, stage="all", overwrite=False,
             max_deadline=None):
    options = options or EnrichmentOptions()
    root = output_root / cfg.pool_id
    shared = root / "shared"
    cache = shared / "optimizer_inputs.parquet"
    if stage in ("all", "shared") and (not cache.exists() or (overwrite and stage == "shared")):
        df = load_events(cfg)
        result = enrich_pool_datasets(df, cfg, replace(options, run_observed=False,
            run_analytical=False, run_combinatorial=False, capture_inputs=True))
        inputs = result.inputs if result.inputs.width else pl.DataFrame(schema={"swap_id": pl.String, "payload": pl.String})
        # A changed input snapshot must not silently mix with older experiments.
        if cache.exists() and any((root / x).exists() for x in ("observed", "analytical", "combinatorial")):
            raise click.ClickException("Use a new --output-dir to rebuild shared inputs with existing experiments")
        _write_bundle(shared, {"swaps_shared.parquet": result.shared,
            "swap_tick_segments.parquet": result.segments, "jit_sandwiches.parquet": result.sandwiches,
            "optimizer_inputs.parquet": inputs}, {"pool_id": cfg.pool_id, "schema_version": 3,
            "total_events": len(df), "total_swaps": len(result.shared), "jit_count": len(result.sandwiches)})
    if stage == "shared":
        return
    if not cache.exists():
        raise click.ClickException(f"Missing {cache}; run --stage shared first")
    if max_deadline is not None:
        if overwrite:
            raise click.ClickException(
                "History results are never overwritten; use a new --output-dir"
            )
        jobs = []
        if stage == "analytical" or (stage == "all" and options.run_analytical):
            jobs.extend(
                ("analytical", psi, options.analytical_repetitions)
                for psi in options.analytical_psis
            )
        if stage == "combinatorial" or (stage == "all" and options.run_combinatorial):
            jobs.append(("combinatorial", 1.0, options.combinatorial_repetitions))
        # Claim the complete output directory before running any optimizer.
        destination = root / "search_history"
        destination.mkdir(parents=True, exist_ok=False)
        snapshot = hashlib.sha256(cache.read_bytes()).hexdigest()
        inputs = pl.read_parquet(cache)
        for method, psi, repetitions in jobs:
            path = destination / method / f"psi={psi!r}"
            history, runs = run_search_history(
                inputs,
                cfg,
                method,
                psi,
                repetitions,
                max_deadline,
            )
            _write_bundle(
                path,
                {"history.parquet": history, "runs.parquet": runs},
                {
                    "pool_id": cfg.pool_id,
                    "method": method,
                    "psi": psi,
                    "max_deadline_s": max_deadline,
                    "repetitions": repetitions,
                    "input_sha256": snapshot,
                    "elapsed_s": "Wall clock since optimizer entry; common swap setup excluded",
                    "valuation": "All published allocations simulated after the search",
                    "completion": "Algorithm finished its numerical search; not a global optimality certificate",
                },
            )
            click.echo(f"Saved {path}")
        return
    inputs = pl.read_parquet(cache)
    snapshot = hashlib.sha256(cache.read_bytes()).hexdigest()
    base = replace(options, run_observed=False, run_analytical=False, run_combinatorial=False)
    jobs = []
    if stage in ("all", "observed"):
        jobs.append(("observed", root / "observed", replace(base, run_observed=True), 1))
    if stage == "analytical" or (stage == "all" and options.run_analytical):
        for psi in options.analytical_psis:
            jobs.append(("analytical", root / "analytical" / f"psi={psi!r}", replace(base, run_analytical=True, analytical_psis=(psi,)), options.analytical_repetitions))
    if stage == "combinatorial" or (stage == "all" and options.run_combinatorial):
        for deadline in options.combinatorial_deadlines:
            path = root / "combinatorial" / f"deadline_s={deadline!r}" / f"spacing={cfg.tick_spacing}_cap={not options.deadline_only}"
            jobs.append(("combinatorial", path, replace(base, run_combinatorial=True, combinatorial_deadlines=(deadline,)), options.combinatorial_repetitions))
    for method, path, settings, repetitions in jobs:
        manifest = path / "metadata.json"
        if manifest.exists() and not overwrite:
            previous = json.loads(manifest.read_text())
            if previous.get("input_sha256") != snapshot:
                raise click.ClickException(f"Input snapshot mismatch: {path}")
            if previous.get("repetitions") != repetitions:
                raise click.ClickException(f"Different repetition count at {path}; use --overwrite or a new --output-dir")
            click.echo(f"Skipping existing {path}")
            continue
        ctx = experiments_from_inputs(inputs, cfg, settings)
        frame = _analytical_frame(ctx.analytical) if method == "analytical" else _frame(ctx.combinatorial if method == "combinatorial" else ctx.observed)
        frames = {"results.parquet" if method != "observed" else "jit_observed.parquet": frame}
        if method != "observed":
            frames["summary.parquet"] = _frame(ctx.summary)
        _write_bundle(path, frames, {"pool_id": cfg.pool_id, "method": method,
            "schema_version": 3, "analytical_schema_version": 2, "input_sha256": snapshot,
            "repetitions": repetitions, "psi": list(settings.analytical_psis) if method == "analytical" else None,
            "deadlines_s": list(settings.combinatorial_deadlines) if method == "combinatorial" else None,
            "deadline_only": settings.deadline_only, "tick_spacing": cfg.tick_spacing})
        click.echo(f"Saved {path}")


def _prompt_bool(label: str, default: bool) -> bool:
    return click.confirm(label, default=default)


def _parse_deadlines(raw: str) -> tuple[float, ...]:
    try:
        values = tuple(float(value.strip()) for value in raw.split(","))
    except ValueError as exc:
        raise click.BadParameter("Use comma-separated numbers, e.g. 3,10,20") from exc
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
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


def _prompt_values(label, default, parser):
    def validate(raw):
        try:
            parser(raw)
        except click.BadParameter as exc:
            raise click.BadParameter(str(exc)) from exc
        return raw
    return click.prompt(label, default=default, value_proc=validate)


@click.command()
@click.option("--max-deadline", type=click.FloatRange(min=0, min_open=True), default=None,
              help="One search up to this maximum; save and value all improvements afterward.")
@click.argument("pool_id", required=False)
@click.option("--stage", type=click.Choice(["all", "shared", "observed", "analytical", "combinatorial"]), default=None)
@click.option("--overwrite/--no-overwrite", default=None, help="Replace only selected experiment partitions.")
@click.option("--all", "process_all", is_flag=True, help="Process all pools.")
@click.option("--parallel", is_flag=True, help="Parallelize pools (with --all).")
@click.option("--deadlines", default=None, help="Legacy mode only: comma-separated combinatorial deadlines. Use --max-deadline for search history.")
@click.option("--combinatorial-runs", "combinatorial_runs", type=click.IntRange(min=1), default=None, help="Repeated combinatorial runs per deadline.")
@click.option("--psi", "--psis", default=None, help="Comma-separated analytical fee-sharing exponents; e.g. 0.2,0.5,1 (default: 1).")
@click.option("--analytical-runs", "analytical_runs", type=click.IntRange(min=1), default=None, help="Repeated analytical runs.")
@click.option("--analytical/--no-analytical", default=None, help="Enable/disable analytical optimizer.")
@click.option("--combinatorial/--no-combinatorial", default=None, help="Enable/disable combinatorial optimizer.")
@click.option("--deadline-only/--candidate-cap", default=None, help="Deadline only or legacy 10k candidate cap.")
@click.option("--data-root", type=click.Path(file_okay=False, path_type=Path), default=None, help="Root directory of raw pool CSV folders.")
@click.option("--output-dir", type=click.Path(file_okay=False, path_type=Path), default=None, help="Root directory for generated Parquet datasets.")
@click.option("--interactive/--no-interactive", default=None, help="Guided prompts, or defaults for missing values.")
def main(max_deadline, pool_id: str | None, process_all: bool, parallel: bool, deadlines: str | None, psi: str | None,
         combinatorial_runs: int | None, analytical_runs: int | None, analytical: bool | None, combinatorial: bool | None,
         deadline_only: bool | None, data_root: Path | None, output_dir: Path | None,
         interactive: bool | None, stage: str | None, overwrite: bool | None) -> None:
    """Produce common, observed-JIT, analytical and combinatorial datasets."""
    if max_deadline is not None:
        if not math.isfinite(max_deadline):
            raise click.BadParameter("Maximum deadline must be finite")
        if deadlines is not None or deadline_only is False:
            raise click.UsageError("Use only --max-deadline in history mode, without candidate cap")
        if overwrite:
            raise click.UsageError("History mode never overwrites existing outputs")
        deadline_only = True
        if stage in ("shared", "observed"):
            raise click.UsageError("--max-deadline applies to optimizer stages")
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

    if stage is None:
        if guide:
            stages = ("shared", "observed", "analytical", "combinatorial", "all")
            click.echo("Select processing stage:")
            for i, name in enumerate(stages, 1):
                click.echo(f"  {i}. {name}")
            stage = stages[click.prompt("Choice", type=click.IntRange(1, 5), default=5) - 1]
        else:
            stage = "all"
    if guide:
        if stage == "all":
            if analytical is None:
                analytical = _prompt_bool("Run analytical optimizer?", True)
            if combinatorial is None:
                combinatorial = _prompt_bool("Run combinatorial optimizer?", True)
        if stage == "analytical" or (stage == "all" and analytical):
            if psi is None:
                psi = _prompt_values("Analytical psi values (comma-separated)", "1", _parse_psis)
            if analytical_runs is None:
                analytical_runs = click.prompt("Analytical runs", default=3, type=click.IntRange(min=1))
        if stage == "combinatorial" or (stage == "all" and combinatorial):
            if deadlines is None and max_deadline is None:
                deadlines = _prompt_values("Deadlines in seconds (comma-separated)", "20", _parse_deadlines)
            if combinatorial_runs is None:
                combinatorial_runs = click.prompt("Combinatorial runs per deadline", default=3, type=click.IntRange(min=1))
            if deadline_only is None:
                deadline_only = _prompt_bool("Use deadline only (no candidate cap)?", True)
            click.echo("Tick spacing (fixed by pool): " + ", ".join(f"{cfg.pool_id}={cfg.tick_spacing}" for cfg in pools))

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
    if guide:
        click.echo(f"\nStage: {stage}; pools: {', '.join(cfg.pool_id for cfg in pools)}")
        for cfg in pools:
            root = (output_dir or OUTPUT_ROOT) / cfg.pool_id
            paths = []
            if stage in ("shared", "all"):
                paths.append(root / "shared")
            if stage in ("observed", "all"):
                paths.append(root / "observed")
            if stage == "analytical" or (stage == "all" and options.run_analytical):
                paths.extend(root / "analytical" / f"psi={v!r}" for v in options.analytical_psis)
            if stage == "combinatorial" or (stage == "all" and options.run_combinatorial):
                paths.extend(root / "combinatorial" / f"deadline_s={v!r}" / f"spacing={cfg.tick_spacing}_cap={not options.deadline_only}" for v in options.combinatorial_deadlines)
            for path in paths:
                exists = (path / ("optimizer_inputs.parquet" if path.name == "shared" else "metadata.json")).exists()
                click.echo(f"  {'EXISTING' if exists else 'NEW'} {path}")
            if stage not in ("all", "shared") and not (root / "shared" / "optimizer_inputs.parquet").exists():
                click.echo("  WARNING: shared inputs missing; run shared first.")
        if overwrite is None:
            overwrite = _prompt_bool("Overwrite existing selected results?", False)
        if stage == "all" and overwrite:
            click.echo("Existing shared inputs will be reused; only selected experiments are replaced.")
        if not click.confirm("Proceed?", default=True):
            click.echo("Cancelled; no files changed.")
            return
    overwrite = bool(overwrite)
    if parallel and len(pools) > 1:
        with ProcessPoolExecutor(max_workers=len(pools)) as ex:
            futures = {ex.submit(run_pool, cfg, options, output_dir or OUTPUT_ROOT, stage, overwrite, max_deadline): cfg.pool_id for cfg in pools}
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
            run_pool(cfg, options, output_dir or OUTPUT_ROOT, stage, overwrite, max_deadline)


if __name__ == "__main__":
    main()
