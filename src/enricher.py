"""
Main enrichment pipeline: sequential event walk producing per-swap and per-tick-segment records.
"""

from __future__ import annotations

import math
import json
from dataclasses import dataclass, field, asdict
from statistics import mean, stdev

import polars as pl
from tqdm import tqdm

from src.config import PoolConfig
from src.fee_accounting import one_range_fee, UnsupportedFeeCase
from src.detector import JITSandwich, detect_jit
from src.optimizers import (
    run_simulation_optimizer, run_analytical_optimizer, evaluate_observed_jit,
    _build_jit_objects,
)
from uniswap_utils.position import Position
from src.price import (
    Q96,
    parse_sqrt_x96,
    position_value_usd,
    segment_amounts,
    sqrt_x96_to_price,
    tick_to_sqrt_x96,
)
from src.state import PoolState

@dataclass
class EnrichmentOptions:
    combinatorial_deadlines: tuple[float, ...] = (20.0,)
    combinatorial_repetitions: int = 3
    analytical_repetitions: int = 3
    run_analytical: bool = True
    run_combinatorial: bool = True
    deadline_only: bool = True
    run_observed: bool = True
    capture_inputs: bool = False
    analytical_psis: tuple[float, ...] = (1.0,)

    def __post_init__(self):
        if not self.analytical_psis or any(not math.isfinite(x) or not 0 < x <= 1 for x in self.analytical_psis):
            raise ValueError("Psi values must satisfy 0 < psi <= 1")
        self.analytical_psis = tuple(dict.fromkeys(1.0 if math.isclose(x, 1.0) else float(x) for x in self.analytical_psis))
        if not self.combinatorial_deadlines or any(x <= 0 for x in self.combinatorial_deadlines):
            raise ValueError("Deadlines must be positive and nonempty")
        if self.combinatorial_repetitions < 1 or self.analytical_repetitions < 1:
            raise ValueError("Repetitions must be >= 1")


@dataclass
class EnrichmentOutput:
    shared: pl.DataFrame
    observed_jit: pl.DataFrame
    analytical: pl.DataFrame
    combinatorial: pl.DataFrame
    segments: pl.DataFrame
    sandwiches: pl.DataFrame
    summary: pl.DataFrame
    inputs: pl.DataFrame


@dataclass
class _RunContext:
    options: EnrichmentOptions
    inputs: list[dict] = field(default_factory=list)
    observed: list[dict] = field(default_factory=list)
    analytical: list[dict] = field(default_factory=list)
    combinatorial: list[dict] = field(default_factory=list)
    summary: list[dict] = field(default_factory=list)


ANALYTICAL_SCHEMA_OVERRIDES = {
    "ranges": pl.List(pl.Struct({"tick_lower": pl.Int32, "tick_upper": pl.Int32,
                                 "liquidity_raw": pl.Float64})),
    "budget_model": pl.String,
    "model_budget_used_usd": pl.Float64,
    "real_budget_used_usd": pl.Float64,
    "real_budget_exceeded": pl.Boolean,
    "analytical_selection_utility_usd": pl.Float64,
}


def _analytical_frame(records: list[dict]) -> pl.DataFrame:
    if not records:
        return pl.DataFrame(schema=ANALYTICAL_SCHEMA_OVERRIDES)
    return pl.from_dicts(records, infer_schema_length=None,
                         schema_overrides=ANALYTICAL_SCHEMA_OVERRIDES)


def _frame(records: list[dict]) -> pl.DataFrame:
    return pl.from_dicts(records, infer_schema_length=None) if records else pl.DataFrame()



def _summarize_trials(trials: list[dict], method: str) -> dict:
    """Aggregate valid final results without treating failed runs as zero utility."""
    def stats(key: str, prefix: str) -> dict:
        values = [float(row[key]) for row in trials if row.get(key) is not None
                  and math.isfinite(float(row[key]))]
        return {f"{prefix}_mean": mean(values) if values else None,
                f"{prefix}_std": stdev(values) if len(values) > 1 else None,
                f"{prefix}_n": len(values)}

    first = trials[0]
    output = {
        "swap_id": first["swap_id"], "transaction_hash": first["transaction_hash"],
        "block_number": first["block_number"], "method": method,
        "config_id": first["config_id"],
        "requested_runs": len(trials),
        "valid_utility_runs": sum(row.get("utility_usd") is not None for row in trials),
        "failed_runs": sum(row.get("status") in ("failed", "no_position") for row in trials),
        "timed_out_runs": sum(row.get("timed_out") is True for row in trials),
    }
    if method == "combinatorial":
        output["deadline_s"] = first["deadline_s"]
    else:
        output["psi"] = first["psi"]
        output["unsupported_runs"] = sum(row.get("status") == "unsupported" for row in trials)
    for col, prefix in (("utility_usd", "utility_usd"),
                        ("total_elapsed_s", "runtime_s"),
                         ("selection_cpu_s", "selection_cpu_s"),
                         ("total_cpu_s", "total_cpu_s"),
                        ("candidate_count", "candidate_count")):
        output.update(stats(col, prefix))
    return output

# ──────────────────────────────────────────────────────────────────────────────
# Output record types (plain dicts for fast accumulation, then one bulk DataFrame)
# ──────────────────────────────────────────────────────────────────────────────


def _empty_swap_record() -> dict:
    return {
        "block_number": None,
        "timestamp": None,
        "transaction_hash": None,
        "transaction_index": None,
        "log_index": None,
        "sender_address": None,
        "recipient_address": None,
        "txFrom": None,
        "amount0": None,
        "amount1": None,
        "token0_price_usd": None,
        "token1_price_usd": None,
        "volume_usd": None,
        "initial_sqrt_x96": None,
        "final_sqrt_x96": None,
        "initial_price": None,
        "final_price": None,
        "price_impact_pct": None,
        "initial_tick": None,
        "final_tick": None,
        "ticks_crossed": None,
        "direction": None,
        "active_liq_start": None,
        "active_liq_end": None,
        "jit_liquidity_weighted": None,
        "passive_liquidity_weighted": None,
        "jit_fraction_weighted": None,
        "is_jit": None,
        "jit_type": None,
        "total_fees_usd": None,
        "fees_to_jit_usd": None,
        "fees_to_passive_usd": None,
        "fee_model_version": None,
        "fee_model_status": None,
        "legacy_fees_to_jit_usd": None,
        "legacy_total_fees_usd": None,
        "validated_fee_input_raw": None,
        "validated_fee_jit_raw": None,
        "validated_fee_input_token": None,
        "fee_protocol_assumption": None,
        "jit_mint_tx": None,
        "jit_burn_tx": None,
        "jit_owner": None,
        "jit_tick_lower": None,
        "jit_tick_upper": None,
        "jit_liquidity_usd": None,
        "jit_liquidity_raw": None,
        "burn_liquidity_raw": None,
        "initial_tick_price": None,
        "final_tick_price": None,
        "no_jit_final_sqrt_x96": None,
        "no_jit_final_tick": None,
        "no_jit_final_price": None,
        "no_jit_price_impact_pct": None,
        "optimal_tick_lower": None,
        "optimal_tick_upper": None,
        "optimal_jit_liquidity": None,
        "optimal_utility_usd": None,
        "actual_utility_usd": None,
        # Auditable observed / combinatorial / analytical evaluation snapshots.
        "observed_initial_value_usd": None,
        "observed_final_value_usd": None,
        "observed_inventory_pnl_usd": None,
        "observed_fees_usd": None,
        "observed_initial_token0_amount": None,
        "observed_initial_token1_amount": None,
        "observed_final_token0_amount": None,
        "observed_final_token1_amount": None,
        "observed_simulation_final_sqrtPriceX96": None,
        "observed_simulation_final_tick": None,
        "observed_simulation_amount_in_raw": None,
        "observed_simulation_amount_out_raw": None,
        "comb_initial_value_usd": None,
        "comb_final_value_usd": None,
        "comb_inventory_pnl_usd": None,
        "comb_fees_usd": None,
        "comb_initial_token0_amount": None,
        "comb_initial_token1_amount": None,
        "comb_final_token0_amount": None,
        "comb_final_token1_amount": None,
        "comb_simulation_final_sqrtPriceX96": None,
        "comb_simulation_final_tick": None,
        "comb_simulation_amount_in_raw": None,
        "comb_simulation_amount_out_raw": None,
        "kh_initial_value_usd": None,
        "kh_final_value_usd": None,
        "kh_inventory_pnl_usd": None,
        "kh_fees_usd": None,
        "kh_initial_token0_amount": None,
        "kh_initial_token1_amount": None,
        "kh_final_token0_amount": None,
        "kh_final_token1_amount": None,
        "kh_simulation_final_sqrtPriceX96": None,
        "kh_simulation_final_tick": None,
        "kh_simulation_amount_in_raw": None,
        "kh_simulation_amount_out_raw": None,

        "kh_range-0_tick_lower": None,
        "kh_range-0_tick_upper": None,
        "kh_range-0_jit_liquidity": None,
        "kh_range-0_optimal_utility_usd": None,
        "kh_range-0_actual_utility_usd": None,

        "kh_range-1_tick_lower": None,
        "kh_range-1_tick_upper": None,
        "kh_range-1_jit_liquidity": None,
        "kh_optimal_utility_usd": None,
        "kh_actual_utility_usd": None,
        
        "comb_ts_mult": None,
        "comb_status": None,
        "comb_candidate_count": None,
        "comb_elapsed_s": None,
        "comb_timed_out": None,
        "comb_truncated": None,
        "comb_time_limit_s": None,
        "comb_selection_elapsed_s": None,
        "comb_selection_cpu_s": None,
        "comb_total_elapsed_s": None,
        "comb_total_cpu_s": None,
        "comb_selection_utility_usd": None,
        "comb_selection_model": None,
        "kh_selection_elapsed_s": None,
        "kh_selection_cpu_s": None,
        "kh_total_elapsed_s": None,
        "kh_total_cpu_s": None,
        "kh_selection_utility_analytical_usd": None,
        "kh_selection_score_status": None,
        "kh_selection_model": None,
        "kh_candidate_pairs": None,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Core per-block processing
# ──────────────────────────────────────────────────────────────────────────────


def _process_block(
    rows: list[dict],
    state: PoolState,
    cfg: PoolConfig,
    swap_records: list[dict],
    segment_records: list[dict],
    jit_records: list[dict],
    context: _RunContext | None = None,
) -> None:
    # Pass 1: detect JIT sandwiches in this block
    jit_map: dict[str, JITSandwich] = detect_jit(rows)

    # Pass 2: update state and emit records
    for row in rows:
        event = row["event"]

        if event == "initialize":
            sqrt_x96 = parse_sqrt_x96(row.get("sqrtPriceX96"))
            tick = _int(row.get("tick")) or 0
            state.sqrt_x96 = sqrt_x96
            state.tick = tick

        elif event == "mint":
            tl = _int(row.get("tickLower"))
            tu = _int(row.get("tickUpper"))
            liq = _int_liq(row.get("liquidity"))
            if tl is not None and tu is not None and liq:
                state.apply_mint(tl, tu, liq)

        elif event == "burn":
            tl = _int(row.get("tickLower"))
            tu = _int(row.get("tickUpper"))
            liq = _int_liq(row.get("liquidity"))
            if tl is not None and tu is not None and liq:
                state.apply_burn(tl, tu, liq)

        elif event == "swap":
            _handle_swap(row, state, cfg, jit_map, swap_records, segment_records, context)

    # Emit JIT sandwich summary records (once per block after processing)
    emitted_mints: set[str] = set()
    for sandwich in jit_map.values():
        if sandwich.mint_tx in emitted_mints:
            continue
        emitted_mints.add(sandwich.mint_tx)
        # Aggregate fees from swap records that belong to this sandwich
        swap_tx_set = set(sandwich.swap_tx_hashes)
        total_fees = fees_to_jit = vol = 0.0
        for r in swap_records:
            if r["transaction_hash"] in swap_tx_set:
                total_fees += r["total_fees_usd"] or 0
                fees_to_jit += r["fees_to_jit_usd"] or 0
                vol += r["volume_usd"] or 0
        jit_records.append(
            {
                "sandwich_id": sandwich.mint_tx,
                "block_number": sandwich.block_number,
                "timestamp": rows[0]["timestamp"],
                "owner": sandwich.owner,
                "mint_tx": sandwich.mint_tx,
                "burn_tx": sandwich.burn_tx,
                "tick_lower": sandwich.tick_lower,
                "tick_upper": sandwich.tick_upper,
                "jit_liquidity": sandwich.jit_liquidity,
                "burn_liquidity": sandwich.burn_liquidity,
                "jit_type": sandwich.jit_type,
                "new_passive_liq": sandwich.new_passive_liq,
                "swap_count": len(sandwich.swap_tx_hashes),
                "total_volume_usd": vol,
                "fees_captured_usd": fees_to_jit,
                "fees_missed_by_passive_usd": fees_to_jit,
                "total_fees_usd": total_fees,
            }
        )


def _handle_swap(
    row: dict,
    state: PoolState,
    cfg: PoolConfig,
    jit_map: dict[str, JITSandwich],
    swap_records: list[dict],
    segment_records: list[dict],
    context: _RunContext | None = None,
) -> None:
    initial_tick = state.tick
    initial_sqrt = state.sqrt_x96
    _parsed_tick = _int(row.get("tick"))
    final_tick = _parsed_tick if _parsed_tick is not None else initial_tick
    final_sqrt = parse_sqrt_x96(row.get("sqrtPriceX96"))
    _parsed_liq = _int(row.get("liquidity"))
    reported_liq = _parsed_liq if _parsed_liq is not None else state.active_liq

    # Use sqrt comparison: ticks don't change for intra-tick swaps
    direction_up = (
        (final_sqrt > initial_sqrt)
        if (initial_sqrt and final_sqrt)
        else (final_tick > initial_tick)
    )
    direction = "buy" if direction_up else "sell"

    # Prices
    dec0, dec1 = cfg.token0_decimals, cfg.token1_decimals
    initial_price = (
        sqrt_x96_to_price(initial_sqrt, dec0, dec1) if initial_sqrt else None
    )
    final_price = sqrt_x96_to_price(final_sqrt, dec0, dec1) if final_sqrt else None

    price_impact = None
    if initial_price and final_price and initial_price != 0:
        price_impact = (final_price - initial_price) / initial_price * 100.0

    # Volume in USD (use input token amount)
    # Parse signed raw token quantities before any float-based USD reporting.
    # Float is not safe for the 18-decimal token amounts used for optimization.
    a0_raw = _int(row.get("amount0")) or 0
    a1_raw = _int(row.get("amount1")) or 0
    a0 = float(a0_raw)
    a1 = float(a1_raw)
    p0 = float(row.get("token0_price_usd") or 0)
    p1 = float(row.get("token1_price_usd") or 0)

    if a0 > 0:
        volume_usd = (a0 / 10**dec0) * p0
    elif a1 > 0:
        volume_usd = (a1 / 10**dec1) * p1
    else:
        volume_usd = 0.0

    # JIT lookup
    jit = jit_map.get(row["transaction_hash"])
    jit_liq_at_start = jit.jit_liquidity if jit else 0

    fee_rate = cfg.fee_millionths / 1_000_000

    # Capture before the walk mutates state.active_liq via tick crossings
    active_liq_start = state.active_liq

    # ── Per-tick segment walk ──────────────────────────────────────────────
    segs = _walk_segments(
        state=state,
        initial_sqrt=initial_sqrt,
        final_sqrt=final_sqrt,
        initial_tick=initial_tick,
        final_tick=final_tick,
        direction_up=direction_up,
        jit=jit,
        cfg=cfg,
        fee_rate=fee_rate,
        p0=p0,
        p1=p1,
        tx_hash=row["transaction_hash"],
        segment_records=segment_records,
    )

    # ── Aggregate across segments ─────────────────────────────────────────
    total_seg_vol = sum(s["segment_volume_usd"] for s in segs)
    total_fees = volume_usd * fee_rate

    # scale = volume_usd / total_seg_vol captures two effects:
    #   1. Fee deduction: V3 moves the price with the net (post-fee) input, so
    #      our formula gives the net amount while the CSV reports gross. scale ≈ 1/(1-fee_rate).
    #   2. State machine drift: if active_liq in our tick map is lower than the
    #      on-chain value (e.g., due to large positions not in the CSV window),
    #      segment volumes are underestimated and scale >> 1.
    #
    # For JIT attribution, the JIT position is always correctly tracked (it was minted
    # in the same block). Only passive/unknown liquidity is underestimated. So:
    #   true_total_liq ≈ our_total_liq * scale
    #   jit_fraction   = jit_liq / (our_total_liq * scale)  ← scale-corrected denominator
    #
    # This correctly handles both the normal case (scale ≈ 1.003) and the drift
    # case (scale >> 1) without any special-casing.
    scale = volume_usd / total_seg_vol if total_seg_vol > 0 else 1.0

    if segs:
        jit_liq_weighted = sum(
            s["jit_liquidity"] * s["segment_volume_usd"] for s in segs
        )
        total_liq_weighted = sum(
            s["total_liquidity"] * s["segment_volume_usd"] for s in segs
        )
        if total_seg_vol > 0:
            jit_liq_weighted /= total_seg_vol
            total_liq_weighted /= total_seg_vol
        # Corrected denominator: scale-adjusted total liquidity
        corrected_total_liq = total_liq_weighted * scale
        jit_fraction = (
            jit_liq_weighted / corrected_total_liq if corrected_total_liq > 0 else 0.0
        )
        fees_to_jit = total_fees * jit_fraction
        fees_to_passive = total_fees - fees_to_jit
        # Passive liq estimate: scale corrects for untracked positions
        passive_liq_weighted = corrected_total_liq - jit_liq_weighted

        # Propagate scale to segment records so segment fees sum to swap fees.
        # Segment dicts are shared-reference with segment_records, so this updates both.
        if scale != 1.0:
            for seg in segs:
                seg["segment_volume_usd"] *= scale
                seg["fees_total"] *= scale
                seg["fees_to_jit"] *= scale
                seg["fees_to_passive"] *= scale
    else:
        # No tick data available — fall back to start-state liquidity
        total_liq = reported_liq
        fees_to_jit = total_fees * (jit_liq_at_start / total_liq) if total_liq else 0
        fees_to_passive = total_fees - fees_to_jit
        jit_liq_weighted = float(jit_liq_at_start)
        passive_liq_weighted = float(total_liq - jit_liq_at_start)
        jit_fraction = jit_liq_at_start / total_liq if total_liq else 0.0

    # Audited fee path. This does not assert realized LP fee revenue.
    # For unsupported swaps retain the previous modeled figures *only* with
    # an explicit unvalidated status, preventing silent scientific claims.
    legacy_fees_to_jit_usd = fees_to_jit
    legacy_total_fees_usd = total_fees
    audited_fee = None
    fee_status = 'not_jit'
    if jit is not None:
        try:
            input_is_0 = int(row.get('amount0') or 0) > 0
            audited_fee = one_range_fee(
                start_sqrt=int(initial_sqrt), end_sqrt=int(final_sqrt),
                start_tick=int(initial_tick), end_tick=int(final_tick),
                amount0_raw=int(row.get('amount0') or 0),
                amount1_raw=int(row.get('amount1') or 0),
                active_liquidity=int(active_liq_start),
                reported_end_liquidity=int(reported_liq),
                jit_liquidity=int(jit.jit_liquidity),
                jit_lower=int(jit.tick_lower), jit_upper=int(jit.tick_upper),
                spacing=int(cfg.tick_spacing), fee_pips=int(cfg.fee_millionths),
                input_price_usd=p0 if input_is_0 else p1,
                input_decimals=dec0 if input_is_0 else dec1,
            )
            fee_status = audited_fee.status
            fees_to_jit = audited_fee.jit_fee_usd
            total_fees = audited_fee.total_fee_usd
            fees_to_passive = audited_fee.passive_fee_usd
            jit_fraction = (jit.jit_liquidity / active_liq_start)
            passive_liq_weighted = active_liq_start - jit.jit_liquidity
            jit_liq_weighted = jit.jit_liquidity
        except (UnsupportedFeeCase, ValueError, TypeError) as ex:
            fee_status = f'legacy_unvalidated:{ex}'

    # ── Tick boundary prices ───────────────────────────────────────────────
    initial_tick_price = sqrt_x96_to_price(tick_to_sqrt_x96(initial_tick), dec0, dec1)
    final_tick_price = sqrt_x96_to_price(tick_to_sqrt_x96(final_tick), dec0, dec1)

    # ── JIT position USD value ─────────────────────────────────────────────
    jit_liq_usd = (
        position_value_usd(
            jit.tick_lower,
            jit.tick_upper,
            jit.jit_liquidity,
            initial_sqrt,
            initial_tick,
            dec0,
            dec1,
            p0,
            p1,
        )
        if jit
        else None
    )

    # ── Counterfactual: swap without JIT liquidity ─────────────────────────
    if jit:
        # Derive net input from total_seg_vol so it is consistent with the
        # same estimated liquidity used in the segment walk.  Using
        # a1*(1-fee_rate) can underestimate the true net when our state
        # machine overestimates pool liquidity (scale < 1/(1-fee_rate)),
        # causing the counterfactual to undershoot and show less impact than
        # the actual swap — the opposite of the correct direction.
        if total_seg_vol > 0:
            if direction_up and p1 > 0:
                cfact_net_input = int(total_seg_vol * 10**dec1 / p1)
            elif not direction_up and p0 > 0:
                cfact_net_input = int(total_seg_vol * 10**dec0 / p0)
            else:
                cfact_net_input = (
                    int(a1_raw * (1 - fee_rate))
                    if direction_up
                    else int(a0_raw * (1 - fee_rate))
                )
        else:
            cfact_net_input = (
                int(a1_raw * (1 - fee_rate))
                if direction_up
                else int(a0_raw * (1 - fee_rate))
            )

        no_jit_sqrt, no_jit_segs = _simulate_without_jit(
            state=state,
            initial_sqrt=initial_sqrt,
            initial_tick=initial_tick,
            initial_active_liq=active_liq_start,
            direction_up=direction_up,
            net_input=cfact_net_input,
            jit=jit,
            tx_hash=row["transaction_hash"],
            dec0=dec0,
            dec1=dec1,
            p0=p0,
            p1=p1,
            fee_rate=fee_rate,
        )
        segment_records.extend(no_jit_segs)
        if no_jit_sqrt and no_jit_sqrt > 0:
            no_jit_price = sqrt_x96_to_price(no_jit_sqrt, dec0, dec1)
            no_jit_tick = math.floor(2 * math.log(no_jit_sqrt / Q96) / math.log(1.0001))
            no_jit_impact = (
                (no_jit_price - initial_price) / initial_price * 100.0
                if initial_price and no_jit_price
                else None
            )
        else:
            no_jit_price = no_jit_tick = no_jit_impact = None
        no_jit_sqrt_str = str(no_jit_sqrt) if no_jit_sqrt else None

        tick_span_k = abs((no_jit_tick or initial_tick) - initial_tick) // cfg.tick_spacing
        comb_ts_mult = 1  # Native tick grid: no actual coarsening implemented
        comb_tick_spacing = cfg.tick_spacing * comb_ts_mult

        opt_args = dict(
            state=state,
            initial_sqrt=initial_sqrt,
            initial_tick=initial_tick,
            active_liq_start=active_liq_start,
            jit=jit,
            cfg=cfg,
            p0=p0,
            p1=p1,
            direction_up=direction_up,
            amount_in_raw=a1_raw if direction_up else a0_raw,
            no_jit_final_tick=no_jit_tick or initial_tick,
            budget=jit_liq_usd or 0.0
        )
        
        settings = context.options if context is not None else EnrichmentOptions(
            combinatorial_repetitions=1
        )
        if context is not None and settings.capture_inputs:
            payload = {k: v for k, v in opt_args.items() if k not in ("state", "jit", "cfg")}
            payload["state"] = {"tick": state.tick, "sqrt_x96": state.sqrt_x96,
                                "active_liq": state.active_liq, "tick_deltas": dict(state.tick_deltas)}
            payload["jit"] = asdict(jit)
            context.inputs.append({"swap_id": f"{row['transaction_hash']}:{int(row['log_index'])}",
                "payload": json.dumps({"args": payload, "row": {k: row[k] for k in ("transaction_hash", "log_index", "block_number")},
                    "fees_to_jit": fees_to_jit, "fees_to_passive": fees_to_passive, "jit_fraction": jit_fraction})})
        observed, observed_score, kh, opt = _run_experiments(
            opt_args, row, settings, context, fees_to_jit, fees_to_passive, jit_fraction)

    else:
        no_jit_sqrt_str = no_jit_price = no_jit_tick = no_jit_impact = None
        opt = None
        kh = None
        observed_score = None
        
    rec = _empty_swap_record()
    rec.update(
        {
            "swap_id": f"{row['transaction_hash']}:{int(row['log_index'])}",
            "block_number": int(row["block_number"]),
            "timestamp": row.get("timestamp"),
            "transaction_hash": row["transaction_hash"],
            "transaction_index": int(row["transaction_index"]),
            "log_index": int(row["log_index"]),
            "sender_address": row.get("sender_address"),
            "recipient_address": row.get("recipient_address"),
            "txFrom": row.get("txFrom"),
            "amount0": a0,
            "amount1": a1,
            "token0_price_usd": p0,
            "token1_price_usd": p1,
            "volume_usd": volume_usd,
            "initial_sqrt_x96": str(initial_sqrt) if initial_sqrt else None,
            "final_sqrt_x96": str(final_sqrt) if final_sqrt else None,
            "initial_price": initial_price,
            "final_price": final_price,
            "price_impact_pct": price_impact,
            "initial_tick": initial_tick,
            "final_tick": final_tick,
            "ticks_crossed": len(segs),
            "direction": direction,
            "active_liq_start": active_liq_start,
            "active_liq_end": reported_liq,
            "jit_liquidity_weighted": jit_liq_weighted,
            "passive_liquidity_weighted": passive_liq_weighted,
            "jit_fraction_weighted": jit_fraction,
            "is_jit": jit is not None,
            "jit_type": jit.jit_type if jit else None,
            "total_fees_usd": total_fees,
            "fees_to_jit_usd": fees_to_jit,
            "fees_to_passive_usd": fees_to_passive,
            "fee_model_version": "integer_one_range_v1" if audited_fee else "legacy_unvalidated" if jit else None,
            "fee_model_status": fee_status,
            "legacy_fees_to_jit_usd": legacy_fees_to_jit_usd if jit else None,
            "legacy_total_fees_usd": legacy_total_fees_usd if jit else None,
            "validated_fee_input_raw": str(audited_fee.fee_input_raw) if audited_fee else None,
            "validated_fee_jit_raw": str(audited_fee.jit_fee_raw) if audited_fee else None,
            "validated_fee_input_token": "token0" if a0_raw > 0 else "token1" if a1_raw > 0 else None,
            "fee_protocol_assumption": "zero_protocol_fee_RESEARCH_ASSUMPTION" if audited_fee else None,
            "jit_mint_tx": jit.mint_tx if jit else None,
            "jit_burn_tx": jit.burn_tx if jit else None,
            "jit_owner": jit.owner if jit else None,
            "jit_tick_lower": jit.tick_lower if jit else None,
            "jit_tick_upper": jit.tick_upper if jit else None,
            "jit_liquidity_usd": jit_liq_usd,
            "jit_liquidity_raw": str(jit.jit_liquidity) if jit else None,
            "burn_liquidity_raw": str(jit.burn_liquidity) if jit else None,
            "initial_tick_price": initial_tick_price,
            "final_tick_price": final_tick_price,
            "no_jit_final_sqrt_x96": no_jit_sqrt_str,
            "no_jit_final_tick": no_jit_tick,
            "no_jit_final_price": no_jit_price,
            "no_jit_price_impact_pct": no_jit_impact,
            "optimal_tick_lower": opt["optimal_tick_lower"] if opt else None,
            "optimal_tick_upper": opt["optimal_tick_upper"] if opt else None,
            "optimal_jit_liquidity": opt["optimal_jit_liquidity"] if opt else None,
            "optimal_utility_usd": opt["optimal_utility_usd"] if opt else None,
            "actual_utility_usd": observed_score,
            **{
                f"{prefix}_{key}": data.get(key) if data else None
                for prefix, data in (
                    ("observed", observed if jit else None),
                    ("comb", opt.get("utility_components") if opt else None),
                    ("kh", kh.get("utility_components") if kh else None),
                )
                for key in (
                    "initial_value_usd", "final_value_usd", "inventory_pnl_usd", "fees_usd",
                    "initial_token0_amount", "initial_token1_amount",
                    "final_token0_amount", "final_token1_amount",
                    "simulation_final_sqrtPriceX96", "simulation_final_tick",
                    "simulation_amount_in_raw", "simulation_amount_out_raw",
                )
            },
            
            "kh_range-0_tick_lower": kh["kh_range-0_tick_lower"] if kh else None,
            "kh_range-0_tick_upper": kh["kh_range-0_tick_upper"] if kh else None,
            "kh_range-0_jit_liquidity": kh["kh_range-0_jit_liquidity"] if kh else None,

            "kh_range-1_tick_lower": kh["kh_range-1_tick_lower"] if kh else None,
            "kh_range-1_tick_upper": kh["kh_range-1_tick_upper"] if kh else None,
            "kh_range-1_jit_liquidity": kh["kh_range-1_jit_liquidity"] if kh else None,
            
            "kh_optimal_utility_usd": kh["kh_optimal_utility_usd"] if kh else None,
            "kh_actual_utility_usd": observed_score if kh else None,

            "comb_ts_mult": comb_ts_mult if jit else None,
            "comb_status": (opt.get("comb_status") if opt else ("failed" if jit else None)),
            "comb_candidate_count": opt.get("comb_candidate_count") if opt else None,
            "comb_elapsed_s": opt.get("comb_elapsed_s") if opt else None,
            "comb_timed_out": opt.get("comb_timed_out") if opt else None,
            "comb_truncated": opt.get("comb_truncated") if opt else None,
            "comb_time_limit_s": opt.get("comb_time_limit_s") if opt else None,
            "comb_selection_elapsed_s": opt.get("comb_selection_elapsed_s") if opt else None,
            "comb_selection_cpu_s": opt.get("comb_selection_cpu_s") if opt else None,
            "comb_total_elapsed_s": opt.get("comb_total_elapsed_s") if opt else None,
            "comb_total_cpu_s": opt.get("comb_total_cpu_s") if opt else None,
            "comb_selection_utility_usd": opt.get("comb_selection_utility_usd") if opt else None,
            "comb_selection_model": opt.get("comb_selection_model") if opt else None,
            "kh_selection_elapsed_s": kh.get("kh_selection_elapsed_s") if kh else None,
            "kh_selection_cpu_s": kh.get("kh_selection_cpu_s") if kh else None,
            "kh_total_elapsed_s": kh.get("kh_total_elapsed_s") if kh else None,
            "kh_total_cpu_s": kh.get("kh_total_cpu_s") if kh else None,
            "kh_selection_utility_analytical_usd": kh.get("kh_selection_utility_analytical_usd") if kh else None,
            "kh_selection_score_status": kh.get("kh_selection_score_status") if kh else None,
            "kh_selection_model": kh.get("kh_selection_model") if kh else None,
            "kh_candidate_pairs": kh.get("kh_candidate_pairs") if kh else None,
        }
    )
    swap_records.append(rec)

    # Advance pool state (ground-truth liq from the on-chain report)
    state.apply_swap(final_tick, final_sqrt, reported_liq)


def _walk_segments(
    state: PoolState,
    initial_sqrt: int,
    final_sqrt: int,
    initial_tick: int,
    final_tick: int,
    direction_up: bool,
    jit: JITSandwich | None,
    cfg: PoolConfig,
    fee_rate: float,
    p0: float,
    p1: float,
    tx_hash: str,
    segment_records: list[dict],
) -> list[dict]:
    """
    Walk tick segments for a swap and emit one segment record per crossed tick range.
    Returns the list of segment dicts so the caller can aggregate fees.
    """
    if initial_sqrt == 0 or final_sqrt == 0 or initial_sqrt == final_sqrt:
        return []

    # V3 crossing convention: upward crosses (initial_tick, final_tick],
    # downward crosses (final_tick, initial_tick]. The latter includes a
    # possible zero-distance crossing at the starting price boundary.
    if direction_up:
        ticks = state._sorted_ticks.irange(initial_tick + 1, final_tick)
    else:
        ticks = state._sorted_ticks.irange(final_tick + 1, initial_tick, reverse=True)
    # Initialized boundaries and the actual endpoint are distinct events.
    # Clamp only for tick_to_sqrt_x96's float rounding at exact endpoints.
    lo, hi = sorted((initial_sqrt, final_sqrt))
    endpoints = [(max(lo, min(hi, tick_to_sqrt_x96(t))), t, True) for t in ticks]
    endpoints.append((final_sqrt, final_tick, False))

    dec0, dec1 = cfg.token0_decimals, cfg.token1_decimals

    current_sqrt = initial_sqrt
    current_tick = initial_tick
    active_liq = state.active_liq
    seg_index = 0
    result: list[dict] = []

    for boundary_sqrt, boundary_tick, crosses in endpoints:
        if boundary_sqrt == current_sqrt:
            if crosses:
                if direction_up:
                    state.cross_tick_up(boundary_tick)
                else:
                    state.cross_tick_down(boundary_tick)
                active_liq = state.active_liq
                current_tick = boundary_tick if direction_up else boundary_tick - 1
            continue

        # Amount produced by the V3 formula for this segment.
        # segment_amounts returns (amount0, amount1) where the INPUT token is positive.
        amt0, amt1 = segment_amounts(
            current_sqrt, boundary_sqrt, active_liq, direction_up
        )

        # Volume = input token only (fee is charged on input; don't double-count both legs)
        if direction_up:
            seg_vol = (amt1 / 10**dec1) * p1  # token1 is input when going up
        else:
            seg_vol = (amt0 / 10**dec0) * p0  # token0 is input when going down

        # JIT liquidity active in this segment
        jit_liq = 0
        if jit and jit.tick_lower <= current_tick < jit.tick_upper:
            jit_liq = jit.jit_liquidity
        passive_liq = max(0, active_liq - jit_liq)

        seg_fees = seg_vol * fee_rate
        jit_fees = seg_fees * (jit_liq / active_liq) if active_liq > 0 else 0.0
        passive_fees = seg_fees - jit_fees

        seg = {
            "transaction_hash": tx_hash,
            "segment_index": seg_index,
            "tick_start": current_tick,
            "tick_end": boundary_tick,
            "sqrt_price_start": str(current_sqrt),
            "sqrt_price_end": str(boundary_sqrt),
            "price_start_usd": sqrt_x96_to_price(current_sqrt, dec0, dec1),
            "price_end_usd": sqrt_x96_to_price(boundary_sqrt, dec0, dec1),
            "total_liquidity": active_liq,
            "jit_liquidity": jit_liq,
            "passive_liquidity": passive_liq,
            "segment_volume_usd": seg_vol,
            "fees_total": seg_fees,
            "fees_to_jit": jit_fees,
            "fees_to_passive": passive_fees,
            "is_counterfactual": False,
        }
        result.append(seg)
        segment_records.append(seg)

        # An intra-tick endpoint changes price, not active liquidity.
        if crosses:
            if direction_up:
                state.cross_tick_up(boundary_tick)
            else:
                state.cross_tick_down(boundary_tick)
            active_liq = state.active_liq
        current_sqrt = boundary_sqrt
        current_tick = (boundary_tick if direction_up else boundary_tick - 1) if crosses else final_tick
        seg_index += 1

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Counterfactual simulation (no JIT liquidity)
# ──────────────────────────────────────────────────────────────────────────────


def _jit_adjusted_delta(boundary_tick: int, state: PoolState, jit: JITSandwich) -> int:
    """
    Return the effective tick delta for a passive-only pool (JIT contribution removed).
    JIT mint added +jit_liq at tick_lower and -jit_liq at tick_upper.
    """
    base = state.tick_deltas.get(boundary_tick, 0)
    if boundary_tick == jit.tick_lower:
        return base - jit.jit_liquidity
    if boundary_tick == jit.tick_upper:
        return base + jit.jit_liquidity
    return base


def _simulate_without_jit(
    state: PoolState,
    initial_sqrt: int,
    initial_tick: int,
    initial_active_liq: int,
    direction_up: bool,
    net_input: int,
    jit: JITSandwich,
    tx_hash: str,
    dec0: int,
    dec1: int,
    p0: float,
    p1: float,
    fee_rate: float,
) -> tuple[int, list[dict]]:
    """
    Read-only simulation of the swap with JIT liquidity removed.

    Returns (counterfactual_final_sqrtPriceX96, segment_records).

    initial_active_liq must be the pre-walk active liquidity (before _walk_segments
    called state.cross_tick_up/down), because the walk mutates state.active_liq.

    net_input is the estimated net (post-fee) amount in raw token units,
    derived from total_seg_vol so it is consistent with the segment walk's
    estimated liquidity.
    """
    if initial_sqrt == 0:
        return 0, []

    remaining = net_input
    if remaining <= 0:
        return initial_sqrt, []

    # Starting passive liquidity: remove JIT from initial_active_liq if in range.
    # initial_active_liq is the pre-walk state (before tick crossings mutated state.active_liq).
    if jit.tick_lower <= initial_tick < jit.tick_upper:
        current_liq = max(0, initial_active_liq - jit.jit_liquidity)
    else:
        current_liq = initial_active_liq

    current_sqrt = initial_sqrt
    current_tick = initial_tick
    dec_in = dec1 if direction_up else dec0
    p_in = p1 if direction_up else p0

    # Collect all initialized boundaries in the travel direction (no distance cap —
    # the simulation stops when remaining input is exhausted or L hits zero).
    if direction_up:
        boundaries = list(state._sorted_ticks.irange(initial_tick + 1, 887272))
    else:
        boundaries = list(
            state._sorted_ticks.irange(-887272, initial_tick - 1, reverse=True)
        )

    last_sqrt = current_sqrt
    seg_index = 0
    segs: list[dict] = []

    def _make_seg(end_sqrt: int, end_tick: int, consumed_raw: int) -> dict:
        consumed_usd = (consumed_raw / 10**dec_in) * p_in
        return {
            "transaction_hash": tx_hash,
            "segment_index": seg_index,
            "tick_start": current_tick,
            "tick_end": end_tick,
            "sqrt_price_start": str(current_sqrt),
            "sqrt_price_end": str(end_sqrt),
            "price_start_usd": sqrt_x96_to_price(current_sqrt, dec0, dec1),
            "price_end_usd": sqrt_x96_to_price(end_sqrt, dec0, dec1),
            "total_liquidity": current_liq,
            "jit_liquidity": 0,
            "passive_liquidity": current_liq,
            "segment_volume_usd": consumed_usd,
            "fees_total": consumed_usd * fee_rate,
            "fees_to_jit": 0.0,
            "fees_to_passive": consumed_usd * fee_rate,
            "is_counterfactual": True,
        }

    for boundary_tick in boundaries:
        boundary_sqrt = tick_to_sqrt_x96(boundary_tick)
        if boundary_sqrt == 0:
            continue

        if current_liq == 0:
            # No passive depth — advance without consuming input; no segment emitted.
            current_sqrt = boundary_sqrt
            last_sqrt = current_sqrt
            current_tick = boundary_tick
            delta = _jit_adjusted_delta(boundary_tick, state, jit)
            current_liq = current_liq + delta if direction_up else current_liq - delta
            current_liq = max(0, current_liq)
            continue

        if direction_up:
            seg_capacity = current_liq * (boundary_sqrt - current_sqrt) // Q96
            if remaining <= seg_capacity:
                new_sqrt = current_sqrt + remaining * Q96 // current_liq
                new_tick = math.floor(2 * math.log(new_sqrt / Q96) / math.log(1.0001))
                segs.append(_make_seg(new_sqrt, new_tick, remaining))
                return new_sqrt, segs
            segs.append(_make_seg(boundary_sqrt, boundary_tick, seg_capacity))
            seg_index += 1
            remaining -= seg_capacity
            current_sqrt = boundary_sqrt
            last_sqrt = current_sqrt
            current_tick = boundary_tick
            current_liq += _jit_adjusted_delta(boundary_tick, state, jit)
        else:
            if boundary_sqrt >= current_sqrt:
                continue
            seg_capacity = (
                current_liq
                * (current_sqrt - boundary_sqrt)
                * Q96
                // (boundary_sqrt * current_sqrt)
            )
            if remaining <= seg_capacity:
                numerator = current_liq * Q96 * current_sqrt
                denominator = remaining * current_sqrt + current_liq * Q96
                new_sqrt = numerator // denominator
                new_tick = math.floor(2 * math.log(new_sqrt / Q96) / math.log(1.0001))
                segs.append(_make_seg(new_sqrt, new_tick, remaining))
                return new_sqrt, segs
            segs.append(_make_seg(boundary_sqrt, boundary_tick, seg_capacity))
            seg_index += 1
            remaining -= seg_capacity
            current_sqrt = boundary_sqrt
            last_sqrt = current_sqrt
            current_tick = boundary_tick
            current_liq -= _jit_adjusted_delta(boundary_tick, state, jit)

        current_liq = max(0, current_liq)

    # Input exhausted beyond all tracked boundaries; return the furthest sqrt reached.
    return last_sqrt, segs


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────


def enrich_pool(
    df: pl.DataFrame, cfg: PoolConfig, *, context: _RunContext | None = None
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Process all events for one pool.

    Returns:
        swaps_df       — one row per swap
        segments_df    — one row per tick segment per swap
        jit_df         — one row per JIT sandwich
    """
    state = PoolState()
    swap_records: list[dict] = []
    segment_records: list[dict] = []
    jit_records: list[dict] = []

    # Group by block, maintain order
    all_rows = df.to_dicts()

    blocks: dict[int, list[dict]] = {}
    for row in all_rows:
        bn = int(row["block_number"])
        blocks.setdefault(bn, []).append(row)

    for bn in tqdm(sorted(blocks.keys()), desc=cfg.pool_id, unit="block"):
        _process_block(
            rows=blocks[bn],
            state=state,
            cfg=cfg,
            swap_records=swap_records,
            segment_records=segment_records,
            jit_records=jit_records,
            context=context,
        )

    return (
        pl.from_dicts(swap_records, infer_schema_length=None)
        if swap_records
        else pl.DataFrame(),
        pl.from_dicts(segment_records, infer_schema_length=None)
        if segment_records
        else pl.DataFrame(),
        pl.from_dicts(jit_records, infer_schema_length=None)
        if jit_records
        else pl.DataFrame(),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _parse_integer_exact(value) -> int | None:
    """Parse integer event fields without binary64 rounding.

    The loader supplies liquidity as text. Reject unsafe floating-point
    liquidity rather than silently changing an on-chain uint128 value.
    """
    from decimal import Decimal, InvalidOperation
    if value is None or value == "":
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer() or abs(value) > 2**53:
            raise ValueError("Unsafe floating-point event integer; load as string")
        return int(value)
    try:
        n = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid event integer {value!r}") from exc
    if not n.is_finite() or n != n.to_integral_value():
        raise ValueError(f"Non-integral event integer {value!r}")
    return int(n)

def _int(v) -> int | None:
    return _parse_integer_exact(v)

def _int_liq(v) -> int:
    return _parse_integer_exact(v) or 0



def _run_experiments(opt_args, row, settings, context, fees_to_jit, fees_to_passive, jit_fraction):
    cfg, jit = opt_args["cfg"], opt_args["jit"]
    jit_liq_usd = opt_args["budget"]
    comb_tick_spacing = cfg.tick_spacing
    observed = evaluate_observed_jit(**opt_args) if settings.run_observed else {}
    observed_score = observed.get("utility_usd")
    if context is not None and settings.run_observed:
        context.observed.append({
            "transaction_hash": row["transaction_hash"],
            "swap_id": f"{row['transaction_hash']}:{int(row['log_index'])}",
            "block_number": int(row["block_number"]),
            "jit_type": jit.jit_type, "jit_owner": jit.owner,
            "jit_mint_tx": jit.mint_tx, "jit_burn_tx": jit.burn_tx,
            "fees_to_jit_attributed_usd": fees_to_jit,
            "fees_to_passive_attributed_usd": fees_to_passive,
            "jit_fraction_weighted": jit_fraction,
            "tick_lower": jit.tick_lower, "tick_upper": jit.tick_upper,
            "tick_width": (jit.tick_upper - jit.tick_lower) // cfg.tick_spacing,
            "liquidity_raw": str(jit.jit_liquidity),
            "jit_liquidity_raw": str(jit.jit_liquidity),
            "burn_liquidity_raw": str(jit.burn_liquidity),
            "budget_usd": jit_liq_usd,
            **observed,
        })

    kh = None
    if settings.run_analytical:
        for psi in settings.analytical_psis:
            config_id = f"analytical:psi={psi!r}"
            analytical_trials = []
            for run_index in range(1, settings.analytical_repetitions + 1):
                result = run_analytical_optimizer(**opt_args, psi=psi)
                unsupported = bool(result and result.get("status") == "unsupported")
                reason = result.get("reason") if unsupported else None
                if unsupported:
                    result = None
                if kh is None and psi == 1.0:
                    kh = result  # legacy return path, independent of run-level datasets
                ranges = result.get("kh_ranges", []) if result else []
                trial = {
                    "transaction_hash": row["transaction_hash"],
                    "swap_id": f"{row['transaction_hash']}:{int(row['log_index'])}",
                    "block_number": int(row["block_number"]),
                    "config_id": config_id, "psi": psi, "run_index": run_index,
                    "status": "unsupported" if unsupported else ("completed" if result else "failed"),
                    "reason": reason,
                    "selection_model": result.get("kh_selection_model") if result else None,
                    "budget_usd": jit_liq_usd,
                    "range_count": len(ranges) if result else None,
                    "tick_width_total": sum((rg["tick_upper"]-rg["tick_lower"]) // cfg.tick_spacing for rg in ranges) if result else None,
                    "ranges": ranges if result else None,
                    "analytical_metadata": json.dumps(result.get("kh_metadata", {})) if result else None,
                    "budget_model": result.get("kh_metadata", {}).get("budget_model") if result else None,
                    "model_budget_used_usd": result.get("kh_metadata", {}).get("model_budget_used_usd") if result else None,
                    "real_budget_used_usd": result.get("kh_metadata", {}).get("real_budget_used_usd") if result else None,
                    "real_budget_exceeded": result.get("kh_metadata", {}).get("real_budget_exceeded") if result else None,
                    "analytical_selection_utility_usd": result.get("kh_selection_utility_analytical_usd") if result else None,
                    "jit_liquidity_raw": str(jit.jit_liquidity),
                    "burn_liquidity_raw": str(jit.burn_liquidity),
                    "utility_usd": result.get("kh_optimal_utility_usd") if result else None,
                    "selection_elapsed_s": result.get("kh_selection_elapsed_s") if result else None,
                    "selection_cpu_s": result.get("kh_selection_cpu_s") if result else None,
                    "total_elapsed_s": result.get("kh_total_elapsed_s") if result else None,
                    "total_cpu_s": result.get("kh_total_cpu_s") if result else None,
                    "candidate_pairs": result.get("kh_candidate_pairs") if result else None,
                    **(result.get("utility_components", {}) if result else {}),
                }
                analytical_trials.append(trial)
                if context is not None:
                    context.analytical.append(trial)
            if context is not None:
                context.summary.append(_summarize_trials(analytical_trials, "analytical"))

    opt = None
    if settings.run_combinatorial:
        for deadline in settings.combinatorial_deadlines:
            config_id = f"combinatorial:deadline={deadline!r}:spacing={comb_tick_spacing}:cap={not settings.deadline_only}"
            trial_rows = []
            for run_index in range(1, settings.combinatorial_repetitions + 1):
                result = run_simulation_optimizer(
                    **opt_args, time_constrain=deadline,
                    comb_tick_spacing=comb_tick_spacing,
                    deadline_only=settings.deadline_only,
                )
                if opt is None:
                    opt = result  # legacy return path
                trial = {
                    "transaction_hash": row["transaction_hash"],
                    "swap_id": f"{row['transaction_hash']}:{int(row['log_index'])}",
                    "block_number": int(row["block_number"]),
                    "config_id": config_id, "run_index": run_index,
                    "record_type": "final", "deadline_s": deadline,
                    "budget_usd": jit_liq_usd,
                    "jit_liquidity_raw": str(jit.jit_liquidity),
                    "burn_liquidity_raw": str(jit.burn_liquidity),
                    "status": result.get("comb_status", "failed") if result else "failed",
                    "utility_usd": result.get("optimal_utility_usd") if result else None,
                    "tick_lower": result.get("optimal_tick_lower") if result else None,
                    "tick_upper": result.get("optimal_tick_upper") if result else None,
                    "tick_width": (result["optimal_tick_upper"] - result["optimal_tick_lower"]) // cfg.tick_spacing
                                  if result and result.get("optimal_tick_lower") is not None and result.get("optimal_tick_upper") is not None else None,
                    "liquidity_raw": result.get("optimal_jit_liquidity") if result else None,
                    "candidate_count": result.get("comb_candidate_count") if result else None,
                    "search_space_size": result.get("comb_search_space_size") if result else None,
                    "selection_elapsed_s": result.get("comb_selection_elapsed_s") if result else None,
                "selection_cpu_s": result.get("comb_selection_cpu_s") if result else None,
                    "total_elapsed_s": result.get("comb_total_elapsed_s") if result else None,
                "total_cpu_s": result.get("comb_total_cpu_s") if result else None,
                    "elapsed_s": result.get("comb_elapsed_s") if result else None,
                    "timed_out": result.get("comb_timed_out") if result else None,
                    "truncated": result.get("comb_truncated") if result else None,
                    **(result.get("utility_components", {}) if result else {}),
                }
                trial_rows.append(trial)
                if context is not None:
                    # Store history in the same dataset. Improvements and the terminal
                    # snapshot have identical run/config identifiers.
                    for point in (result or {}).get("comb_search_history", []):
                        if point.get("candidate_count", 0) == 0:
                            continue  # implicit no-participation baseline
                        history_row = {
                            "transaction_hash": row["transaction_hash"],
                            "swap_id": trial["swap_id"],
                            "block_number": trial["block_number"],
                            "config_id": config_id, "run_index": run_index,
                            "record_type": "improvement", "deadline_s": deadline,
                            "budget_usd": jit_liq_usd,
                            "elapsed_s": point.get("elapsed_s"),
                            "candidate_count": point.get("candidate_count"),
                            "utility_usd": point.get("best_utility_usd"),
                            "tick_lower": point.get("tick_lower"),
                            "tick_upper": point.get("tick_upper"),
                            "tick_width": ((point["tick_upper"]-point["tick_lower"]) // cfg.tick_spacing
                                           if point.get("tick_lower") is not None and point.get("tick_upper") is not None else None),
                        }
                        context.combinatorial.append(history_row)
                    context.combinatorial.append(trial)
            if context is not None:
                context.summary.append(_summarize_trials(trial_rows, "combinatorial"))
    return observed, observed_score, kh, opt

def experiments_from_inputs(inputs, cfg, options):
    context = _RunContext(options)
    for record in inputs.iter_rows(named=True):
        payload = json.loads(record["payload"])
        args = payload["args"]
        raw = args["state"]
        state = PoolState(tick=raw["tick"], sqrt_x96=raw["sqrt_x96"], active_liq=raw["active_liq"])
        for tick, delta in raw["tick_deltas"].items():
            state._add_delta(int(tick), delta)
        args.update(state=state, jit=JITSandwich(**args["jit"]), cfg=cfg)
        _run_experiments(args, payload["row"], options, context, payload["fees_to_jit"], payload["fees_to_passive"], payload["jit_fraction"])
    return context

def enrich_pool_datasets(
    df: pl.DataFrame, cfg: PoolConfig, options: EnrichmentOptions | None = None
) -> EnrichmentOutput:
    """Run once through on-chain events, persist strategy-specific experimental rows."""
    context = _RunContext(options or EnrichmentOptions())
    swaps, segments, sandwiches = enrich_pool(df, cfg, context=context)
    observed_cols = {"jit_type", "jit_mint_tx", "jit_burn_tx", "jit_owner",
        "jit_tick_lower", "jit_tick_upper", "jit_liquidity_usd",
        "jit_liquidity_raw", "burn_liquidity_raw",
        "fees_to_jit_usd", "fees_to_passive_usd", "jit_fraction_weighted"}
    optimization_cols = {"actual_utility_usd"}
    optimization_cols.update(c for c in swaps.columns if c.startswith(("observed_", "comb_", "kh_")))
    optimization_cols.update(c for c in swaps.columns if c.startswith(("optimal_", "kh_", "comb_")))
    shared = swaps.drop([c for c in swaps.columns if c in observed_cols or c in optimization_cols])
    return EnrichmentOutput(shared=shared, observed_jit=_frame(context.observed),
        analytical=_analytical_frame(context.analytical), combinatorial=_frame(context.combinatorial),
        segments=segments, sandwiches=sandwiches, summary=_frame(context.summary), inputs=_frame(context.inputs))


def run_search_history(inputs, cfg, method, psi, repetitions, max_deadline):
    """Run once to the maximum deadline, then value every saved allocation."""
    history_rows = []
    run_rows = []
    for record in inputs.iter_rows(named=True):
        payload = json.loads(record["payload"])
        args = payload["args"]
        for run_index in range(1, repetitions + 1):
            state_data = args["state"]
            state = PoolState(
                tick=state_data["tick"],
                sqrt_x96=state_data["sqrt_x96"],
                active_liq=state_data["active_liq"],
            )
            for tick, delta in state_data["tick_deltas"].items():
                state._add_delta(int(tick), delta)
            utility, _ = _build_jit_objects(
                state,
                JITSandwich(**args["jit"]),
                cfg,
                args["amount_in_raw"],
                args["direction_up"],
                args["p0"],
                args["p1"],
                args["active_liq_start"],
            )
            result = utility.optimize_with_history(
                args["budget"],
                max_deadline,
                method=method,
                psi=psi,
            )
            # Search has returned: these simulations do not affect elapsed_s.
            scores = {}
            for improvement_index, improvement in enumerate(result["history"]):
                allocation = improvement["allocation"]
                key = json.dumps(allocation, sort_keys=True)
                if key not in scores:
                    positions = [
                        Position(p["liquidity"], p["lower_tick"], p["upper_tick"])
                        for p in allocation
                    ]
                    scores[key] = (
                        utility.positions_utility_components(positions, psi=psi)
                        if positions
                        else {
                            "utility_usd": 0.0,
                            "fees_usd": 0.0,
                            "inventory_pnl_usd": 0.0,
                        }
                    )
                score = scores[key]
                for field in ("utility_usd", "fees_usd", "inventory_pnl_usd"):
                    if not math.isfinite(float(score[field])):
                        raise ValueError(f"Invalid history {field}")
                history_rows.append(
                    {
                        "swap_id": record["swap_id"],
                        "method": method,
                        "psi": psi,
                        "run_index": run_index,
                        "improvement_index": improvement_index,
                        "elapsed_s": improvement["elapsed_s"],
                        "candidates_evaluated": improvement["candidates_evaluated"],
                        "search_space_size": improvement["search_space_size"],
                        "search_units_resolved": improvement["search_units_resolved"],
                        "search_space_unit": improvement["search_space_unit"],
                        "selection_score": improvement["selection_score"],
                        "allocation": json.dumps(allocation),
                        "utility_usd": float(score["utility_usd"]),
                        "fees_usd": float(score["fees_usd"]),
                        "inventory_pnl_usd": float(score["inventory_pnl_usd"]),
                    }
                )
            run_rows.append(
                {
                    "swap_id": record["swap_id"],
                    "method": method,
                    "psi": psi,
                    "run_index": run_index,
                    "max_deadline_s": max_deadline,
                    "candidates_evaluated": result["candidates_evaluated"],
                    "search_space_size": result["search_space_size"],
                    "search_units_resolved": result["search_units_resolved"],
                    "search_space_unit": result["search_space_unit"],
                    "status": result["status"],
                    "search_completed": result["search_completed"],
                    "optimality_certified": result["optimality_certified"],
                }
            )
    return _frame(history_rows), _frame(run_rows)
