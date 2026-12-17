"""
Bridge between the uniswap-jit-analysis PoolState and the JITUniswapOptimization
library.  Provides two public functions that build the cross-repo objects, run the
two optimizers, and score the actual on-chain JIT position via simulation.

Unit system note
----------------
The JITUniswapOptimization library uses human-unit sqrt prices
(sqrt_price_from_tick gives ~0.02 for USDC/WETH rather than the raw Q64.96 value).
Because of this, its liquidity unit ("lib L") is related to raw Uniswap L by:

    L_lib = L_raw / 10^((dec0 + dec1) / 2)

For USDC(6)/WETH(18): L_lib = L_raw / 1e12.
For WBTC(8)/USDC(6):  L_lib = L_raw / 1e7.

Amounts in input tokens follow the same logic:

    amount_in_lib = amount_in_raw / 10^dec_in

All conversions are done once in _build_jit_objects; the library sees internally
consistent numbers and the returned liquidity is converted back to raw Uniswap L
so that it is comparable to the on-chain jit_liquidity column.
"""

from __future__ import annotations

import os
import sys

# Make the JITUniswapOptimization library importable without installing it.
from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_JIT_REPO = Path(
    os.environ.get(
        "JIT_OPTIMIZATION_PATH",
        str(PROJECT_ROOT.parent / "JITUniswapOptimization"),
    )
).expanduser().resolve()

if not (_JIT_REPO / "optimization" / "utility.py").is_file():
    raise FileNotFoundError(
        f"JITUniswapOptimization não encontrado em: {_JIT_REPO}"
    )

if str(_JIT_REPO) not in sys.path:
    sys.path.insert(0, str(_JIT_REPO))

from uniswap_utils.state import State  # noqa: E402  (after sys.path mutation)
from uniswap_utils.swap import Swap  # noqa: E402
from uniswap_utils.position import Position
from optimization.utility import Utility  # noqa: E402

import math
import logging
import time
from decimal import Decimal, localcontext

_LOG = logging.getLogger(__name__)

from src.detector import JITSandwich
from src.config import PoolConfig
from src.state import PoolState

Q96 = 2**96

# Effective ranges cap for combinatorial. Candidate positions ≈ K_eff².
# K_eff = 50 → ~2,500 candidates. Tune to control speed vs accuracy tradeoff.
COMB_MAX_K = 50

# Swaps spanning more than this many tick-spacing ranges are skipped entirely
# (both optimizers). At K > MAX_OPT_K the simulate() cost per call dominates
# and the run becomes intractable.
MAX_OPT_K = 500


def _comb_ts_mult(K: int) -> int:
    """Multiplier that keeps effective K ≤ COMB_MAX_K. 1 = no coarsening."""
    return max(1, math.ceil(K / COMB_MAX_K))


# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────


def _sqrt_human(pool_state: PoolState, dec0: int, dec1: int) -> Decimal:
    """Convert Q64.96 sqrtPriceX96 without any binary64 intermediate."""
    with localcontext() as ctx:
        ctx.prec = 90
        return (Decimal(pool_state.sqrt_x96) / Decimal(Q96)) * (
            Decimal(10) ** (Decimal(dec0 - dec1) / Decimal(2))
        )


def _build_passive_dict(
    pool_state: PoolState, jit: JITSandwich, tick_spacing: int, active_liq_start: int
) -> dict[int, int]:
    """
    Reconstruct {lower_tick → passive_liquidity_in_range} in raw Uniswap L units.

    active_liq_start is the pool's active liquidity at the swap's initial tick,
    captured before the segment walk mutated pool_state.active_liq via tick
    crossings.  pool_state.active_liq at this point holds the *final*-tick value
    (post-walk), which anchors the profile to the wrong tick and, once the JIT is
    subtracted, can wrongly clamp the passive book to zero.  It includes the JIT
    position (minted before the swap), so we subtract it to get passive-only.
    """
    start_lower = (pool_state.tick // tick_spacing) * tick_spacing

    base_liq = active_liq_start
    if jit.tick_lower <= pool_state.tick < jit.tick_upper:
        base_liq = max(0, base_liq - jit.jit_liquidity)

    def _passive_delta(t: int) -> int:
        """Net tick delta with JIT's own contribution removed."""
        raw = pool_state.tick_deltas.get(t, 0)
        if t == jit.tick_lower:
            raw -= jit.jit_liquidity
        if t == jit.tick_upper:
            raw += jit.jit_liquidity
        return raw

    result: dict[int, int] = {start_lower: base_liq}

    # Walk upward: crossing tick t adds delta[t] to liquidity.
    liq = base_liq
    for t in sorted(t for t in pool_state.tick_deltas if t > start_lower):
        liq = max(0, liq + _passive_delta(t))
        result[t] = liq

    # Walk downward: uncrossing tick t subtracts delta[t].
    # result[t] is the range [t, t+ts) BEFORE uncrossing t (= liq from the
    # range above), and result[t-ts] is the range [t-ts, t) AFTER uncrossing.
    # Without the result[t] assignment, ranges between consecutive initialized
    # ticks that lie below start_lower would be missing from the dict.
    liq = base_liq
    for t in sorted((t for t in pool_state.tick_deltas if t <= start_lower), reverse=True):
        result[t] = liq
        liq = max(0, liq - _passive_delta(t))
        result[t - tick_spacing] = liq

    # The library simulator reads this profile with an exact per-tick lookup and
    # steps one tick_spacing at a time, so every tick multiple the swap can visit
    # needs its own entry. `result` only has entries at initialized ticks (where
    # liquidity changes); liquidity is constant from each initialized tick up to
    # the next. Densify by filling every tick_spacing multiple in each
    # constant-liquidity span with that span's value. Empty spans (liquidity 0)
    # are omitted so a swap that reaches a genuinely liquidity-less region still
    # stops there rather than reading a stale neighbouring value.
    dense: dict[int, int] = {}
    ticks = sorted(result)
    for i, t in enumerate(ticks):
        liq = result[t]
        if liq <= 0:
            continue
        next_t = ticks[i + 1] if i + 1 < len(ticks) else t + tick_spacing
        for cur in range(t, next_t, tick_spacing):
            dense[cur] = liq
    return dense


def _build_jit_objects(
    pool_state: PoolState,
    jit: JITSandwich,
    cfg: PoolConfig,
    amount_in_raw: float,
    direction_up: bool,
    p0: float,
    p1: float,
    active_liq_start: int,
) -> tuple[Utility, Decimal]:
    """
    Construct the cross-repo Swap + Utility objects with proper unit scaling.

    Returns (utility, liq_scale); observed JIT is evaluated separately.
    - liq_scale = 10^((dec0+dec1)/2) converts library L back to raw Uniswap L
    """
    dec0, dec1 = cfg.token0_decimals, cfg.token1_decimals

    # Scale factor between raw Uniswap L and library L (see module docstring).
    liq_scale = Decimal(10) ** (Decimal(dec0 + dec1) / Decimal(2))

    # Build passive dict in raw units, then convert to library units.
    passive_dict_raw = _build_passive_dict(
        pool_state, jit, cfg.tick_spacing, active_liq_start
    )
    passive_dict_lib = {k: Decimal(v) / liq_scale for k, v in passive_dict_raw.items()}

    # Amount in library units (human token amounts).
    dec_in = dec1 if direction_up else dec0
    amount_in_lib = Decimal(str(amount_in_raw)) / Decimal(10**dec_in)

    jit_state = State(
        price_sqrt=_sqrt_human(pool_state, dec0, dec1),
        passive_dict=passive_dict_lib,
        tick_space=cfg.tick_spacing,
        fee_rate=cfg.fee_millionths / 1_000_000,
        dec0=dec0,
        dec1=dec1,
        raw_sqrt_x96=int(pool_state.sqrt_x96),
        passive_raw=passive_dict_raw,
    )
    swap = Swap(
        amount_in=amount_in_lib,
        zeroForOne=not direction_up,
        state=jit_state,
    )
    utility = Utility(swap, p0, p1)

    return utility, liq_scale


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────


def run_simulation_optimizer(
    state: PoolState,
    initial_sqrt: int,
    initial_tick: int,
    active_liq_start: int,
    jit: JITSandwich,
    cfg: PoolConfig,
    p0: float,
    p1: float,
    direction_up: bool,
    amount_in_raw: float,
    no_jit_final_tick: int,
    budget: float,
    comb_tick_spacing: int | None = None,
    time_constrain: float | None = None,
    deadline_only: bool = True,
) -> dict | None:
    """
    Combinatorial (simulation-based) optimizer.

    Returns a dict with keys matching the enricher's `optimal_*` columns plus
    `actual_utility_usd`.  Returns None on any error.
    """
    t_total_start = time.perf_counter()
    t_total_cpu_start = time.process_time()
    if comb_tick_spacing is not None and comb_tick_spacing != cfg.tick_spacing:
        raise NotImplementedError(
            "Optimizer candidate-grid coarsening is not implemented; "
            "do not label this run with a coarsened tick spacing."
        )
    try:
        utility, liq_scale = _build_jit_objects(
            state, jit, cfg, amount_in_raw, direction_up, p0, p1, active_liq_start,
        )
        # Utility.optimize(method="combinatorial") returns a list[Position]
        # (one element) — not the raw {lower_tick, upper_tick, liquidity}
        # dict that CombinatorialOptimizer.optimize produces internally, and
        # it has no "candidate_ts" parameter (that kwarg isn't accepted by
        # the combinatorial search path at all and raises a TypeError).
        t_selection_start = time.perf_counter()
        t_selection_cpu_start = time.process_time()
        results = utility.optimize(
            budget,
            method="combinatorial",
            time_constrain=time_constrain,
            max_number_pos=None if deadline_only else 10000,
        )
        selection_elapsed_s = time.perf_counter() - t_selection_start
        selection_cpu_s = time.process_time() - t_selection_cpu_start
        if not results or results[0].lower_tick is None:
            metadata = utility.last_optimizer_metadata or {}
            return {
                "optimal_tick_lower": None, "optimal_tick_upper": None,
                "optimal_jit_liquidity": None,
                "optimal_utility_usd": 0.0 if metadata.get("best_utility") == 0.0 else None,
                "utility_components": {
                    "utility_usd": 0.0, "fees_usd": 0.0, "inventory_pnl_usd": 0.0,
                    "initial_value_usd": 0.0, "final_value_usd": 0.0,
                    "initial_token0_amount": "0", "initial_token1_amount": "0",
                    "final_token0_amount": "0", "final_token1_amount": "0",
                    # A zero-position baseline still executes the swap; don't
                    # invent its final state if the optimizer didn't simulate it.
                } if metadata.get("best_utility") == 0.0 else {},
                "comb_status": metadata.get("status", "no_position"),
                "comb_candidate_count": metadata.get("candidate_count", 0),
                "comb_search_space_size": metadata.get("search_space_size"),
                "comb_elapsed_s": metadata.get("elapsed_s"),
                "comb_selection_elapsed_s": selection_elapsed_s,
                "comb_selection_cpu_s": selection_cpu_s,
                "comb_total_elapsed_s": time.perf_counter() - t_total_start,
                "comb_total_cpu_s": time.process_time() - t_total_cpu_start,
                "comb_timed_out": metadata.get("timed_out"),
                "comb_truncated": metadata.get("truncated"),
                "comb_time_limit_s": time_constrain,
                "comb_search_history": metadata.get("history", []),
            }
        position = results[0]
        components = utility.positions_utility_components(position)
        optimal_util = components["utility_usd"]
        return {
            "optimal_tick_lower": position.lower_tick,
            "optimal_tick_upper": position.upper_tick,
            # Convert library L back to raw Uniswap L for comparability.
            "optimal_jit_liquidity": float(Decimal(str(position.liq)) * Decimal(str(liq_scale))),
            "optimal_utility_usd": optimal_util,
            "utility_components": components,
            "actual_utility_usd": None,
            "comb_status": (utility.last_optimizer_metadata or {}).get("status", "unknown"),
            "comb_candidate_count": (utility.last_optimizer_metadata or {}).get("candidate_count"),
            "comb_elapsed_s": (utility.last_optimizer_metadata or {}).get("elapsed_s"),
            "comb_timed_out": (utility.last_optimizer_metadata or {}).get("timed_out"),
            "comb_truncated": (utility.last_optimizer_metadata or {}).get("truncated"),
            "comb_time_limit_s": time_constrain,
            "comb_selection_elapsed_s": selection_elapsed_s,
                "comb_selection_cpu_s": selection_cpu_s,
            "comb_selection_utility_usd": (utility.last_optimizer_metadata or {}).get("best_utility"),
            "comb_selection_model": "simulation_based",
            "comb_total_elapsed_s": time.perf_counter() - t_total_start,
                "comb_total_cpu_s": time.process_time() - t_total_cpu_start,
            "comb_search_history": (utility.last_optimizer_metadata or {}).get("history", []),
            "comb_search_space_size": (utility.last_optimizer_metadata or {}).get("search_space_size"),
        }
    except Exception:
        _LOG.exception("Combinatorial optimizer failed")
        return None


def run_analytical_optimizer(
    state: PoolState,
    initial_sqrt: int,
    initial_tick: int,
    active_liq_start: int,
    jit: JITSandwich,
    cfg: PoolConfig,
    p0: float,
    p1: float,
    direction_up: bool,
    amount_in_raw: float,
    no_jit_final_tick: int,
    budget: float,
    psi: float = 1.0,
) -> dict | None:
    """
    Analytical (closed-form Lemma 5.1/5.2) optimizer.

    Returns a dict with keys matching the enricher's `kh_*` columns plus
    `kh_actual_utility_usd`. Unsupported concave cases return a status/reason;
    other errors return None.
    """
    if not math.isfinite(psi) or not 0 < psi <= 1:
        raise ValueError("psi must satisfy 0 < psi <= 1")
    psi = 1.0 if math.isclose(psi, 1.0) else float(psi)
    t_total_start = time.perf_counter()
    t_total_cpu_start = time.process_time()
    try:
        utility, liq_scale = _build_jit_objects(
            state, jit, cfg, amount_in_raw, direction_up, p0, p1, active_liq_start,
        )
        t_selection_start = time.perf_counter()
        t_selection_cpu_start = time.process_time()
        results = utility.optimize(budget, method="analytical", psi=psi)
        selection_elapsed_s = time.perf_counter() - t_selection_start
        selection_cpu_s = time.process_time() - t_selection_cpu_start
        # An empty KH allocation is a valid no-liquidity decision, not a failure.
        # Preserve it as a zero-utility observation with timing metadata.
        components = utility.positions_utility_components(results, psi=psi) if results else {"utility_usd": 0.0, "fees_usd": 0.0, "inventory_pnl_usd": 0.0, "initial_value_usd": 0.0, "final_value_usd": 0.0}
        optimal_util = components["utility_usd"]

        output = {
            "kh_range-0_tick_lower": None, 
            "kh_range-0_tick_upper": None, 
            "kh_range-0_jit_liquidity": None, 

            "kh_range-1_tick_lower": None, 
            "kh_range-1_tick_upper": None, 
            "kh_range-1_jit_liquidity": None, 

            "kh_optimal_utility_usd": None,
            "utility_components": components, 
            "kh_actual_utility_usd": None,
            "kh_selection_elapsed_s": selection_elapsed_s,
            "kh_selection_cpu_s": selection_cpu_s,
            "kh_selection_utility_analytical_usd": (utility.last_analytical_metadata or {}).get("analytical_selection_utility_usd"),
            "kh_selection_score_status": (utility.last_analytical_metadata or {}).get("analytical_score_status"),
            "kh_selection_model": (utility.last_analytical_metadata or {}).get("selection_model", "KH_closed_form"),
            "psi": psi,
            "kh_candidate_pairs": (utility.last_analytical_metadata or {}).get("candidate_pairs"),
            "kh_total_elapsed_s": time.perf_counter() - t_total_start,
            "kh_total_cpu_s": time.process_time() - t_total_cpu_start,
        }

        output["kh_ranges"] = []
        output["kh_metadata"] = utility.last_analytical_metadata or {}
        for i, position in enumerate(results):
            output["kh_ranges"].append({"tick_lower": position.lower_tick, "tick_upper": position.upper_tick, "liquidity_raw": float(Decimal(str(position.liq)) * Decimal(str(liq_scale)))})
            output.update({
                f"kh_range-{i}_tick_lower": position.lower_tick,
                f"kh_range-{i}_tick_upper": position.upper_tick,
                f"kh_range-{i}_jit_liquidity": float(Decimal(str(position.liq)) * Decimal(str(liq_scale))),
            })

        output.update({
            f"kh_optimal_utility_usd": optimal_util,
            f"kh_actual_utility_usd": None
        })
            
        return output
    except NotImplementedError as exc:
        if psi < 1 and str(exc) in ("psi < 1 requires a fully contained single atomic range", "psi < 1: multi-range optimization is not implemented"):
            return {"status": "unsupported", "reason": str(exc), "psi": psi}
        _LOG.exception("Analytical optimizer failed")
        return None
    except Exception:
        _LOG.exception("Analytical optimizer failed")
        return None


def evaluate_observed_jit(
    state: PoolState, initial_sqrt: int, initial_tick: int,
    active_liq_start: int, jit: JITSandwich, cfg: PoolConfig,
    p0: float, p1: float, direction_up: bool, amount_in_raw: float,
    no_jit_final_tick: int, budget: float,
) -> dict:
    """Score the observed allocation once, independent of both optimizers."""
    try:
        utility, scale = _build_jit_objects(
            state, jit, cfg, amount_in_raw, direction_up, p0, p1, active_liq_start
        )
        position = Position(Decimal(jit.jit_liquidity) / scale, jit.tick_lower, jit.tick_upper)
        return {"status": "completed", **utility.positions_utility_components(position)}
    except Exception as exc:
        _LOG.exception("Observed JIT scoring failed")
        return {"status": "failed", "error": str(exc)}

