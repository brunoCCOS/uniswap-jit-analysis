"""Auditable, integer, *modeled* one-range JIT fee attribution.

This is NOT a Collect/feeGrowthInside proof and assumes zero protocol fee.
No floating-point conversions are performed for on-chain amounts or liquidity.
The caller must separately verify that the JIT position is active and unique.
"""
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal
Q96 = 1 << 96
Q128 = 1 << 128
DENOM = 1_000_000

class UnsupportedFeeCase(ValueError):
    pass

@dataclass(frozen=True)
class FeeResult:
    fee_input_raw: int
    jit_fee_raw: int
    passive_fee_raw: int
    total_fee_usd: float
    jit_fee_usd: float
    passive_fee_usd: float
    expected_out_raw: int
    expected_out_matches_event: bool
    net_input_raw: int
    status: str = 'validated_one_range_zero_protocol_fee_assumed'


def _ceil(a: int, b: int) -> int:
    return -(-a // b)


def one_range_fee(*, start_sqrt: int, end_sqrt: int, start_tick: int,
                  end_tick: int, amount0_raw: int, amount1_raw: int,
                  active_liquidity: int, reported_end_liquidity: int,
                  jit_liquidity: int, jit_lower: int, jit_upper: int,
                  spacing: int, fee_pips: int, input_price_usd: float,
                  input_decimals: int, require_exact_input_consistency: bool = True) -> FeeResult:
    if not (0 <= fee_pips < DENOM):
        raise ValueError('fee_pips outside [0, 1e6)')
    if not (start_sqrt > 0 and end_sqrt > 0 and active_liquidity > 0):
        raise UnsupportedFeeCase('missing_price_or_liquidity')
    if not (0 < jit_liquidity <= active_liquidity):
        raise UnsupportedFeeCase('invalid_jit_liquidity')
    if not jit_lower <= start_tick < jit_upper:
        raise UnsupportedFeeCase('jit_not_active_at_start')
    if spacing <= 0 or start_tick // spacing != end_tick // spacing:
        raise UnsupportedFeeCase('tick_spacing_interval_crossed')
    if active_liquidity != reported_end_liquidity:
        raise UnsupportedFeeCase('active_liquidity_mismatch')
    if start_sqrt == end_sqrt:
        raise UnsupportedFeeCase('zero_price_movement')
    if end_sqrt > start_sqrt and amount1_raw > 0 and amount0_raw < 0:
        gross = amount1_raw
        net = _ceil(active_liquidity * (end_sqrt - start_sqrt), Q96)
        expected_out = (active_liquidity * Q96 * (end_sqrt-start_sqrt)) // (start_sqrt * end_sqrt)
        observed_out = -amount0_raw
    elif end_sqrt < start_sqrt and amount0_raw > 0 and amount1_raw < 0:
        gross = amount0_raw
        net = _ceil(active_liquidity * Q96 * (start_sqrt - end_sqrt), start_sqrt * end_sqrt)
        expected_out = (active_liquidity * (start_sqrt-end_sqrt)) // Q96
        observed_out = -amount1_raw
    else:
        raise UnsupportedFeeCase('unsupported_direction_or_sign')
    if expected_out != observed_out:
        raise UnsupportedFeeCase(f'output_amount_mismatch_{expected_out-observed_out}')
    if gross < net:
        raise UnsupportedFeeCase('gross_less_than_net')
    if require_exact_input_consistency and net != gross * (DENOM - fee_pips) // DENOM:
        raise UnsupportedFeeCase('gross_net_not_exact_input_consistent')
    fee = gross - net
    # FeeGrowthGlobalX128 increment, followed by liquidity's fee share.
    jit_fee = ((fee * Q128) // active_liquidity) * jit_liquidity // Q128
    if jit_fee > fee:
        raise AssertionError('allocated fee exceeds total')
    usd_unit = Decimal(str(input_price_usd)) / Decimal(10)**input_decimals
    total_usd = float(Decimal(fee)*usd_unit)
    jit_usd = float(Decimal(jit_fee)*usd_unit)
    return FeeResult(fee, jit_fee, fee-jit_fee, total_usd,
                     jit_usd, total_usd-jit_usd, expected_out, True, net)
