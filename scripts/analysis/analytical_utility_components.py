"""RQ2 helper: decompose the KH-selected position with the SAME common simulator.

Call immediately after KH selection, while the Utility object and Position list
remain available. This is a read-only helper and does not change optimization.

Example inside src/optimizers.py, after `results = utility.optimize(...)`:
    from kh_utility_components import breakdown_kh_position
    components = breakdown_kh_position(utility, results)
    # Add components to the returned optimizer record:
    output.update(components)

IMPORTANT: Add the two output keys to your enricher's persisted CSV column
schema; adding them to a dict alone may not make them appear in output CSV.
"""
from decimal import Decimal, localcontext


def breakdown_kh_position(utility, positions, *, tolerance_usd=Decimal('0.01')):
    """Return same-simulator USD decomposition; reject accounting mismatch.

    Expected Utility interface: utility.swap, utility.price0, utility.price1,
    utility.positions_utility and Position.tokens(...).
    """
    if not positions:
        return {'kh_fee_revenue_usd': 0.0, 'kh_inventory_change_usd': 0.0}
    if not isinstance(positions, (list, tuple)):
        positions = [positions]
    swap = utility.swap
    state = swap.state
    price0, price1 = Decimal(str(utility.price0)), Decimal(str(utility.price1))
    initial0 = initial1 = Decimal(0)
    for position in positions:
        amt0, amt1 = position.tokens(state.price_sqrt, state.dec0, state.dec1)
        initial0 += Decimal(str(amt0)); initial1 += Decimal(str(amt1))
    initial_value = initial0 * price0 + initial1 * price1
    result = swap.simulate(list(positions), diagnostics=True)
    raw = result['raw_diagnostics']
    with localcontext() as ctx:
        ctx.prec = 90
        scale = Decimal(10) ** (Decimal(state.dec0 - state.dec1) / Decimal(2))
        final_sqrt = Decimal(int(raw['sqrtPriceX96'])) / Decimal(1 << 96) * scale
    final0 = final1 = Decimal(0)
    for position in positions:
        amt0, amt1 = position.tokens(final_sqrt, state.dec0, state.dec1)
        final0 += Decimal(str(amt0)); final1 += Decimal(str(amt1))
    inventory_delta = (final0 * price0 + final1 * price1) - initial_value
    if swap.zeroForOne:
        fees = Decimal(int(raw['fee_jit_raw'])) / (Decimal(10) ** state.dec0) * price0
    else:
        fees = Decimal(int(raw['fee_jit_raw'])) / (Decimal(10) ** state.dec1) * price1
    utility_total = Decimal(str(utility.positions_utility(list(positions))))
    diff = abs(fees + inventory_delta - utility_total)
    if diff > tolerance_usd:
        raise ArithmeticError(f'KH utility component mismatch: {diff} USD')
    return {'kh_fee_revenue_usd': float(fees),
            'kh_inventory_change_usd': float(inventory_delta)}
