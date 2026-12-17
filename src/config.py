"""
Pool registry: known Uniswap V3 pools, their token addresses/decimals/fee
tiers, and the on-disk location of their raw CSV event dumps.

`DATA_ROOT` uses the DATA_ROOT environment variable (or project-local data/)
and joins each pool's numbered folder to find
`{pool_id}-Total.csv`. Token metadata (decimals, symbols) here is used to
convert raw on-chain amounts into human-readable units throughout the
pipeline.
"""

from dataclasses import dataclass
from pathlib import Path

DATA_ROOT = Path(
    "/Users/cainafpereira/Documents/PhDAvignon/Papers/CollaborationOnPaper-JIT-LP/BrunoCodeWithHisCorrection/data/liquidity"
)

# Known ERC-20 token decimals by address (lowercase)
TOKEN_DECIMALS: dict[str, int] = {
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": 6,  # USDC
    "0xdac17f958d2ee523a2206206994597c13d831ec7": 6,  # USDT
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": 18,  # WETH
    "0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0": 18, # wstETH
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": 8,  # WBTC
    "0x6982508145454Ce325dDbE47a25d4ec3d2311933": 18,  # PEPE
    "0x1f9840a85d5aF5bf1D1762F925BDADdC4201F984": 18,  # UNI
}

TOKEN_SYMBOLS: dict[str, str] = {
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": "USDC",
    "0xdac17f958d2ee523a2206206994597c13d831ec7": "USDT",
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": "WETH",
    "0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0": "wstETH",
    "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599": "WBTC",
    "0x6982508145454Ce325dDbE47a25d4ec3d2311933": "PEPE",
    "0x1f9840a85d5aF5bf1D1762F925BDADdC4201F984": "UNI",
}

TOKEN_DECIMALS = {
    address.lower(): decimals
    for address, decimals in TOKEN_DECIMALS.items()
}

TOKEN_SYMBOLS = {
    address.lower(): symbol
    for address, symbol in TOKEN_SYMBOLS.items()
}

TICK_SPACING_TO_FEE: dict[int, int] = {
    1: 100,
    10: 500,
    60: 3000,
    200: 10000,
}


@dataclass(frozen=True)
class PoolConfig:
    pool_id: str
    pool_dir: Path
    token0_address: str
    token1_address: str
    tick_spacing: int
    fee_millionths: int  # e.g. 3000 for 0.3%

    @property
    def token0_decimals(self) -> int:
        return TOKEN_DECIMALS[self.token0_address.lower()]

    @property
    def token1_decimals(self) -> int:
        return TOKEN_DECIMALS[self.token1_address.lower()]

    @property
    def token0_symbol(self) -> str:
        return TOKEN_SYMBOLS.get(self.token0_address.lower(), "TOKEN0")

    @property
    def token1_symbol(self) -> str:
        return TOKEN_SYMBOLS.get(self.token1_address.lower(), "TOKEN1")

    @property
    def total_csv(self) -> Path:
        return self.pool_dir / f"{self.pool_id}-Total.csv"

    @property
    def pair_label(self) -> str:
        return f"{self.token0_symbol}/{self.token1_symbol}"


# fmt: off
ALL_POOLS: list[PoolConfig] = [
    PoolConfig(
        pool_id="1d42064",
        pool_dir=DATA_ROOT / "1d42064-uni-weth-fee-30",
        token0_address="0x1f9840a85d5aF5bf1D1762F925BDADdC4201F984",
        token1_address="0xC02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2",
        tick_spacing=60,
        fee_millionths=3000,
    ),
    PoolConfig(
        pool_id="11950d1",
        pool_dir=DATA_ROOT / "11950d1-pepe-weth-fee-30",
        token0_address="0x6982508145454ce325ddbe47a25d4ec3d2311933",
        token1_address="0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",
        tick_spacing=60,
        fee_millionths=3000,
    ),
    PoolConfig(
        # Full Pool ID Hash: 0x109830a1aaad605bbf02a9dfa7b0b92ec2fb7daa
        pool_id="109830",
        pool_dir=DATA_ROOT / "109830-weth-wsteth-fee-1",
        token0_address="0x7f39c581f595b53c5cb19bd0b3f8da6c935e2ca0",
        token1_address="0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",
        tick_spacing=1,
        fee_millionths=100,
    ),
    PoolConfig(
        # Full Pool ID Hash: 0xe0554a476a092703abdb3ef35c80e0d76d32939f
        pool_id="e0554a4",
        pool_dir=DATA_ROOT / "e0554a4-usdc-weth-fee-1",
        token0_address="0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
        token1_address="0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",
        tick_spacing=1,
        fee_millionths=100,
    ),
    PoolConfig(
        pool_id="2697585",
        pool_dir=DATA_ROOT / "2697585-eth-usdc-fee-100",
        token0_address="0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",  # USDC
        token1_address="0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",  # WETH
        tick_spacing=200,
        fee_millionths=10000,
    ),
    PoolConfig(
        pool_id="2697588",
        pool_dir=DATA_ROOT / "2697588-usdt-usdc-fee-5",
        token0_address="0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",  # USDC
        token1_address="0xdac17f958d2ee523a2206206994597c13d831ec7",  # USDT
        tick_spacing=10,
        fee_millionths=500,
    ),
    PoolConfig(
        pool_id="2697600",
        pool_dir=DATA_ROOT / "2697600-eth-usdc-fee-30",
        token0_address="0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",  # USDC
        token1_address="0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",  # WETH
        tick_spacing=60,
        fee_millionths=3000,
    ),
    PoolConfig(
        pool_id="2697647",
        pool_dir=DATA_ROOT / "2697647-wbtc-usdc-fee-30",
        token0_address="0x2260fac5e5542a773aa44fbcfedf7c193bc2c599",  # WBTC
        token1_address="0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",  # USDC
        tick_spacing=60,
        fee_millionths=3000,
    ),
    PoolConfig(
        pool_id="2697765",
        pool_dir=DATA_ROOT / "2697765-eth-usdc-fee-5",
        token0_address="0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",  # USDC
        token1_address="0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",  # WETH
        tick_spacing=10,
        fee_millionths=500,
    ),
]
# fmt: on

POOL_BY_ID: dict[str, PoolConfig] = {p.pool_id: p for p in ALL_POOLS}
