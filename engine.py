import numpy as np
import gzip
import json
from bisect import bisect_left
from copy import deepcopy
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from fractal.core.base import Action, ActionToTake, NamedEntity, Observation
from fractal.core.entities import (
    UniswapV3LPConfig,
    UniswapV3LPEntity,
    UniswapV3LPGlobalState,
)
from fractal.strategies.tau_reset_strategy import TauResetParams, TauResetStrategy

FEE = 0.0005
SPACING = 10


@dataclass
class PoolSnapshot(UniswapV3LPGlobalState):
    pool_tick: int | None = None


def tick_range(price, tau, pool_tick=None):
    """Center on the LOWER spacing bucket in native WETH-raw/USDC-raw ticks.

    Display price is the reciprocal: USDC/WETH = 1e12 / 1.0001**tick.
    Observed on-chain ticks take precedence over a float-derived fallback.
    """
    if price <= 0 or not math.isfinite(price) or tau < 1 or int(tau) != tau:
        raise ValueError("Нужны положительная цена и целый TAU >= 1")
    if pool_tick is None:
        pool_tick = math.floor(math.log(10**12 / price) / math.log(1.0001))
    center = (pool_tick // SPACING) * SPACING
    lower_tick = max(-887270, center - int(tau) * SPACING)
    upper_tick = min(887270, center + int(tau) * SPACING)
    lower_price = 10**12 / 1.0001**upper_tick
    upper_price = 10**12 / 1.0001**lower_tick
    if not lower_price < price < upper_price:
        raise ValueError(
            "Невозможно открыть диапазон вокруг этой цены в допустимых тиках"
        )
    return lower_tick, upper_tick, lower_price, upper_price


def available_cash(strategy):
    """Resolve after close_position executes in the same rebalance."""
    return strategy.get_entity("UNISWAP_V3").internal_state.cash


class FeeTrackingLP(UniswapV3LPEntity):
    """Record fee credits separately from trade costs and capital movements."""

    def __init__(self, *args, **kwargs):
        self.fee_income_history = []
        self.fee_income = 0.0
        self.gas_paid = 0.0
        super().__init__(*args, **kwargs)

    def update_state(self, state):
        before = self.internal_state.cash
        super().update_state(state)
        self.fee_income += self.internal_state.cash - before
        self.fee_income_history.append(self.fee_income)

    def action_open_position(self, amount_in_notional, price_lower, price_upper):
        # Keep cash for this opening AND the eventual closing. The library
        # otherwise allows the gas haircut to make cash negative.
        close_cost = self.gas_cost_per_burn + self.gas_cost_per_collect
        budget = min(
            amount_in_notional,
            self.internal_state.cash - self.gas_cost_per_mint - close_cost,
        )
        if budget <= 0:
            raise RuntimeError("Недостаточно капитала на позицию и резерв газа")
        super().action_open_position(budget, price_lower, price_upper)
        self.gas_paid += self.gas_cost_per_mint

    def action_close_position(self):
        cost = self.gas_cost_per_burn + self.gas_cost_per_collect
        if self.internal_state.cash + 1e-8 < cost:
            raise RuntimeError("Недостаточно резерва для оплаты закрытия")
        super().action_close_position()
        self.gas_paid += cost


class Pool005TauReset(TauResetStrategy):
    """Use library trading rules with explicit pool-specific configuration."""

    def __init__(
        self,
        *args,
        gas_open_usdc=0.0,
        gas_close_usdc=0.0,
        range_mode="continuous",
        **kwargs,
    ):
        if range_mode not in ("continuous", "ticks"):
            raise ValueError("Неизвестный режим диапазона")
        self.range_mode = range_mode
        self.position_ticks = (None, None)
        self.tick_history = []
        self.gas_open_usdc = gas_open_usdc
        self.gas_close_usdc = gas_close_usdc
        self.gas_paid_history = []
        super().__init__(*args, **kwargs)

    def set_up(self):
        self.register_entity(
            NamedEntity(
                entity_name="UNISWAP_V3",
                entity=FeeTrackingLP(
                    UniswapV3LPConfig(
                        token0_decimals=6,
                        token1_decimals=18,
                        notional_side="token0",
                        pool_fee_rate=FEE,
                        fee_model="aggregate",
                        slippage_pct=0.0,
                        gas_cost_per_mint=self.gas_open_usdc,
                        gas_cost_per_burn=self.gas_close_usdc,
                    )
                ),
            )
        )

    def step(self, observation):
        super().step(observation)
        self.gas_paid_history.append(self.get_entity("UNISWAP_V3").gas_paid)
        self.tick_history.append(self.position_ticks)

    def _rebalance(self):
        if self.range_mode == "continuous":
            return super()._rebalance()
        entity = self.get_entity("UNISWAP_V3")
        lower_tick, upper_tick, lower, upper = tick_range(
            entity.global_state.price, self._params.TAU, entity.global_state.pool_tick
        )
        self.position_ticks = (lower_tick, upper_tick)
        actions = []
        if entity.is_position:
            actions.append(ActionToTake("UNISWAP_V3", Action("close_position", {})))
        actions.append(
            ActionToTake(
                "UNISWAP_V3",
                Action(
                    "open_position",
                    {
                        "amount_in_notional": available_cash,
                        "price_lower": lower,
                        "price_upper": upper,
                    },
                ),
            )
        )
        return actions


def observation(timestamp, price, pool_data=None, pool_tick=None):
    pool_data = pool_data or {}
    return Observation(
        timestamp=datetime.fromtimestamp(timestamp, timezone.utc),
        states={
            "UNISWAP_V3": PoolSnapshot(
                price=price,
                fees=pool_data.get("fees", 0.0),
                liquidity=pool_data.get("liquidity", 0.0),
                pool_tick=pool_tick,
            ),
        },
    )


ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data"
CAP = 10000


def stamp(day):
    return int(datetime(2025, 1, day, tzinfo=timezone.utc).timestamp())


MARKET = [
    f"{k}_{m}m"
    for m in (5, 30, 60)
    for k in (
        "return_pct",
        "swap_block_log_return_std",
        "volume_usdc",
        "swap_count",
        "volume_imbalance",
    )
]
EXTRA = [
    f"cycle_{k}_{m}m" for m in (5, 30, 60) for k in ("tx_count", "volume_share")
] + ["cycle_recency_at_cutoff_seconds"]


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


ETAS = list(range(0, 41, 5))


def bounds(price, tau=5):
    # Linear $10 bins, tau=5. Round outward on the reciprocal tick grid.
    center = math.floor(price / 10) * 10

    def tick(p):
        return math.log(1e12 / p) / math.log(1.0001)

    a = 10 * math.floor(tick(center + (tau + 1) * 10) / 10)
    b = 10 * math.ceil(tick(center - tau * 10) / 10)
    return a, b, 1e12 / 1.0001**b, 1e12 / 1.0001**a


class Buffered(Pool005TauReset):
    def __init__(self, choose, gas, tau=5):
        self.width = tau
        self.choose = choose
        self.opens = []
        self.waiting = False
        self.reentries = 0
        super().__init__(
            params=TauResetParams(TAU=tau, INITIAL_BALANCE=10000),
            token0_decimals=6,
            token1_decimals=18,
            tick_spacing=10,
            range_mode="ticks",
            gas_open_usdc=gas,
            gas_close_usdc=gas,
        )

    def step(self, obs):
        self.now = int(obs.timestamp.timestamp())
        super().step(obs)
        p = self.get_entity("UNISWAP_V3").global_state.price
        if self.waiting and self.low <= p <= self.high:
            self.reentries += 1
            self.waiting = False

    def _rebalance(self):
        p = self.get_entity("UNISWAP_V3").global_state.price
        if self.opens and self.low - 10 * self.eta <= p < self.low:
            self.waiting = True
            return []
        self.waiting = False
        self.eta = self.choose(self.now)
        if self.eta not in ETAS:
            raise ValueError("Unknown buffer")
        a, b, self.low, self.high = bounds(p, self.width)
        actions = super()._rebalance()
        self.position_ticks = (a, b)
        actions[-1].action.args.update(price_lower=self.low, price_upper=self.high)
        self.opens.append(
            dict(time=self.now, price=p, low=self.low, high=self.high, eta=self.eta)
        )
        return actions


WAIT = -1
ACTIONS = ETAS + [WAIT]
H = 6 * 3600
STATE = ["depth_usdc", "since_cut_pct"]
LABELS = [f"gain_rel_{a}" for a in ETAS] + ["gain_rel_wait"]


class Exit(Buffered):
    def __init__(self, policy, gas, slip=0, tau=5, wait=30):
        self.wait_seconds = wait * 60
        self.policy = policy
        self.events = []
        super().__init__(lambda t: 0, gas, tau)
        self.slip = slip

    def _rebalance(self):
        e = self.get_entity("UNISWAP_V3")
        e.slippage_pct = self.slip
        p = e.global_state.price
        if self.opens and p < self.low:
            if not self.waiting:
                a = int(self.policy(self.now, p, self.low))
                if a not in ACTIONS:
                    raise ValueError(a)
                self.events.append(
                    dict(t=self.now, utc=iso(self.now), price=p, low=self.low, action=a)
                )
            event = self.events[-1]
            a = event["action"]
            if (
                self.now - event["t"] < self.wait_seconds
                if a == WAIT
                else p >= self.low - 10 * a
            ):
                self.waiting = True
                return []
            event.update(outcome="reset", resolved=self.now)
        elif self.waiting:
            self.events[-1].update(outcome="upper_reset", resolved=self.now)
        return super()._rebalance()

    def step(self, obs):
        before = self.reentries
        super().step(obs)
        if self.reentries > before:
            self.events[-1].update(outcome="return", resolved=self.now)


class Market:
    def __init__(self, tau=5, wait=30, hours=6):
        self.tau, self.wait, self.horizon = tau, wait, hours * 3600
        with gzip.open(DEST / "market.json.gz", "rt") as f:
            points, ticks, fees, grid = json.load(f)
        self.ticks, self.fees, self.grid = (
            {int(k): v for k, v in obj.items()} for obj in (ticks, fees, grid)
        )
        self.times, self.prices, self.blocks = zip(*points)
        self.times = list(self.times)

    def at(self, i):
        b = self.blocks[i]
        return observation(
            self.times[i], self.prices[i], self.fees[b], pool_tick=self.ticks[b]
        )

    def features(self, t, p, low):
        cut = t - t % 300
        row = self.grid[cut]
        if not row["history_complete_60m"]:
            raise ValueError("Missing warmup")
        ref = self.prices[bisect_left(self.times, cut) - 1]
        return {
            **{
                k: float(row[k]) if row[k] is not None else np.nan
                for k in MARKET + EXTRA
            },
            STATE[0]: low - p,
            STATE[1]: 100 * (p / ref - 1),
        }

    def start(self, t, rule, gas=5, slip=0):
        i = max(0, bisect_left(self.times, t) - 1)
        s = Exit(rule, gas, slip, self.tau, self.wait)
        obs = observation(t, self.prices[i], pool_tick=self.ticks[self.blocks[i]])
        s.step(obs)
        s.step(obs)
        return s, i + 1


def labels(m, s, i):
    t = m.times[i]
    end = bisect_left(m.times, t + m.horizon)
    base = s.get_entity("UNISWAP_V3").balance
    # Histories are write-only telemetry in Pool005TauReset.
    s.tick_history.clear()
    s.gas_paid_history.clear()
    s.get_entity("UNISWAP_V3").fee_income_history.clear()
    values = []
    for a in ACTIONS:
        branch = deepcopy(s)
        branch.policy = lambda now, p, l: a if now == t else 0
        for j in range(i, end):
            branch.step(m.at(j))
        values.append(branch.get_entity("UNISWAP_V3").balance)
    return dict(zip(LABELS, (np.array(values) - values[0]) / base, strict=True))


def dataset(m, path=DEST / "states.csv.gz"):
    rows = {}
    for action in ACTIONS:
        s, i = m.start(stamp(1), lambda *args: action)
        while m.times[i] + m.horizon <= stamp(27):
            t, p = m.times[i], m.prices[i]
            if t >= stamp(1) + 3600 and p < s.low and not s.waiting:
                key = (t, s.low, s.high)
                if key not in rows:
                    rows[key] = dict(
                        utc=iso(t),
                        end_exclusive=iso(t + m.horizon),
                        source=action,
                        low=s.low,
                        high=s.high,
                        **m.features(t, p, s.low),
                        **labels(m, s, i),
                    )
            s.step(m.at(i))
            i += 1
        print(action, len(rows), flush=True)
    train = pd.DataFrame(rows.values()).sort_values(["utc", "low"])
    if path is not None:
        train.to_csv(path, index=False)
    return train


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    dataset(Market())
