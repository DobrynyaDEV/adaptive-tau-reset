"""Expanding-window evaluation, cost stress, action attribution and feature ablations."""

from bisect import bisect_left
from functools import lru_cache
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from engine import (
    Buffered,
    FEE,
    observation,
    Market,
    ROOT,
    DEST,
    WAIT,
    MARKET,
    STATE,
    EXTRA,
    LABELS,
    CAP,
    ACTIONS,
    stamp,
    iso,
    H,
)

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
DAYS = [12, 15, 18, 21, 24]
BASE = MARKET + STATE
FULL = BASE + EXTRA
SCENARIOS = [(5, 0), (0, 0), (20, 0), (5, 0.0005)]


def split(rows, day):
    lo, hi = iso(stamp(day)), iso(stamp(day + 3))
    return (
        rows[rows.end_exclusive <= lo],
        rows[(rows.utc >= lo) & (rows.end_exclusive <= hi)],
    )


def fit(rows, cols, binary=False, depth=3):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        RandomForestRegressor(
            n_estimators=100,
            max_depth=depth,
            min_samples_leaf=20,
            random_state=42,
            n_jobs=1,
        ),
    )
    y = rows[LABELS[-1]] if binary else rows[LABELS]
    return model.fit(rows[cols], y)


def policy(m, model, cols, binary=False):
    @lru_cache(None)
    def action(t, p, low):
        y = model.predict(pd.DataFrame([m.features(t, p, low)])[cols])[0]
        if binary:
            return WAIT if y > 0 else 0
        return ACTIONS[int(y.argmax())]

    return action


def regret(model, cols, test):
    if test.empty:
        return np.nan
    pred = model.predict(test[cols]).argmax(axis=1)
    y = test[LABELS].to_numpy()
    return float((y.max(axis=1) - y[np.arange(len(y)), pred]).mean())


def rules(m, train):
    policies = {
        "tau": lambda *args: 0,
        "fixed20": lambda *args: 20,
        "timer": lambda *args: WAIT,
        "passive": None,
        "hold": None,
    }
    for name, cols in [("market", BASE), ("cycles", FULL)]:
        for binary in (False, True):
            policies[("binary_" if binary else "") + name] = policy(
                m, fit(train, cols, binary), cols, binary
            )
    return policies


class Passive(Buffered):
    def _rebalance(self):
        if not self.opens:
            return super()._rebalance()
        self.waiting = True
        return []


def portfolio(prices, gas, slip, pool=None):
    # Buy WETH via the same 0.05% V3 venue. Match reserve ratio after costs.
    cost = FEE + slip
    unit = np.asarray(prices, dtype=float)
    ratio = 1.0
    if pool is not None:
        usd = np.array([s["usdc_raw"] / 1e6 for s in pool])
        eth = np.array([s["weth_raw"] / 1e18 for s in pool])
        supply = np.array([float(s["supply_raw"]) for s in pool])
        ratio = eth[0] * unit[0] / usd[0]
        unit = (usd + eth * unit) / supply
    traded = (CAP - gas) * ratio / (1 - cost + ratio)
    invested = CAP - gas - traded * cost
    values = invested * unit / unit[0]
    if pool is None:
        values = (invested + values) / 2
    return values, dict(
        gas=gas, turnover_usdc=traded, swap_cost=traded * cost, resets=0
    )


def replay(m, rule, start, end, gas, slip, name=""):
    s, i = m.start(start, rule, gas, slip)
    if name == "passive":
        s = Passive(lambda t: 0, gas)
        s.events = []
        obs = observation(start, m.prices[i - 1], pool_tick=m.ticks[m.blocks[i - 1]])
        s.step(obs)
        s.get_entity("UNISWAP_V3").slippage_pct = slip
        s.step(obs)
    e = s.get_entity("UNISWAP_V3")
    prev, idle = start, 0
    values = [e.balance]
    for cut in range(start + 3600, end + 1, 3600):
        while m.times[i] < cut:
            t = m.times[i]
            idle += (t - prev) * s.waiting
            prev = t
            s.step(m.at(i))
            i += 1
        values.append(e.balance)
    idle += (end - prev) * s.waiting
    ledger = s.execution_ledger
    eq = np.r_[CAP, values]
    assert e.gas_paid == gas * (len(s.opens) * 2 - 1)
    return (
        values,
        dict(
            equity=e.balance,
            net_pnl=e.balance - CAP,
            return_pct=e.balance / 100 - 100,
            hourly_dd_pct=100 * (1 - eq / np.maximum.accumulate(eq)).max(),
            gas=e.gas_paid,
            turnover_usdc=ledger.total_traded_notional,
            swap_cost=ledger.total_fees_paid,
            lp_est=e.fee_income,
            resets=len(s.opens) - 1,
            idle_pct=100 * idle / (end - start),
            lower_decisions=len(s.events),
            returns=s.reentries,
        ),
        s.events,
    )


def run(m, name, rule, start, end, gas, slip):
    if name != "hold":
        return replay(m, rule, start, end, gas, slip, name)
    prices = [
        m.prices[bisect_left(m.times, t) - 1] for t in range(start, end + 1, 3600)
    ]
    vals, r = portfolio(prices, gas, slip)
    eq = np.r_[CAP, vals]
    return (
        vals,
        dict(
            **r,
            equity=eq[-1],
            net_pnl=eq[-1] - CAP,
            return_pct=eq[-1] / 100 - 100,
            hourly_dd_pct=100 * (1 - eq / np.maximum.accumulate(eq)).max(),
        ),
        [],
    )


def evaluate():
    m = Market()
    rows = pd.read_csv(DEST / "states.csv.gz")
    assert (
        (
            pd.to_datetime(rows.end_exclusive) - pd.to_datetime(rows.utc)
        ).dt.total_seconds()
        == H
    ).all()
    results, folds, logs, importance, changes, curves = [], [], [], [], [], []
    models = {}
    for d in DAYS:
        start, end = stamp(d), stamp(d + 3)
        train, test = split(rows, d)
        assert train.end_exclusive.max() <= iso(start)
        models[d] = rs = rules(m, train)
        price = np.array(
            [m.prices[bisect_left(m.times, t) - 1] for t in range(start, end + 1, 3600)]
        )
        folds.append(
            dict(
                day=d,
                training=len(train),
                test_states=len(test),
                purged=int(
                    ((rows.utc < iso(start)) & (rows.end_exclusive > iso(start))).sum()
                ),
                last_end=train.end_exclusive.max(),
                price_pct=100 * (price[-1] / price[0] - 1),
                rv_pct=100 * np.linalg.norm(np.diff(np.log(price))),
            )
        )
        full = regret(fit(train, FULL), FULL, test)
        for col in EXTRA + ["all_cycles"]:
            reduced = BASE if col == "all_cycles" else [c for c in FULL if c != col]
            alt = regret(fit(train, reduced), reduced, test)
            importance.append(
                dict(
                    day=d,
                    feature=col,
                    n=len(test),
                    regret_full=full,
                    regret_without=alt,
                    benefit_rel=alt - full,
                )
            )
        for gas, slip in SCENARIOS:
            for name, rule in rs.items():
                vals, r, events = run(m, name, rule, start, end, gas, slip)
                results.append(
                    dict(day=d, strategy=name, gas_unit=gas, slip_bp=slip * 10000, **r)
                )
                if (gas, slip) != (5, 0):
                    continue
                curves.extend(
                    dict(day=d, strategy=name, utc=iso(start + j * 3600), equity=v)
                    for j, v in enumerate(vals)
                )
                logs.extend(dict(day=d, strategy=name, **x) for x in events)
                if name != "cycles":
                    continue
                for event in events:
                    t, p, l = event["t"], event["price"], event["low"]
                    alt = rs["market"](t, p, l)
                    if alt == event["action"]:
                        continue

                    def changed(now, spot, low):
                        return alt if now == t else rule(now, spot, low)

                    _, counter, _ = replay(m, changed, start, end, gas, slip)
                    changes.append(
                        dict(
                            day=d,
                            utc=iso(t),
                            chosen=event["action"],
                            alternative=alt,
                            pnl=r["net_pnl"],
                            changed=counter["net_pnl"],
                            impact=r["net_pnl"] - counter["net_pnl"],
                        )
                    )
        print(d, folds[-1], len(changes), flush=True)
    for name in models[DAYS[0]]:

        def switching(t, p, l):
            d = max(day for day in DAYS if stamp(day) <= t)
            return models[d][name](t, p, l)

        vals, r, events = run(m, name, switching, stamp(12), stamp(27), 5, 0)
        results.append(dict(day=0, strategy=name, gas_unit=5, slip_bp=0, **r))
        curves.extend(
            dict(day=0, strategy=name, utc=iso(stamp(12) + j * 3600), equity=v)
            for j, v in enumerate(vals)
        )
    for k, data in dict(
        metrics=results,
        folds=folds,
        events=logs,
        importance=importance,
        single_changes=changes,
        equity=curves,
    ).items():
        pd.DataFrame(data).to_csv(OUT / f"{k}.csv", index=False)
    b = (
        pd.DataFrame(results)
        .query("gas_unit==5 and slip_bp==0")
        .pivot(index="day", columns="strategy", values="net_pnl")
    )
    print(b.round(2).to_string())
    gap = (b.cycles - b.market).drop(0)
    pd.DataFrame(
        {"delta": gap, "mean_excluding": (gap.sum() - gap) / (len(gap) - 1)}
    ).to_csv(OUT / "leave_one_out.csv")


if __name__ == "__main__":
    evaluate()
