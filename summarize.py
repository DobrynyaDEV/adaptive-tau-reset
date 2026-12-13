"""Common summary and reproduction of the earlier January 22–26 pilot."""

import json
from bisect import bisect_left
import numpy as np
import pandas as pd
from walk import (
    Market,
    OUT,
    DEST,
    CAP,
    DAYS,
    stamp,
    iso,
    portfolio,
    run,
    rules,
    SCENARIOS,
)


def main():
    m = Market()

    def price(day):
        return m.prices[bisect_left(m.times, stamp(day)) - 1]

    pool = json.loads((DEST / "v2_bounds.json").read_text())
    blocks = json.loads((DEST / "blocks.json").read_text())
    for day, row in zip(DAYS + [27], pool, strict=True):
        assert row["block"] == blocks[str(day)]
        assert stamp(day) - 3600 < row["last_sync"] < stamp(day)
        assert abs(row["usdc_raw"] * 1e12 / row["weth_raw"] / price(day) - 1) < 0.01
    data = pd.read_csv(OUT / "metrics.csv")
    v2 = []
    for gas, slip in SCENARIOS:
        for i, d in enumerate(DAYS + [0]):
            if not d and (gas, slip) != (5, 0):
                continue
            j, k = (i, i + 1) if d else (0, 5)
            v, c = portfolio(
                [price(d or 12), price(d + 3 if d else 27)],
                gas,
                slip,
                [pool[j], pool[k]],
            )
            v2.append(
                dict(
                    day=d,
                    strategy="v2",
                    gas_unit=gas,
                    slip_bp=slip * 10000,
                    equity=v[-1],
                    net_pnl=v[-1] - CAP,
                    return_pct=v[-1] / 100 - 100,
                    **c
                )
            )
    combined = pd.concat([data, pd.DataFrame(v2)], ignore_index=True)
    combined.to_csv(OUT / "comparison.csv", index=False)
    b = combined.query("gas_unit==5 and slip_bp==0")
    avg = b[b.day > 0].groupby("strategy").mean(numeric_only=True).drop(columns=["day"])
    avg["continuous"] = b[b.day == 0].set_index("strategy").net_pnl
    avg.to_csv(OUT / "summary.csv")
    print(avg[["net_pnl", "continuous", "turnover_usdc", "gas", "swap_cost"]].round(2))
    rows = pd.read_csv(DEST / "states.csv.gz")
    train = rows[rows.end_exclusive <= iso(stamp(17))]
    assert len(train) == 457
    model = rules(m, train)
    model["fixed35"] = lambda *args: 35
    prior = []
    for name, rule in model.items():
        _, r, _ = run(m, name, rule, stamp(22), stamp(27), 5, 0)
        prior.append(dict(strategy=name, **r))
    previous = json.loads((DEST / "v2.json").read_text())
    prices = [
        m.prices[bisect_left(m.times, t) - 1]
        for t in range(stamp(22), stamp(27) + 1, 3600)
    ]
    v, c = portfolio(prices, 5, 0, previous)
    eq = np.r_[CAP, v]
    prior.append(
        dict(
            strategy="v2",
            net_pnl=v[-1] - CAP,
            equity=v[-1],
            return_pct=v[-1] / 100 - 100,
            hourly_dd_pct=100 * (1 - eq / np.maximum.accumulate(eq)).max(),
            **c
        )
    )
    prev = pd.DataFrame(prior).set_index("strategy")
    print(prev.net_pnl.round(2))
    np.testing.assert_allclose(
        prev.loc[["market", "cycles", "tau", "v2"], "net_pnl"],
        [-16.72464, 138.90162, 30.23160, -140.12288],
        atol=0.001,
    )
    prev.to_csv(OUT / "prior.csv")


if __name__ == "__main__":
    main()
