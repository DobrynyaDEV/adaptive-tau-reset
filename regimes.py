"""Descriptive regimes. No test statistic is supplied to either model."""

from bisect import bisect_left
from statistics import median
import numpy as np
import pandas as pd
from walk import OUT, DAYS, Market, stamp, replay


def stats(m, start, end):
    times = range(start, end + 1, 3600)
    px = np.asarray([m.prices[max(0, bisect_left(m.times, t) - 1)] for t in times])
    hours = [m.grid[t] for t in times[1:]]
    vol = sum(float(x["volume_usdc_60m"]) for x in hours)
    cyc = sum(float(x["cycle_volume_usdc_60m"]) for x in hours)
    return dict(
        ret=100 * (px[-1] / px[0] - 1),
        rv=100 * np.linalg.norm(np.diff(np.log(px))),
        share=100 * cyc / vol,
    )


def main():
    m = Market()
    comp = pd.read_csv(OUT / "comparison.csv").query(
        "day>0 and gas_unit==5 and slip_bp==0"
    )
    pl = comp.pivot(index="day", columns="strategy", values="net_pnl")
    rows = []
    for d in DAYS:
        for mode, length, first, last in [
            ("lagged_24h", 1, d - 1, d),
            ("realized_72h", 3, d, d + 3),
        ]:
            # One observation per start date. Exclude the classified interval.
            hist = [
                stats(m, stamp(i), stamp(i + length))
                for i in range(1, first - length + 1)
            ]
            cur = stats(m, stamp(first), stamp(last))
            rv = median(x["rv"] for x in hist)
            share = median(x["share"] for x in hist)
            rows.append(
                dict(
                    mode=mode,
                    day=d,
                    first=first,
                    end_exclusive=last,
                    reference_n=len(hist),
                    reference_end=first,
                    **cur,
                    rv_median=rv,
                    share_median=share,
                    direction="up" if cur["ret"] > 0 else "down",
                    volatility="high" if cur["rv"] > rv else "low",
                    activity="high" if cur["share"] > share else "low",
                    market=pl.loc[d, "market"],
                    cycles=pl.loc[d, "cycles"],
                    delta=pl.loc[d, "cycles"] - pl.loc[d, "market"],
                    binary_delta=pl.loc[d, "binary_cycles"] - pl.loc[d, "binary_market"]
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "regimes.csv", index=False)
    groups = []
    for field in ("direction", "volatility", "activity"):
        for (mode, regime), g in df.groupby(["mode", field]):
            groups.append(
                dict(
                    mode=mode,
                    dimension=field,
                    regime=regime,
                    windows=len(g),
                    market=g.market.mean(),
                    cycles=g.cycles.mean(),
                    delta=g.delta.mean(),
                    binary_delta=g.binary_delta.mean(),
                )
            )
    summary = pd.DataFrame(groups)
    summary.to_csv(OUT / "regime_summary.csv", index=False)
    print(summary.round(2).to_string(index=False))
    cal = []
    for a in range(0, 41, 5):
        _, r, _ = replay(m, lambda *args: a, stamp(17), stamp(22), 5, 0)
        cal.append(dict(eta=a, **r))
    selected = max(cal, key=lambda x: x["net_pnl"])["eta"]
    assert selected == 35
    pd.DataFrame(cal).to_csv(OUT / "pilot_calibration.csv", index=False)


if __name__ == "__main__":
    main()
