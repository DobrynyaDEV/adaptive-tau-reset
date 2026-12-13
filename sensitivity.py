"""One-factor-at-a-time sensitivity. No setting is selected on test PnL."""

import argparse
import pandas as pd
from engine import dataset
from walk import Market, DEST, OUT, DAYS, BASE, FULL, fit, policy, split, replay, stamp

DEFAULTS = dict(tau=5, wait=30, hours=6, depth=3)
GRID = dict(tau=[3, 5, 7], wait=[5, 15, 30, 60], hours=[1, 3, 6, 12], depth=[2, 3, 5])
ROOT_LABELS = DEST / "variants"


def variant(parameter, value, rebuild=False):
    config = {**DEFAULTS, parameter: value}
    depth = config.pop("depth")
    m = Market(**config)
    if parameter == "depth" or DEFAULTS[parameter] == value:
        path = DEST / "states.csv.gz"
    else:
        path = ROOT_LABELS / f"{parameter}_{value}.csv.gz"
    if not path.exists() or (rebuild and path.parent == ROOT_LABELS):
        tmp = path.with_name(path.stem + ".part.gz")
        dataset(m, tmp)
        tmp.replace(path)
    rows = pd.read_csv(path)
    assert (
        (
            pd.to_datetime(rows.end_exclusive) - pd.to_datetime(rows.utc)
        ).dt.total_seconds()
        == m.horizon
    ).all()
    result = []
    for d in DAYS:
        train, _ = split(rows, d)
        scores = {}
        for name, cols in [("market", BASE), ("cycles", FULL)]:
            p = policy(m, fit(train, cols, depth=depth), cols)
            scores[name] = replay(m, p, stamp(d), stamp(d + 3), 5, 0)[1]["net_pnl"]
        result.append(
            dict(
                parameter=parameter,
                value=value,
                day=d,
                training=len(train),
                **scores,
                delta=scores["cycles"] - scores["market"],
            )
        )
    print(parameter, value, len(rows), "completed", flush=True)
    return result


def main(rebuild=False):
    ROOT_LABELS.mkdir(exist_ok=True)
    cases = [(k, v) for k, values in GRID.items() for v in values]
    frame = pd.DataFrame([row for k, v in cases for row in variant(k, v, rebuild)])
    frame.to_csv(OUT / "sensitivity_folds.csv", index=False)
    summary = frame.groupby(["parameter", "value"], as_index=False).agg(
        market=("market", "mean"),
        cycles=("cycles", "mean"),
        delta=("delta", "mean"),
        wins=("delta", lambda x: (x > 0.005).sum()),
        losses=("delta", lambda x: (x < -0.005).sum()),
    )
    summary.to_csv(OUT / "sensitivity.csv", index=False)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    main(parser.parse_args().rebuild)
