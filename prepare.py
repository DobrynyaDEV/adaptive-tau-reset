"""Recompute V3 features and replay observations from decoded transaction groups."""

import gzip, json, math, statistics, bisect
from decimal import Decimal
from collections import Counter, defaultdict
from datetime import datetime, timezone
from engine import FEE, DEST, stamp

POOL = "0x88e6a0c2ddd26feeb64f039a2c41296fcb3f5640"


def find_cycles(edges, max_hops=4):
    """All simple token cycles, no event reuse; include flat/loss-making cycles.

    All rotations are tested because the surplus can be in any cycle token.
    Deduplicate rotations while preserving alternative base-token assessments.
    """
    if not 2 <= max_hops <= 4:
        raise ValueError("max_hops must be 2..4")
    outgoing = defaultdict(list)
    for e in edges:
        outgoing[e["token_in"]].append(e)
    found = {}

    def walk(path, visited):
        first, last = path[0], path[-1]
        if last["token_out"] == first["token_in"]:
            if (
                len(path) >= 2
                and any(e["pool"] == POOL for e in path)
                and len({e["pool"] for e in path}) >= 2
            ):
                ids = tuple(e["log_index"] for e in path)
                key = min(ids[i:] + ids[:i] for i in range(len(ids)))
                item = found.setdefault(
                    key, {"event_cycle": list(key), "base_token_assessments": []}
                )
                item["base_token_assessments"].append(
                    {
                        "base_token": first["token_in"],
                        "event_order_by_token_flow": list(ids),
                        "input_raw": first["amount_in_raw"],
                        "output_raw": last["amount_out_raw"],
                        "gross_difference_raw": str(
                            int(last["amount_out_raw"]) - int(first["amount_in_raw"])
                        ),
                    }
                )
            return
        if len(path) >= max_hops or last["token_out"] in visited:
            return
        for nxt in outgoing[last["token_out"]]:
            if nxt["log_index"] in {e["log_index"] for e in path}:
                continue
            if abs(int(last["amount_out_raw"]) - int(nxt["amount_in_raw"])) > 1:
                continue
            walk(path + [nxt], visited | {last["token_out"]})

    for start in edges:
        walk([start], {start["token_in"]})
    cycles = list(found.values())
    for cycle in cycles:
        cycle["positive_gross_candidate"] = any(
            int(a["gross_difference_raw"]) > 0 for a in cycle["base_token_assessments"]
        )
        cycle["label"] = "amount_consistent_cycle_candidate"
    counts = Counter(index for c in cycles for index in c["event_cycle"])
    for cycle in cycles:
        cycle["shares_events_with_another_cycle"] = any(
            counts[i] > 1 for i in cycle["event_cycle"]
        )
    return cycles


def utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).isoformat()


def feature_rows(swaps, selected, start, end, initial_price):
    swaps = sorted(
        swaps, key=lambda s: (s["block_number"], s["transaction_index"], s["log_index"])
    )
    times = [s["block_timestamp"] for s in swaps]
    if times != sorted(times):
        raise ValueError("Non-monotonic timestamps")
    cycle_times = [
        s["block_timestamp"]
        for s in swaps
        if (s["transaction_hash"], s["log_index"]) in selected
    ]
    rows = []
    for cutoff in range(start, end + 1, 300):
        stop = bisect.bisect_left(times, cutoff)
        cycle_stop = bisect.bisect_left(cycle_times, cutoff)
        row = {
            "feature_cutoff_utc": utc(cutoff),
            "feature_max_block": swaps[stop - 1]["block_number"] if stop else None,
            "cycle_recency_at_cutoff_seconds": (
                cutoff - cycle_times[cycle_stop - 1] if cycle_stop else None
            ),
            "cycle_seen_since_period_start": bool(cycle_stop),
        }
        for minutes in (5, 30, 60):
            begin = cutoff - minutes * 60
            complete = begin >= start
            row[f"history_complete_{minutes}m"] = complete
            fields = (
                "swap_count",
                "transaction_count",
                "volume_usdc",
                "volume_imbalance",
                "return_pct",
                "swap_block_log_return_std",
                "cycle_tx_count",
                "cycle_swap_count",
                "cycle_volume_usdc",
                "cycle_volume_share",
            )
            if not complete:
                row.update({f"{f}_{minutes}m": None for f in fields})
                continue
            lo = bisect.bisect_left(times, begin)
            window = swaps[lo:stop]
            tagged = [
                s for s in window if (s["transaction_hash"], s["log_index"]) in selected
            ]
            volume = sum(
                (abs(Decimal(s["pool_delta_usdc"])) for s in window), Decimal(0)
            )
            buy = sum(
                (
                    abs(Decimal(s["pool_delta_usdc"]))
                    for s in window
                    if s["direction"] == "buy_weth"
                ),
                Decimal(0),
            )
            cycle_volume = sum(
                (abs(Decimal(s["pool_delta_usdc"])) for s in tagged), Decimal(0)
            )
            anchor = (
                float(swaps[lo - 1]["price_after_usdc_per_weth"])
                if lo
                else initial_price
            )
            closes = {}
            for s in window:
                closes[s["block_number"]] = float(s["price_after_usdc_per_weth"])
            prices = [anchor, *closes.values()]
            returns = [math.log(b / a) for a, b in zip(prices, prices[1:])]
            values = [
                len(window),
                len({s["transaction_hash"] for s in window}),
                str(volume),
                float((2 * buy - volume) / volume) if volume else None,
                (prices[-1] / anchor - 1) * 100,
                statistics.stdev(returns) if len(returns) >= 2 else None,
                len({s["transaction_hash"] for s in tagged}),
                len(tagged),
                str(cycle_volume),
                float(cycle_volume / volume) if volume else None,
            ]
            row.update({f"{f}_{minutes}m": v for f, v in zip(fields, values)})
        rows.append(row)
    return rows


def aggregate_swap_fees(rows):
    """Estimate gross pool fees in USDC using INPUT amounts, not output volume.

    Fees paid in WETH are marked at the block's final price. Active liquidity
    at the final swap is a proxy for liquidity during the block, not exact
    reconstruction of tick crossings, Mint/Burn changes or fee growth.
    """
    price = float(rows[-1]["price_after_usdc_per_weth"])
    input_usdc = sum(max(float(r["pool_delta_usdc"]), 0.0) for r in rows)
    input_weth = sum(max(float(r["pool_delta_weth"]), 0.0) for r in rows)
    liquidity = int(rows[-1]["active_liquidity_after_raw"], 16)
    if liquidity <= 0:
        raise RuntimeError("Нет положительной активной ликвидности для оценки комиссий")
    return {"fees": FEE * (input_usdc + input_weth * price), "liquidity": liquidity}


def main():
    first, tick, last = json.loads((DEST / "boundary.json").read_text())
    selected = set()
    swaps = []
    blocks = defaultdict(list)
    count = 0
    with gzip.open(DEST / "events.jsonl.gz", "rt") as f:
        for i, line in enumerate(f):
            rows, edges = json.loads(line)
            for s in rows:
                s["transaction_hash"] = i  # anonymous group ID
                swaps.append(s)
                blocks[s["block_number"]].append(s)
            by_id = {e["log_index"]: e for e in edges}
            for c in find_cycles(edges):
                count += 1
                selected.update(
                    (i, k) for k in c["event_cycle"] if by_id[k]["pool"] == POOL
                )
    assert (i + 1, len(swaps), count) == (146870, 150654, 817)
    assert selected <= {(s["transaction_hash"], s["log_index"]) for s in swaps}
    grid = feature_rows(swaps, selected, stamp(1), stamp(27), first[1])
    points = [first]
    ticks = {first[2]: tick}
    fees = {}
    for b in sorted(blocks):
        group = sorted(blocks[b], key=lambda s: s["log_index"])
        r = group[-1]
        points.append([r["block_timestamp"], r["price_after_usdc_per_weth"], b])
        ticks[b] = r["tick_after"]
        fees[b] = aggregate_swap_fees(group)
    points.append([stamp(27), points[-1][1], last])
    ticks[last] = ticks[points[-2][2]]
    result = [
        points,
        ticks,
        fees,
        dict(zip(range(stamp(1), stamp(27) + 1, 300), grid, strict=True)),
    ]
    data = json.dumps(result, separators=(",", ":"))
    path = DEST / "market.json.gz"
    if path.exists():
        with gzip.open(path, "rt") as f:
            saved = json.load(f)
        for k, (a, b) in enumerate(zip(saved, json.loads(data))):
            if a != b:
                print(k, len(a), len(b))
                if isinstance(a, dict):
                    print(
                        next(
                            (
                                (i, a.get(i), b.get(i))
                                for i in a
                                if a.get(i) != b.get(i)
                            ),
                            None,
                        )
                    )
                raise ValueError("Snapshot mismatch")
    else:
        with gzip.open(path, "wt") as f:
            f.write(data)
    print("Verified", len(points) - 2, "swap blocks and", len(grid), "feature cutoffs")


if __name__ == "__main__":
    main()
