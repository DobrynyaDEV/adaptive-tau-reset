"""Optional cross-check of V2 endpoints via public Ethereum eth_call."""

import json, subprocess
from pathlib import Path
from datetime import datetime, timezone


def stamp(day):
    return int(datetime(2025, 1, day, tzinfo=timezone.utc).timestamp())


DATA = Path(__file__).parent / "data"
PAIR = "0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc"
URLS = [
    "https://eth.merkle.io",
    "https://rpc.mevblocker.io",
    "https://eth-pokt.nodies.app",
    "https://eth.drpc.org",
    "https://eth-mainnet.public.blastapi.io",
]


def request(url, calls):
    if len(calls) > 1:
        return request(url, calls[:1]) + request(url, calls[1:])
    payload = [
        dict(
            jsonrpc="2.0",
            id=i,
            method="eth_call",
            params=[dict(to=PAIR, data="0x" + selector), hex(b)],
        )
        for i, (b, selector) in enumerate(calls)
    ]
    raw = subprocess.check_output(
        [
            "curl",
            "-sS",
            "--max-time",
            "8",
            url,
            "-H",
            "Content-Type: application/json",
            "--data",
            json.dumps(payload[0]),
        ]
    )
    response = [json.loads(raw)]
    if not isinstance(response, list) or len(response) != len(calls):
        raise ValueError(str(response)[:160])
    if any("error" in r for r in response):
        raise ValueError(str(next(r["error"] for r in response if "error" in r))[:200])
    results = {r["id"]: r["result"] for r in response}
    return [results[i] for i in range(len(calls))]


def fetch(url, bs):
    data = request(url, [(b, s) for b in bs for s in ("0902f1ac", "18160ddd")])
    rows = []
    for b, r, s in zip(bs, data[::2], data[1::2], strict=True):
        if len(r) != 194 or len(s) != 66:
            raise ValueError("Bad ABI")
        u, w, last, supply = (
            int(r[2:66], 16),
            int(r[66:130], 16),
            int(r[130:], 16),
            int(s, 16),
        )
        if min(u, w, supply) <= 0 or not stamp(11) < last < stamp(27):
            raise ValueError("Bad state")
        rows.append(
            dict(
                pair=PAIR,
                block=b,
                usdc_raw=u,
                weth_raw=w,
                supply_raw=supply,
                last_sync=last,
            )
        )
    return rows


if __name__ == "__main__":
    cache = {r["block"]: r for r in json.loads((DATA / "v2.json").read_text())}
    path = DATA / "v2_bounds.json"
    if path.exists():
        cache.update({r["block"]: r for r in json.loads(path.read_text())})
    rows = []
    for d, b in json.loads((DATA / "blocks.json").read_text()).items():
        if b not in cache:
            for url in URLS[1:] + URLS[:1]:
                try:
                    row = fetch(url, [b])[0]
                    if not stamp(int(d)) - 3600 < row["last_sync"] < stamp(int(d)):
                        raise ValueError("stale")
                    cache[b] = dict(**row, source=url)
                    break
                except (ValueError, subprocess.SubprocessError, KeyError) as err:
                    print(err)
        rows.append(cache[b])
        print(d, b, cache[b]["source"], flush=True)
    path.write_text(json.dumps(rows, indent=2))
