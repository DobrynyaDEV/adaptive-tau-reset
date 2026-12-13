import unittest
from engine import Exit, WAIT, observation


class ExitTest(unittest.TestCase):
    def begin(self, action):
        s = Exit(lambda *args: action, 5)
        for t in (0, 0):
            s.step(observation(t, 3300))
        return s

    def test_return_and_second_exit(self):
        s = self.begin(5)
        for t, p in [(1, 3240), (3, 3230), (4, 3300), (5, 3240), (7, 3190)]:
            s.step(observation(t, p))
        self.assertEqual([e["outcome"] for e in s.events], ["return", "reset"])
        self.assertEqual(len(s.opens), 2)
        self.assertEqual(s.reentries, 1)

    def test_wait(self):
        s = self.begin(WAIT)
        for t in (1, 1800):
            s.step(observation(t, 3240))
        self.assertEqual(len(s.events), 1)
        self.assertEqual(len(s.opens), 1)
        s.step(observation(1801, 3240))
        self.assertEqual(len(s.opens), 2)

    def test_upper(self):
        s = self.begin(WAIT)
        s.step(observation(1, 3400))
        self.assertEqual(s.events, [])
        self.assertEqual(len(s.opens), 2)

    def test_jump(self):
        s = self.begin(5)
        s.step(observation(1, 3100))
        self.assertEqual(len(s.opens), 2)
        self.assertFalse(s.waiting)


from engine import DEST, Market, stamp, iso, LABELS
from walk import DAYS, OUT, split
from prepare import find_cycles, POOL
import pandas as pd
import numpy as np


class StudyTests(unittest.TestCase):
    def test_purge(self):
        df = pd.read_csv(DEST / "states.csv.gz")
        self.assertEqual(len(df), 997)
        self.assertTrue(np.isfinite(df[LABELS]).all().all())
        self.assertTrue((df[LABELS[0]] == 0).all())
        for d in DAYS:
            train, test = split(df, d)
            self.assertLessEqual(train.end_exclusive.max(), iso(stamp(d)))
            self.assertGreaterEqual(test.utc.min(), iso(stamp(d)))
            self.assertLessEqual(test.end_exclusive.max(), iso(stamp(d + 3)))
            self.assertFalse(set(train.index) & set(test.index))

    def test_causality(self):
        m = Market()
        times = dict(zip(m.blocks[:-1], m.times[:-1]))
        self.assertEqual(len(m.grid), 7489)
        for t, r in m.grid.items():
            if r["feature_max_block"] is not None:
                self.assertLess(times[r["feature_max_block"]], t)

    def test_cycles(self):
        a = dict(
            pool=POOL,
            log_index=1,
            token_in="X",
            token_out="Y",
            amount_in_raw="100",
            amount_out_raw="50",
        )
        b = dict(
            pool="other",
            log_index=2,
            token_in="Y",
            token_out="X",
            amount_in_raw="51",
            amount_out_raw="105",
        )
        self.assertEqual(len(find_cycles([a, b])), 1)
        self.assertFalse(find_cycles([a, dict(b, amount_in_raw="52")]))
        self.assertFalse(find_cycles([a, dict(b, pool=POOL)]))

    def test_ledger(self):
        r = pd.read_csv(OUT / "comparison.csv")
        self.assertEqual(len(r), 210)
        self.assertFalse(r.duplicated(["day", "strategy", "gas_unit", "slip_bp"]).any())
        np.testing.assert_allclose(r.equity - 10000, r.net_pnl)
        np.testing.assert_allclose(r.gas, r.gas_unit * (2 * r.resets + 1))
        np.testing.assert_allclose(
            r.swap_cost, r.turnover_usdc * (0.0005 + r.slip_bp / 10000)
        )

    def test_reproduction(self):
        s = pd.read_csv(OUT / "summary.csv").set_index("strategy")
        self.assertAlmostEqual(
            s.loc["cycles", "net_pnl"] - s.loc["market", "net_pnl"], -60.16785, places=4
        )
        self.assertAlmostEqual(
            s.loc["cycles", "continuous"] - s.loc["market", "continuous"],
            64.75747,
            places=4,
        )

    def test_expanding_windows(self):
        rows = pd.read_csv(OUT / "folds.csv")
        self.assertEqual(rows.day.tolist(), DAYS)
        self.assertEqual(rows.training.tolist(), [263, 433, 509, 795, 923])
        self.assertEqual(rows.test_states.sum(), 696)
        s = pd.read_csv(OUT / "summary.csv").set_index("strategy")
        self.assertAlmostEqual(s.loc["fixed20", "net_pnl"], -71.18278, places=4)

    def test_regime_cutoffs(self):
        r = pd.read_csv(OUT / "regimes.csv")
        self.assertEqual(len(r), 10)
        self.assertTrue((r.reference_end <= r["first"]).all())
        lag = r[r["mode"] == "lagged_24h"]
        self.assertEqual(lag.day.tolist(), DAYS)
        self.assertTrue((lag.end_exclusive == lag.day).all())

    def test_sensitivity(self):
        from sensitivity import DEFAULTS, GRID

        r = pd.read_csv(OUT / "sensitivity_folds.csv")
        comp = pd.read_csv(OUT / "comparison.csv").query(
            "day>0 and gas_unit==5 and slip_bp==0"
        )
        truth = comp.pivot(index="day", columns="strategy", values="net_pnl")
        for key, values in GRID.items():
            group = r[r.parameter == key]
            self.assertEqual(sorted(group.value.unique()), values)
            for value in values:
                rows = group[group.value == value]
                self.assertEqual(rows.day.tolist(), DAYS)
                if value == DEFAULTS[key]:
                    for name in ("market", "cycles"):
                        np.testing.assert_allclose(rows[name], truth[name], atol=1e-6)
                elif key != "depth":
                    data = pd.read_csv(DEST / "variants" / f"{key}_{value}.csv.gz")
                    hours = value if key == "hours" else DEFAULTS["hours"]
                    duration = pd.to_datetime(data.end_exclusive) - pd.to_datetime(
                        data.utc
                    )
                    self.assertTrue((duration == pd.Timedelta(hours=hours)).all())
                    self.assertTrue(np.isfinite(data[LABELS]).all().all())
                    for d, n in zip(rows.day, rows.training, strict=True):
                        self.assertEqual(len(split(data, d)[0]), n)

    def test_control_and_parameters(self):
        from engine import bounds

        ranges = [bounds(3305, tau)[2:] for tau in (3, 5, 7)]
        self.assertTrue(ranges[2][0] < ranges[1][0] < ranges[0][0])
        self.assertTrue(ranges[2][1] > ranges[1][1] > ranges[0][1])
        fixed = Exit(lambda *args: 20, 5)
        for t, p in [(0, 3305), (0, 3305), (1, 3200), (2, 3100)]:
            fixed.step(observation(t, p))
        self.assertTrue(fixed.waiting)
        self.assertEqual(len(fixed.opens), 1)
        fixed.step(observation(3, 3000))
        self.assertEqual(len(fixed.opens), 2)
        timed = Exit(lambda *args: WAIT, 5, wait=5)
        for t, p in [(0, 3305), (0, 3305), (1, 3200), (300, 3200)]:
            timed.step(observation(t, p))
        self.assertTrue(timed.waiting)
        timed.step(observation(301, 3200))
        self.assertEqual(len(timed.opens), 2)
