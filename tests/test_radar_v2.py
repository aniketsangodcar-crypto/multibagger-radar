import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pandas as pd
import radar_v2 as v
import radar_v2_paper as p

L = [f"Mar {y}" for y in range(2017, 2027)]


def company(np_, sales=None, **k):
    sales = sales or [1000] * 10
    r = {"pl": {"labels": L, "sales": sales, "net_profit": np_, "opm": [10] * 10, "eps": [x / 10 for x in np_], "pbt": np_, "interest": [0] * 10},
         "bs": {"labels": L, "equity_capital": [10] * 10, "reserves": [490] * 10, "borrowings": [100] * 10, "total_assets": [800] * 10,
                "other_assets": [300] * 10, "other_liabilities": [200] * 10},
         "cf": {"labels": L, "cfo": [70] * 10, "cfi": [0] * 10}}
    for key, val in k.items(): r["bs" if key in r["bs"] else "cf"][key] = val
    return r


def test_peak_profit_is_normalised_and_flagged():
    a = v.accounts(company([50] * 9 + [150]), 9, 5, 10)
    assert a["np"] == 150 and abs(a["normal"] - 60) < 1e-6        # 6% average margin x 1,000 sales
    d = v.score(pd.DataFrame([{"symbol": s, "surprise": x, **v.row(b, {"mom6_adj": 1, "mom12_adj": 1}, 1000, x)}
                              for s, b, x in (("PEAK", a, 9), ("CALM", v.accounts(company([60] * 10), 9, 5, 10), 0))]), v.rules()).set_index("symbol")
    assert d.at["PEAK", "peak"] and d.at["PEAK", "improve"] <= .5 and not d.at["CALM", "peak"]


def test_fscore_and_exclusions():
    r = v.rules()
    good = v.accounts(company([50] * 9 + [60], sales=[1000] * 9 + [1100]), 9, 5, 10)
    assert good["fscore"] >= 7 and v.excluded(good, None, r) is None
    assert "debt" in v.excluded(v.accounts(company([50] * 10, borrowings=[900] * 10), 9, 5, 10), None, r)
    assert "cash" in v.excluded(v.accounts(company([50] * 10, cfo=[70] * 7 + [-90] * 3), 9, 5, 10), None, r)
    assert "pledged" in v.excluded(good, 35, r)
    assert v.accounts(company([50] * 10), 3, 5, 10) is None       # under five years: nothing invented


def test_surprise_needs_the_same_quarter_last_year():
    from datetime import datetime
    q = {"labels": ["Sep 2025", "Dec 2025", "Mar 2026", "Jun 2026", "Sep 2026"], "net_profit": [10, 11, 12, 13, 20]}
    assert v.surprise_of(q, 1000, datetime(2026, 12, 23)) == (1.0, "Sep 2026")
    assert v.surprise_of({"labels": q["labels"][1:], "net_profit": q["net_profit"][1:]}, 1000, datetime(2026, 12, 23)) == (None, None)
    assert v.surprise_of(q, 1000, datetime(2027, 8, 1)) == (None, None)


def stock(s, rank, ind="A", new=True): return {"symbol": s, "rank": rank, "industry": ind, "name": s, "new_buy": new}


def test_review_rules():
    r = v.rules()
    assert v.review_due(None, "2026-12-23", r) and not v.review_due("2026-12-23", "2027-02-16", r) and v.review_due("2026-12-23", "2027-02-17", r)
    st = [stock(f"S{i}", i, "ABCDEFGH"[i % 8]) for i in range(1, 101)]
    o = v.decide({"holdings": {}}, {"date": "d", "stocks": st, "excluded_held": {}}, r)
    assert len(o["buys"]) == 25
    one = v.decide({"holdings": {}}, {"date": "d", "stocks": [stock(f"S{i}", i) for i in range(1, 60)], "excluded_held": {}}, r)
    assert len(one["buys"]) == 5                                   # industry cap
    held = {k: {"industry": "Z"} for k in ("S10", "S90", "BAD", "GONE")}
    o = v.decide({"holdings": held}, {"date": "d", "stocks": st, "excluded_held": {"BAD": "debt"}}, r)
    assert set(o["sells"]) == {"S90", "BAD"} and "GONE" in o["notes"] and len(o["buys"]) == 23


def test_ledger_costs_split_dividend_and_next_day_fill():
    r = v.rules(); s = p.new_state(r); days = ["2026-12-23", "2026-12-24", "2026-12-28", "2026-12-29"]
    names = [f"S{i}" for i in range(25)]
    px = {n: {d: (100.0, 0, 0) for d in days} for n in names}
    px["S0"]["2026-12-28"] = (60.0, 2.0, 1.0); px["S0"]["2026-12-29"] = (60.0, 0, 0)
    for b in p.BENCH: px[b] = {d: (100.0 + i, 0, 0) for i, d in enumerate(days)}
    s["orders"] = {"date": days[0], "sells": {}, "buys": list(names), "notes": {}}
    p.update(s, px, r, {})
    assert s["started"] == "2026-12-24" and len(s["holdings"]) == 25 and s["orders"] is None and s["cash"] >= 0
    q = s["trades"][0]["qty"]; assert s["holdings"]["S0"]["qty"] == 2 * q
    want = 1_000_000 - s["costs"] + 2 * q * 1 + 2 * q * 60 - q * 100
    assert abs(s["history"][-1]["v2"] - want) < .1 and abs(s["costs"] - 25 * q * .5) < .1
    assert s["history"][0]["Nifty 50"] == 1_000_000
    before = len(s["history"]); p.update(s, px, r, {}); assert len(s["history"]) == before
    s["orders"] = {"date": "2026-12-29", "sells": {"S1": "rank fell to 90"}, "buys": ["NEW"], "notes": {}}
    for n in px: px[n]["2026-12-30"] = (px[n]["2026-12-29"][0], 0, 0)
    px["NEW"] = {"2026-12-30": (50.0, 0, 0)}
    p.update(s, px, r, {}); assert "S1" not in s["holdings"] and "NEW" in s["holdings"] and s["cash"] >= -1e-6


def test_version_1_is_untouched():
    import yaml, prereg
    assert prereg.status(yaml.safe_load(prereg.RULES.read_text()))["frozen"]
