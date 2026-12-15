import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_radar_point_in_time():
    from radar_features import annual_index, features_at
    rec = {"pl": {"labels": ["Mar 2017", "Mar 2018", "Mar 2019", "Mar 2020"],
                  "sales": [100, 120, 150, 200], "net_profit": [10, 12, 16, 22], "opm": [15, 16, 17, 18],
                  "pbt": [13, 16, 21, 29], "interest": [1, 1, 1, 1]},
           "bs": {"labels": ["Mar 2017", "Mar 2018", "Mar 2019", "Mar 2020"], "equity_capital": [5] * 4,
                  "reserves": [45, 55, 70, 90], "borrowings": [10] * 4, "total_assets": [80, 90, 110, 140]}}
    assert annual_index(rec, 2019) == 2          # July 2019 knows FY Mar 2019, not FY 2020
    dec = {"pl": {"labels": ["Dec 2018", "Dec 2019"]}}
    assert annual_index(dec, 2019) == 0          # Dec 2019 results not public by July 2019
    f = features_at(rec, 2020, 440.0)
    assert round(f["sales_cagr3"], 1) == 26.0 and f["earn_yield"] == 5.0 and f["_years"] == 4


def test_radar_demo_finds_the_pattern():
    import radar
    assert radar.main(["--demo"]) == 0


def _rec(ec, eps, npf):
    L = ["Mar 2018", "Mar 2019", "Mar 2020", "Mar 2021"]
    return {"pl": {"labels": L, "net_profit": npf, "eps": eps},
            "bs": {"labels": L, "equity_capital": ec}}


def test_dilution_factor_cases():
    from radar_features import dilution_factor
    # fresh issue: shares double, capital doubles -> 2x dilution
    assert dilution_factor(_rec([10, 10, 20, 20], [5, 5, 5, 5], [50, 50, 100, 100]), 2019) == 2.0
    # 1:2 split with unrestated EPS: capital unchanged -> no dilution
    assert dilution_factor(_rec([10, 10, 10, 10], [5, 5, 2.5, 2.5], [50, 50, 50, 50]), 2019) == 1.0
    # bonus with restated EPS: implied shares unchanged -> no dilution
    assert dilution_factor(_rec([10, 10, 20, 20], [2.5, 2.5, 2.5, 2.5], [50, 50, 50, 50]), 2019) == 1.0


def test_walk_forward_never_trains_on_unknown_outcomes():
    import json
    import radar
    assert radar.main(["--demo"]) == 0
    d = json.loads((radar.OUT_DIR / "latest.json").read_text())
    h = d["settings"]["horizon_years"]
    for e in d["backtest"]["test"]:
        # the factor model learns nothing; the learned model may only use finished years
        assert (e["trained_on"] or d["backtest"]["model"] == "factor") and \
            all(v + h <= e["vintage"] for v in e["trained_on"])
        assert e["random_hit_lo"] <= e["random_hit_hi"] and -1 <= e["rank_ic"] <= 1
    assert d["backtest"]["compare"], "old learned model should be run alongside for comparison"
    assert d["universe"]["backtest_delisted"] > 0


def test_soft_flags_penalise_but_do_not_veto():
    import radar
    q = {"min_roce": 15, "min_roe": 12, "min_sales_cagr3": 8, "min_pat_cagr3": 0, "min_cfo_pat3": 0.5,
         "max_de": 1, "min_promoter": 30, "max_dilution3": 30, "soft": ["promoter", "dilution3"]}
    f = {"roce": 20, "roe": 18, "sales_cagr3": 15, "pat_cagr3": 10, "cfo_pat3": 0.9, "de": 0.2,
         "promoter": 20, "dilution3": 50}
    assert radar.quality_ok(f, q) and radar.soft_flags(f, q) == 2
    assert not radar.quality_ok(f, {**q, "soft": []})


def test_factor_groups_weigh_equally():
    import radar
    m = radar.FactorModel({"a": ["x", "y"], "b": ["z"]}, {"x": 1, "y": 1, "z": -1}, ["x", "y", "z"], 0.05)
    assert m.weights == {"x": 0.25, "y": 0.25, "z": 0.5} and m.coef_[0][2] == -0.5


# ---------------------------------------------------------------- no look-ahead
def _cut(rec, year):
    """The record exactly as it could have been seen on 1 July of `year`: annual columns and
    shareholding quarters up to March of that year, nothing later."""
    import copy
    from radar_features import MONTHS, _year
    r = copy.deepcopy(rec)
    for k, block in r.items():
        if isinstance(block, dict) and "labels" in block:
            keep = [i for i, l in enumerate(block["labels"])
                    if _year(l) is not None and (_year(l), MONTHS.get(l[:3], 3)) <= (year, 3)]
            for kk, v in block.items():
                if isinstance(v, list):
                    block[kk] = [v[i] for i in keep if i < len(v)]
    return r


def test_features_identical_on_data_cut_off_at_decision_date():
    """Recompute every feature from data truncated at each decision date; any difference
    means the backtest saw the future. Shares outstanding (market cap / price) is passed in
    the same way to both, as it is a fact of that date restated in today's share units."""
    import math
    import radar
    from radar_demo import demo_data
    from radar_features import features_at
    records, P, _ = demo_data(n=150)
    for sym, rec in list(records.items())[:60]:           # quarterly shareholding, like the live data
        rec["promoter_hist"] = {"labels": [f"{m} {y}" for y in range(2015, 2027) for m in ("Mar", "Jun", "Sep", "Dec")],
                                "values": [40 + (hash((sym, i)) % 30) for i in range(48)]}
    checked = 0
    for year in range(2017, 2024):
        t0 = f"{year}-06"
        for sym, rec in records.items():
            ser = P["series"].get(sym)
            p0 = radar.price_at(ser, t0, back=1)
            if not p0:
                continue
            m = radar.mcap_then(rec, year, p0, radar.latest_price(ser)[0])
            p12 = radar.price_at(ser, f"{year - 1}-06")
            full = features_at(rec, year, m, p0, p12, series=ser, ym=t0)
            cut_ser = {k: v for k, v in (ser or {}).items() if k <= t0}
            cut = features_at(_cut(rec, year), year, m, p0, p12, series=cut_ser, ym=t0)
            assert (full is None) == (cut is None), (sym, year)
            if full is None:
                continue
            for k in full:
                a, b = full[k], cut.get(k)
                same = a == b or (isinstance(a, float) and isinstance(b, float) and math.isclose(a, b, rel_tol=1e-9))
                assert same, f"{sym} {year}: '{k}' differs ({a} with all data vs {b} cut at decision date)"
            checked += 1
    assert checked > 300


# ---------------------------------------------------------------- costs and pre-registration
def test_net_multiple_takes_costs_then_tax_on_gains_only():
    import radar
    c = {"round_trip_pct": 1.0, "ltcg_tax_pct": 12.5}
    assert abs(radar.net_multiple(2.0, c) - (1 + (1.98 - 1) * 0.875)) < 1e-12
    assert abs(radar.net_multiple(0.5, c) - 0.495) < 1e-12      # a loss: costs, no tax


def test_vintages_only_include_known_outcomes():
    from datetime import date
    import prereg
    rr = {"backtest": {"vintages_from": 2017, "horizon_years": 3}}
    assert prereg.vintages(rr, date(2027, 6, 30))[-1] == 2023
    assert prereg.vintages(rr, date(2027, 7, 1))[-1] == 2024


def test_holdout_is_written_once_and_never_overwritten(tmp_path, monkeypatch):
    import prereg
    monkeypatch.setattr(prereg, "HOLDOUT", tmp_path / "holdout.json")
    st = {"holdout_vintages": [2024], "pick_hash": "abc", "frozen": True}
    prereg.lock_holdout([{"vintage": 2023, "x": 1}, {"vintage": 2024, "x": 1}], st, "2027-07-02")
    h = prereg.lock_holdout([{"vintage": 2024, "x": 99}], {**st, "frozen": False}, "2027-08-01")
    assert list(h["vintages"]) == ["2024"]                       # 2023 was seen, never a holdout
    assert h["vintages"]["2024"]["x"] == 1 and h["vintages"]["2024"]["clean"] is True


def test_rules_match_preregistration():
    """Changing what decides the picks needs an explicit re-registration with a reason:
    python scripts/prereg.py --register "why". That keeps a visible record of every change."""
    import yaml
    import prereg
    rr = yaml.safe_load(prereg.RULES.read_text())
    cur = prereg.current()
    assert cur, "no pre-registration yet"
    assert prereg.pick_hash(rr) == cur["pick_hash"], "picking rules changed since registration - re-register"
