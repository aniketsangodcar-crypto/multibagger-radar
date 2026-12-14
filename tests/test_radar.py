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
