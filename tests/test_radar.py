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
