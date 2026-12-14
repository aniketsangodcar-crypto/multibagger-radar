"""Paper portfolio: Rs 1 lakh in each of a frozen radar top 10, tracked daily.

  python scripts/paper.py                     # update prices and history
  python scripts/paper.py --create 2026-12-14 # freeze today's radar top 10 as a new portfolio

docs/data/paper/portfolio.json holds the holdings (buy price and quantity are filled in from
the close on the buy date the first time the job runs after it). docs/data/paper/history.json
holds the daily value of the portfolio and of the two benchmarks, each starting at the same
amount invested.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timedelta

from common import IST, ROOT

PAPER = ROOT / "docs" / "data" / "paper"
PORT = PAPER / "portfolio.json"
HIST = PAPER / "history.json"
BENCH = {"Nifty 50": "^NSEI", "Nifty Smallcap 250": "NIFTYSMLCAP250.NS"}
PER_STOCK = 100_000


def yahoo_ticker(symbol: str) -> str:
    return f"{symbol}.BO" if str(symbol).isdigit() else f"{symbol}.NS"


def create(date: str, n: int = 10):
    latest = json.loads((ROOT / "docs" / "data" / "latest.json").read_text())
    picks = latest["radar"][:n]
    port = {"name": f"Radar top {n} · {date}", "created": date, "buy_date": date,
            "per_stock": PER_STOCK, "rules_hash": latest.get("rules_hash"), "radar_run": latest.get("date"),
            "holdings": [{"symbol": p["symbol"], "name": p["name"], "ticker": yahoo_ticker(p["symbol"]),
                          "radar_score": p["score"], "buy_price": None, "qty": None, "cash": None}
                         for p in picks],
            "benchmarks": {k: {"ticker": t, "buy_price": None} for k, t in BENCH.items()}}
    PAPER.mkdir(parents=True, exist_ok=True)
    PORT.write_text(json.dumps(port, indent=2))
    print(f"Created {port['name']}: " + ", ".join(h["symbol"] for h in port["holdings"]))


def closes(tickers, start):
    import yfinance as yf
    df = yf.download(tickers, start=start, interval="1d", auto_adjust=False, progress=False,
                     group_by="ticker", threads=True)
    out = {}
    for t in tickers:
        try:
            s = (df[t]["Close"] if len(tickers) > 1 else df["Close"]).dropna()
        except KeyError:
            continue
        out[t] = {d.strftime("%Y-%m-%d"): float(v) for d, v in s.items() if not math.isnan(float(v))}
    return out


def nse_closes(symbols, start):
    """Fallback: daily closes from the NSE bhavcopy for symbols Yahoo can't price."""
    import io, zipfile
    import pandas as pd
    from data_sources import _get, make_session
    sess, out = make_session(), {s: {} for s in symbols}
    d, end = datetime.fromisoformat(start), datetime.now(IST).replace(tzinfo=None)
    while d <= end:
        if d.weekday() < 5:
            r = _get(sess, "https://nsearchives.nseindia.com/content/cm/"
                     f"BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip", retries=1)
            if r is not None and r.ok and r.content.startswith(b"PK"):
                with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                    df = pd.read_csv(z.open(z.namelist()[0]))
                df = df[df["TckrSymb"].isin(symbols) & df["SctySrs"].isin(["EQ", "BE", "BZ", "SM", "ST"])]
                for sym, c in zip(df["TckrSymb"], df["ClsPric"]):
                    out[sym][d.strftime("%Y-%m-%d")] = float(c)
        d += timedelta(days=1)
    return out


def first_on_or_after(series: dict, date: str):
    for d in sorted(series):
        if d >= date:
            return d, series[d]
    return None, None


def update():
    port = json.loads(PORT.read_text())
    tickers = [h["ticker"] for h in port["holdings"] if not h["ticker"].startswith("NSE:")] + \
              [b["ticker"] for b in port["benchmarks"].values()]
    start = (datetime.fromisoformat(port["buy_date"]) - timedelta(days=3)).strftime("%Y-%m-%d")
    px = closes(tickers, start)
    missing = [h for h in port["holdings"] if not px.get(h["ticker"])]
    if missing:
        nse = nse_closes([h["symbol"] for h in missing if not h["symbol"].isdigit()], start)
        for h in missing:
            if nse.get(h["symbol"]):
                h["ticker"] = "NSE:" + h["symbol"]
                px[h["ticker"]] = nse[h["symbol"]]
    tickers = [h["ticker"] for h in port["holdings"]] + [b["ticker"] for b in port["benchmarks"].values()]

    # fill purchases at the buy-date close (or the first trading day after)
    for h in port["holdings"]:
        if h["buy_price"] is None and px.get(h["ticker"]):
            d, p = first_on_or_after(px[h["ticker"]], port["buy_date"])
            if p:
                h["buy_price"], h["bought_on"] = round(p, 4), d
                h["qty"] = int(port["per_stock"] // p)
                h["cash"] = round(port["per_stock"] - h["qty"] * p, 2)
    for name, b in port["benchmarks"].items():
        if b["buy_price"] is None and px.get(b["ticker"]):
            d, p = first_on_or_after(px[b["ticker"]], port["buy_date"])
            if p:
                b["buy_price"], b["bought_on"] = round(p, 4), d

    # daily history from the buy date
    invested = port["per_stock"] * len(port["holdings"])
    days = sorted({d for t in tickers for d in px.get(t, {}) if d >= port["buy_date"]})
    last = {}
    hist = []
    for d in days:
        for t in tickers:
            if d in px.get(t, {}):
                last[t] = px[t][d]
        val = 0.0
        for h in port["holdings"]:
            if h["buy_price"] is None:
                val += port["per_stock"]                      # not bought yet: still cash
            else:
                val += h["qty"] * last.get(h["ticker"], h["buy_price"]) + h["cash"]
        row = {"date": d, "portfolio": round(val, 2)}
        for name, b in port["benchmarks"].items():
            if b["buy_price"]:
                row[name] = round(invested * last.get(b["ticker"], b["buy_price"]) / b["buy_price"], 2)
        hist.append(row)

    for h in port["holdings"]:
        p = (px.get(h["ticker"]) or {})
        if p:
            d = max(p)
            h["last_price"], h["last_date"] = round(p[d], 2), d
        if h["buy_price"] and h.get("last_price"):
            h["value"] = round(h["qty"] * h["last_price"] + h["cash"], 2)
            h["pnl"] = round(h["value"] - port["per_stock"], 2)
            h["pnl_pct"] = round(h["pnl"] / port["per_stock"] * 100, 2)
    port["updated"] = datetime.now(IST).isoformat(timespec="seconds")
    port["invested"] = invested
    port["value"] = hist[-1]["portfolio"] if hist else invested
    PORT.write_text(json.dumps(port, indent=2))
    HIST.write_text(json.dumps(hist, separators=(",", ":")))
    print(f"{port['name']}: value Rs {port['value']:,.0f} on {hist[-1]['date'] if hist else '-'}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--create", metavar="DATE")
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args(argv)
    if a.create:
        create(a.create, a.n)
        return 0
    if not PORT.exists():
        print("No paper portfolio yet (use --create DATE)")
        return 0
    update()
    return 0


if __name__ == "__main__":
    sys.exit(main())
