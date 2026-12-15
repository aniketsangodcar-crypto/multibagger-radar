"""Daily closes for the radar's top stocks and the paper holdings, so each stock's
price chart runs up to today. Runs with the twice-daily paper check.

Writes docs/data/daily/<SYMBOL>.json: {"symbol", "updated", "prices": [[YYYY-MM-DD, close], ...]}
covering roughly the last 13 months (older history comes from the radar's monthly closes).
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta

from common import IST, ROOT
from paper import closes, yahoo_ticker

OUT = ROOT / "docs" / "data" / "daily"


def symbols() -> dict[str, str]:
    """symbol -> Yahoo ticker for the latest radar's top list and the paper holdings."""
    latest = json.loads((ROOT / "docs" / "data" / "latest.json").read_text())
    syms = {r["symbol"]: yahoo_ticker(r["symbol"]) for r in latest.get("radar", [])}
    port = ROOT / "docs" / "data" / "paper" / "portfolio.json"
    if port.exists():
        for h in json.loads(port.read_text())["holdings"]:
            if not str(h.get("ticker", "")).startswith("NSE:"):
                syms[h["symbol"]] = h.get("ticker") or yahoo_ticker(h["symbol"])
    return syms


def main(days: int = 400):
    syms = symbols()
    start = (datetime.now(IST) - timedelta(days=days)).strftime("%Y-%m-%d")
    px = closes(sorted(set(syms.values())), start)
    OUT.mkdir(parents=True, exist_ok=True)
    now, done = datetime.now(IST).isoformat(timespec="minutes"), 0
    for sym, t in syms.items():
        ser = px.get(t)
        if not ser:
            continue
        (OUT / f"{sym}.json").write_text(json.dumps(
            {"symbol": sym, "ticker": t, "updated": now,
             "prices": [[d, round(v, 2)] for d, v in sorted(ser.items())]}, separators=(",", ":")))
        done += 1
    print(f"Daily prices: {done} of {len(syms)} stocks written")


if __name__ == "__main__":
    main()
