> **Moved.** This tool now lives in [wave-screener](https://github.com/aniketsangodcar-crypto/wave-screener/tree/main/tools/radar) and at https://aniketsangodcar-crypto.github.io/wave-screener/radar/. This repo is kept for its history.

# Multibagger Radar (India)

Finds listed Indian companies that look **today** the way past multibaggers looked **before** their run — and shows how well that has worked on years it never saw.

> **Educational content only. Not SEBI-registered investment advice. Do your own research before investing.**

**Dashboard:** https://aniketsangodcar-crypto.github.io/multibagger-radar/

## What it does (every 15 days, ~5 hours on GitHub Actions)

1. **Full scan** – refreshes Screener.in fundamentals for every NSE + BSE stock (10–12 years of P&L, balance sheet, cash flow, ROCE, promoter holding) and 12+ years of monthly prices from Yahoo Finance.
2. **Rebuilds the past** – for each 1 July from 2017 to 2023 it computes 20 traits per company using **only results public by then**: size, P/E, P/B, ROCE and its trend, ROE, sales and profit growth, acceleration, margins and their trend, debt, cash conversion, free cash flow, share dilution, promoter stake, asset turnover, interest cover, growth-for-the-price and 12-month momentum.
3. **Learns, then is tested in real time** – a logistic model on percentile-ranked traits learns which traits came before a **3× rise within 3 years**. Walk-forward: each test year (2020–2023) is scored by a model trained only on years whose outcome was already known by then. The page reports hit rate vs picking at random.
4. **Today's radar** – refits on all years and scores every company that passes the gates (profitable, ₹100–10,000 Cr market cap, debt/equity < 1.5). Top 50 on the page and Telegram; every scored stock is searchable, with a deep-dive (12 facts, 7 charts, all 20 traits, past radar scores).

## Run it

| How | What |
|---|---|
| Automatic | 02:00 IST on the 2nd and 17th of each month |
| Actions tab → *Multibagger Radar* → Run workflow | choose stock limit, fetch minutes, Telegram |
| Edit `.github/radar-trigger` | `"<limit> <fetch_minutes> [telegram]"`, e.g. `0 300 telegram` = full run |
| Locally | `pip install -r requirements.txt` then `python scripts/radar.py --demo` (offline) or `python scripts/radar.py --limit 300` |

Settings live in `rules/radar_rules.yaml` (vintages, horizon, target multiple, gates, model strength).

## Secrets (optional)

`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` — for the top-10 message. Settings → Actions → General → Workflow permissions must be **Read and write**; Settings → Pages → *Deploy from branch* `main` `/docs`.

## Bias controls

| Bias | Control | Status |
|---|---|---|
| Look-ahead | only results for years ending by 31 March are used at each 1 July | handled |
| Learning from the future | walk-forward: train only on outcomes known at the test date | handled |
| Survivorship | delisted + suspended BSE companies added; stopping trading counts as a miss unless already at target | partly (only where data survives) |
| Dilution | past market cap corrected for shares issued since (split/bonus not mistaken for dilution) | handled |
| Untradeable stocks | median monthly traded value ≥ ₹2 Cr before each date | handled |
| Restated numbers | Screener shows figures as last reported | open |
| Hindsight in design | rules versioned by hash; every run's top 50 frozen in `docs/data/ledger.json` and tracked forward | tracked |

**A shortlist, not a buy list.** Even a good model will be wrong on most names.


## Version 2 (paper test)

`docs/v2.html` shows a second set of rules running on paper beside version 1: value on normal profits, momentum, and improving accounts, one third each, 25 stocks. It is an untested hypothesis. Rules are in `rules/radar_v2_rules.yaml`; changing them or `scripts/radar_v2.py` breaks the lock in `rules/radar_v2_lock.json` and restarts the test clock. The job is `.github/workflows/radar-v2.yml`. Version 1's rules and code are unchanged.
