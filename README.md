# Multibagger Radar (India)

Finds listed Indian companies that look **today** the way past multibaggers looked **before** their run — and shows how well that has worked on years it never saw.

> **Educational content only. Not SEBI-registered investment advice. Do your own research before investing.**

**Dashboard:** https://aniketsangodcar-crypto.github.io/multibagger-radar/

## What it does (every 15 days, ~5 hours on GitHub Actions)

1. **Full scan** – refreshes Screener.in fundamentals for every NSE + BSE stock (10–12 years of P&L, balance sheet, cash flow, ROCE, promoter holding) and 12+ years of monthly prices from Yahoo Finance.
2. **Rebuilds the past** – for each 1 July from 2017 to 2021 it computes 20 traits per company using **only results public by then**: size, P/E, P/B, ROCE and its trend, ROE, sales and profit growth, acceleration, margins and their trend, debt, cash conversion, free cash flow, share dilution, promoter stake, asset turnover, interest cover, growth-for-the-price and 12-month momentum.
3. **Learns, then is tested honestly** – a logistic model on percentile-ranked traits learns from 2017–2019 which traits came before a **4× rise within 5 years**, and is scored on 2020–2021, which it never saw. The page reports hit rate vs picking at random.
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

## Read the results with care

- **Survivorship bias:** only companies listed today are in the history; failures that delisted are missing, so hit rates read high.
- **Past market caps** are estimated from today's cap scaled by the split-adjusted price (ignores share issuance since).
- **A shortlist, not a buy list.** Even a good model will be wrong on most names.
