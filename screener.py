import time
from typing import Iterable
import pandas as pd
import yfinance as yf

# --- 1. Configuration ---
PRICE_MIN = 10.0
PRICE_MAX = 120.0
MIN_AVG_VOLUME = 500_000
MAX_5D_RANGE_PCT = 0.05       # 5-day (High - Low) / Last Close <= 5%
BATCH_SIZE = 100
SLEEP_BETWEEN_BATCHES = 1.5   # seconds

EXCLUDED_SECTORS = {
    "Energy",
    "Basic Materials",
    "Financial Services",     # drops banks, insurers, and float/balance-sheet traps
}

EXCLUDED_INDUSTRIES = {
    "Insurance - Diversified",
    "Insurance - Life",
    "Insurance - Property & Casualty",
    "Insurance - Reinsurance",
    "Insurance - Specialty",
    "Insurance Brokers",
    "Gold",
    "Silver",
    "Other Precious Metals & Mining",
    "Copper",
    "Coal",
    "Oil & Gas E&P",
    "Oil & Gas Integrated",
    "Oil & Gas Midstream",
    "Oil & Gas Refining & Marketing",
    "Oil & Gas Equipment & Services",
}


def chunked(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def passes_sector_and_price_screen(ticker_sym: str) -> dict | None:
    """Cheap metadata check before pulling full statements."""
    try:
        t = yf.Ticker(ticker_sym)
        info = t.info or {}
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        avg_vol = info.get("averageDailyVolume3Month") or info.get("averageVolume")
        sector = info.get("sector", "")
        industry = info.get("industry", "")

        if price is None or not (PRICE_MIN <= float(price) <= PRICE_MAX):
            return None
        if avg_vol is None or float(avg_vol) < MIN_AVG_VOLUME:
            return None
        if sector in EXCLUDED_SECTORS or industry in EXCLUDED_INDUSTRIES:
            return None

        return {
            "symbol": ticker_sym,
            "price": round(float(price), 2),
            "avg_vol": int(avg_vol),
            "sector": sector,
            "industry": industry,
        }
    except Exception:
        return None


def find_5d_consolidations(candidates: list[dict]) -> list[dict]:
    """Batch-downloads 1 month of daily bars and filters for a tight 5-day window."""
    if not candidates:
        return []

    by_sym = {c["symbol"]: c for c in candidates}
    symbols = list(by_sym.keys())
    consolidated = []

    for batch in chunked(symbols, BATCH_SIZE):
        df = yf.download(
            tickers=batch,
            period="1mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        if df.empty:
            continue

        for sym in batch:
            try:
                if isinstance(df.columns, pd.MultiIndex):
                    if sym not in df.columns.get_level_values(0):
                        continue
                    sub = df[sym].dropna(subset=["High", "Low", "Close"])
                else:
                    sub = df.dropna(subset=["High", "Low", "Close"])

                if len(sub) < 5:
                    continue

                last_5 = sub.tail(5)
                hi_5 = float(last_5["High"].max())
                lo_5 = float(last_5["Low"].min())
                last_close = float(last_5["Close"].iloc[-1])

                if last_close <= 0 or not (PRICE_MIN <= last_close <= PRICE_MAX):
                    continue

                range_pct = (hi_5 - lo_5) / last_close
                if range_pct <= MAX_5D_RANGE_PCT:
                    row = dict(by_sym[sym])
                    row["last_close"] = round(last_close, 2)
                    row["range_5d_pct"] = round(range_pct * 100, 2)
                    consolidated.append(row)
            except Exception:
                continue

        time.sleep(SLEEP_BETWEEN_BATCHES)

    return consolidated


def get_row_series(df: pd.DataFrame, possible_names: list[str]) -> pd.Series | None:
    if df is None or df.empty:
        return None
    for name in possible_names:
        if name in df.index:
            s = df.loc[name].dropna()
            if not s.empty:
                return s
    return None


def passes_fundamentals(sym: str) -> dict | None:
    """Checks positive latest annual FCF and multi-year revenue growth."""
    try:
        t = yf.Ticker(sym)
        cf = t.cashflow
        inc = t.income_stmt

        ocf_s = get_row_series(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"])
        capex_s = get_row_series(cf, ["Capital Expenditure", "Capital Expenditures"])
        rev_s = get_row_series(inc, ["Total Revenue", "Operating Revenue"])

        if ocf_s is None or capex_s is None or rev_s is None:
            return None

        # Align newest period (yfinance puts most recent period in column 0)
        latest_ocf = float(ocf_s.iloc[0])
        latest_capex = float(capex_s.iloc[0])
        # CapEx is typically negative on cash flow statements; subtracting abs() handles either sign
        fcf = latest_ocf - abs(latest_capex)

        if fcf <= 0:
            return None

        # Revenue growth across available annual periods (up to ~4-5 yrs in yfinance)
        rev_vals = [float(x) for x in rev_s.iloc[:5].tolist()]
        if len(rev_vals) < 2:
            return None

        newest_rev = rev_vals[0]
        oldest_rev = rev_vals[-1]  # oldest available period in the returned window
        if oldest_rev <= 0 or newest_rev <= oldest_rev:
            return None

        periods = len(rev_vals) - 1
        cagr = ((newest_rev / oldest_rev) ** (1 / periods) - 1) * 100

        return {
            "fcf_m": round(fcf / 1e6, 1),
            "rev_periods": periods,
            "rev_growth_pct": round(((newest_rev / oldest_rev) - 1) * 100, 1),
            "rev_cagr_pct": round(cagr, 1),
        }
    except Exception:
        return None


def run_screener(universe_tickers: list[str]) -> pd.DataFrame:
    stage1 = []
    for sym in universe_tickers:
        res = passes_sector_and_price_screen(sym)
        if res:
            stage1.append(res)
    print(f"Stage 1 ($10-$120, vol, sector/industry): {len(stage1)} candidates")

    stage2 = find_5d_consolidations(stage1)
    print(f"Stage 2 (5-day range <= {MAX_5D_RANGE_PCT*100:.1f}%): {len(stage2)} candidates")

    final_rows = []
    for item in stage2:
        fund = passes_fundamentals(item["symbol"])
        if fund:
            final_rows.append({**item, **fund})
        time.sleep(0.3)

    print(f"Stage 3 (Positive FCF + Revenue Growth): {len(final_rows)} matches")
    return pd.DataFrame(final_rows)


if __name__ == "__main__":
    # Provide your starting ticker list (e.g., from a local CSV/JSON file in your GitHub repo)
    sample_universe = ["AAPL", "MSFT", "KO", "F", "XOM", "NEM", "JPM", "AIG", "PLTR", "SOFI"]
    results = run_screener(sample_universe)
    if not results.empty:
        print(results.sort_values(by="range_5d_pct").to_string(index=False))
    else:
        print("No matches found.")
