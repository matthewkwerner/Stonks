import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import time
from typing import Iterable
import pandas as pd
import yfinance as yf

# --- Default Ad-Hoc Filters & Sizing ---
DEFAULT_UNIVERSE_FILE = "sp1500.txt"
DELISTED_CSV_PATH = Path("data/delisted_tickers.csv")
PRICE_MIN = 20.0
PRICE_MAX = 150.0
MIN_AVG_VOLUME = 500_000
MAX_5D_RANGE_PCT = 0.05          # Last 5 days: (5d High - 5d Low) / Last Close <= 5%
MIN_DIP_FROM_20D_HIGH_PCT = 5.0  # Pulled back >= 5% below 20-day high
DEFAULT_BUDGET_PER_POS = 130.0
BATCH_SIZE = 100
SLEEP_BETWEEN_BATCHES = 1.5


def chunked(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def load_delisted_csv(csv_path: Path = DELISTED_CSV_PATH) -> set[str]:
    """Loads previously recorded delisted/no-data symbols so future runs skip them."""
    if not csv_path.exists():
        return set()
    try:
        df = pd.read_csv(csv_path)
        if df.empty or "symbol" not in df.columns:
            return set()
        return {
            str(sym).strip().upper()
            for sym in df["symbol"].dropna().tolist()
            if str(sym).strip()
        }
    except Exception:
        return set()


def append_delisted_csv(
    records: list[dict],
    csv_path: Path = DELISTED_CSV_PATH,
) -> None:
    """Appends newly detected delisted/no-data symbols to data/delisted_tickers.csv."""
    if not records:
        return

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    rows = []
    for rec in records:
        rows.append(
            {
                "symbol": str(rec["symbol"]).strip().upper(),
                "stage": rec.get("stage", "stage2_download"),
                "reason": rec.get("reason", "no_price_data_or_delisted"),
                "recorded_at": now_iso,
            }
        )

    new_df = pd.DataFrame(rows).drop_duplicates(subset=["symbol"])

    if csv_path.exists():
        try:
            existing_df = pd.read_csv(csv_path)
            existing_syms = set(existing_df.get("symbol", pd.Series(dtype=str)).astype(str).str.upper())
            new_df = new_df[~new_df["symbol"].isin(existing_syms)]
            if new_df.empty:
                return
            combined = pd.concat([existing_df, new_df], ignore_index=True)
        except Exception:
            combined = new_df
    else:
        combined = new_df

    combined.to_csv(csv_path, index=False)
    print(f"Recorded {len(new_df)} new delisted/no-data ticker(s) -> {csv_path}")


def passes_price_and_volume(ticker_sym: str) -> dict | None:
    try:
        info = yf.Ticker(ticker_sym).info or {}
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        avg_vol = info.get("averageDailyVolume3Month") or info.get("averageVolume")

        if price is None or not (PRICE_MIN <= float(price) <= PRICE_MAX):
            return None
        if avg_vol is None or float(avg_vol) < MIN_AVG_VOLUME:
            return None

        return {
            "symbol": ticker_sym,
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "price": round(float(price), 2),
            "avg_vol": int(avg_vol),
        }
    except Exception:
        return None


def find_dip_consolidations(
    candidates: list[dict],
    max_range_pct: float,
    min_dip_pct: float,
) -> tuple[list[dict], list[dict]]:
    """Returns (consolidated_matches, delisted_or_empty_records)."""
    if not candidates:
        return [], []

    by_sym = {c["symbol"]: c for c in candidates}
    symbols = list(by_sym.keys())
    consolidated = []
    delisted_records = []

    for batch in chunked(symbols, BATCH_SIZE):
        df = yf.download(
            tickers=batch,
            period="2mo",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=False,
            progress=False,
        )
        if df.empty:
            for sym in batch:
                delisted_records.append(
                    {
                        "symbol": sym,
                        "stage": "stage2_download",
                        "reason": "empty_batch_or_no_price_data",
                    }
                )
            time.sleep(SLEEP_BETWEEN_BATCHES)
            continue

        for sym in batch:
            try:
                if isinstance(df.columns, pd.MultiIndex):
                    if sym not in df.columns.get_level_values(0):
                        delisted_records.append(
                            {
                                "symbol": sym,
                                "stage": "stage2_download",
                                "reason": "missing_from_download_columns",
                            }
                        )
                        continue
                    sub = df[sym].dropna(subset=["High", "Low", "Close"])
                else:
                    sub = df.dropna(subset=["High", "Low", "Close"])

                if sub.empty:
                    delisted_records.append(
                        {
                            "symbol": sym,
                            "stage": "stage2_download",
                            "reason": "possibly_delisted_no_price_data",
                        }
                    )
                    continue

                if len(sub) < 20:
                    continue

                last_20 = sub.tail(20)
                last_5 = sub.tail(5)

                hi_20 = float(last_20["High"].max())
                hi_5 = float(last_5["High"].max())
                lo_5 = float(last_5["Low"].min())
                last_close = float(last_5["Close"].iloc[-1])

                if last_close <= 0 or hi_20 <= 0:
                    continue
                if not (PRICE_MIN <= last_close <= PRICE_MAX):
                    continue

                dip_pct = ((hi_20 - last_close) / hi_20) * 100
                range_5d_pct = ((hi_5 - lo_5) / last_close) * 100

                if dip_pct >= min_dip_pct and range_5d_pct <= (max_range_pct * 100):
                    row = dict(by_sym[sym])
                    row["last_close"] = round(last_close, 2)
                    row["dip_20d_pct"] = round(dip_pct, 2)
                    row["range_5d_pct"] = round(range_5d_pct, 2)
                    consolidated.append(row)
            except Exception as exc:
                delisted_records.append(
                    {
                        "symbol": sym,
                        "stage": "stage2_download",
                        "reason": f"error: {type(exc).__name__}",
                    }
                )
                continue

        time.sleep(SLEEP_BETWEEN_BATCHES)

    return consolidated, delisted_records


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
    try:
        t = yf.Ticker(sym)
        cf = t.cashflow
        inc = t.income_stmt

        ocf_s = get_row_series(cf, ["Operating Cash Flow", "Total Cash From Operating Activities"])
        capex_s = get_row_series(cf, ["Capital Expenditure", "Capital Expenditures"])
        rev_s = get_row_series(inc, ["Total Revenue", "Operating Revenue"])

        if ocf_s is None or capex_s is None or rev_s is None:
            return None

        fcf = float(ocf_s.iloc[0]) - abs(float(capex_s.iloc[0]))
        if fcf <= 0:
            return None

        rev_vals = [float(x) for x in rev_s.iloc[:5].tolist()]
        if len(rev_vals) < 2:
            return None

        newest_rev = rev_vals[0]
        oldest_rev = rev_vals[-1]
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


def add_whole_share_sizing(df: pd.DataFrame, budget_per_pos: float) -> pd.DataFrame:
    if df.empty:
        return df

    sized = df.copy()
    max_shares_list, est_cost_list, cash_left_list = [], [], []

    for _, row in sized.iterrows():
        ref_price = float(row["price"])
        if ref_price > 0 and budget_per_pos > 0:
            shares = int(math.floor(budget_per_pos / ref_price))
            cost = round(shares * ref_price, 2)
            leftover = round(budget_per_pos - cost, 2)
        else:
            shares, cost, leftover = 0, 0.0, round(budget_per_pos, 2)

        max_shares_list.append(shares)
        est_cost_list.append(cost)
        cash_left_list.append(leftover)

    sized["max_shares"] = max_shares_list
    sized["est_cost"] = est_cost_list
    sized["unused_budget"] = cash_left_list
    return sized


def load_universe(tickers_arg: list[str] | None, file_path: str | None) -> list[str]:
    if tickers_arg:
        return [t.strip().upper() for t in tickers_arg if t.strip()]

    target = Path(file_path or DEFAULT_UNIVERSE_FILE)
    if not target.exists():
        raise FileNotFoundError(
            f"Universe file '{target}' not found. Run `python fetch_sp1500.py` first."
        )

    return [
        line.strip().upper()
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def run_screener(
    tickers: list[str],
    max_range_pct: float,
    min_dip_pct: float,
    budget_per_pos: float,
    top_n: int | None,
    save_csv: bool,
    delisted_csv: Path = DELISTED_CSV_PATH,
) -> pd.DataFrame:
    known_delisted = load_delisted_csv(delisted_csv)
    active_tickers = [s for s in tickers if s not in known_delisted]
    skipped_known = len(tickers) - len(active_tickers)
    if skipped_known:
        print(f"Skipped {skipped_known} known delisted/no-data ticker(s) from {delisted_csv}")

    stage1 = [res for sym in active_tickers if (res := passes_price_and_volume(sym))]
    print(f"Stage 1 ($10-$120 & min vol): {len(stage1)}/{len(active_tickers)}")

    stage2, newly_delisted = find_dip_consolidations(
        stage1,
        max_range_pct=max_range_pct,
        min_dip_pct=min_dip_pct,
    )
    append_delisted_csv(newly_delisted, csv_path=delisted_csv)
    print(f"Stage 2 (Dip >= {min_dip_pct:.1f}% & 5d range <= {max_range_pct*100:.1f}%): {len(stage2)}")

    final_rows = []
    for item in stage2:
        fund = passes_fundamentals(item["symbol"])
        if fund:
            final_rows.append({**item, **fund})
        time.sleep(0.3)

    print(f"Stage 3 (Positive FCF + Revenue Growth): {len(final_rows)} matches")
    df = pd.DataFrame(final_rows)

    if not df.empty:
        df = df.sort_values(by=["range_5d_pct", "dip_20d_pct"], ascending=[True, False])
        if top_n is not None and top_n > 0:
            df = df.head(top_n)
        df = add_whole_share_sizing(df, budget_per_pos=budget_per_pos)
        col_order = [
            "symbol",
            "sector",
            "industry",
            "price",
            "last_close",
            "dip_20d_pct",
            "range_5d_pct",
            "fcf_m",
            "rev_periods",
            "rev_growth_pct",
            "rev_cagr_pct",
            "max_shares",
            "est_cost",
            "unused_budget",
            "avg_vol",
        ]
        df = df[[c for c in col_order if c in df.columns]]

    if save_csv:
        out_dir = Path("output")
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        csv_path = out_dir / f"adhoc_{stamp}.csv"
        df.to_csv(csv_path, index=False)
        print(f"Saved CSV: {csv_path}")

    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ad-hoc yfinance dip-consolidation screener on sp1500.txt")
    parser.add_argument("--tickers", nargs="+", help="Optional space-separated list of tickers")
    parser.add_argument("--file", default=DEFAULT_UNIVERSE_FILE, help=f"Ticker list file (default: {DEFAULT_UNIVERSE_FILE})")
    parser.add_argument("--delisted-csv", type=Path, default=DELISTED_CSV_PATH, help=f"Path to delisted/no-data CSV (default: {DELISTED_CSV_PATH})")
    parser.add_argument("--dip-pct", type=float, default=MIN_DIP_FROM_20D_HIGH_PCT, help="Min pullback %% below 20d high (default: 5.0)")
    parser.add_argument("--range-pct", type=float, default=MAX_5D_RANGE_PCT, help="Max 5d high-low/close ratio (default: 0.05)")
    parser.add_argument("--budget", type=float, default=DEFAULT_BUDGET_PER_POS, help="Budget per position in USD (default: 130)")
    parser.add_argument("--top", type=int, default=None, help="Optional cap on number of matches returned (default: all)")
    parser.add_argument("--csv", action="store_true", help="Export results to output/adhoc_<timestamp>.csv")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    universe = load_universe(args.tickers, args.file)
    results = run_screener(
        universe,
        max_range_pct=args.range_pct,
        min_dip_pct=args.dip_pct,
        budget_per_pos=args.budget,
        top_n=args.top,
        save_csv=args.csv,
        delisted_csv=args.delisted_csv,
    )
    if not results.empty:
        print(results.to_string(index=False))
    else:
        print("No matches found.")