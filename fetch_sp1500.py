from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
import time
import pandas as pd
import requests
import yfinance as yf

SOURCES = {
    "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "sp400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "sp600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; StonksScreener/1.0; +https://github.com/)"
}

EXCLUDED_SECTORS = {
    "energy",
    "basic materials",
    "materials",
    "financial services",
    "financials",
    "real estate",
}

EXCLUDED_TERMS = (
    "energy",
    "material",
    "financial",
    "insurance",
    "reinsurance",
    "bank",
    "mining",
    "gold",
    "silver",
    "copper",
    "coal",
    "oil & gas",
    "oil and gas",
    "real estate",
    "reit",
    "realty",
    "property",
)


def normalize_ticker(raw: str) -> str:
    """Converts symbols like BRK.B to BRK-B for Yahoo Finance compatibility."""
    return str(raw).strip().upper().replace(".", "-")


def is_excluded(sector: str | None, industry: str | None) -> bool:
    sec = (sector or "").strip().lower()
    ind = (industry or "").strip().lower()
    if sec in EXCLUDED_SECTORS:
        return True
    combined = f"{sec} {ind}"
    return any(term in combined for term in EXCLUDED_TERMS)


def extract_rows_from_html(html: str) -> list[dict]:
    """Extracts ticker plus any sector/industry columns from constituent HTML tables."""
    tables = pd.read_html(StringIO(html)) #
    rows_by_sym: dict[str, dict] = {}

    for df in tables:
        cols = {str(c).strip().lower(): c for c in df.columns}
        sym_col = next((cols[k] for k in ("symbol", "ticker", "ticker symbol") if k in cols), None)
        if sym_col is None:
            continue

        sec_col = next((cols[k] for k in ("gics sector", "sector") if k in cols), None)
        ind_col = next((cols[k] for k in ("gics sub-industry", "sub-industry", "industry") if k in cols), None)

        for _, r in df.iterrows():
            sym = normalize_ticker(r.get(sym_col, ""))
            if not sym or not sym.replace("-", "").isalnum() or len(sym) > 8:
                continue

            sec_val = str(r[sec_col]).strip() if sec_col and pd.notna(r[sec_col]) else ""
            ind_val = str(r[ind_col]).strip() if ind_col and pd.notna(r[ind_col]) else ""
            rows_by_sym[sym] = {"symbol": sym, "sector": sec_val, "industry": ind_val}

    return [rows_by_sym[k] for k in sorted(rows_by_sym)]


def verify_and_filter(rows: list[dict], delay_sec: float = 0.15) -> tuple[list[str], int]:
    kept: list[str] = []
    excluded_count = 0

    for item in rows:
        sym = item["symbol"]
        sec = item["sector"]
        ind = item["industry"]

        if not sec and not ind:
            try:
                info = yf.Ticker(sym).info or {}
                sec = info.get("sector", "")
                ind = info.get("industry", "")
            except Exception:
                sec, ind = "", ""
            time.sleep(delay_sec)

        if is_excluded(sec, ind):
            excluded_count += 1
            continue

        kept.append(sym)

    return kept, excluded_count


def fetch_index_filtered(name: str, url: str) -> tuple[list[str], int]:
    resp = requests.get(url, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    raw_rows = extract_rows_from_html(resp.text)
    if not raw_rows:
        raise RuntimeError(f"No constituent tickers parsed for {name} from {url}")
    return verify_and_filter(raw_rows)


def save_ticker_file(path: Path, tickers: list[str], index_label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    header = [f"# {index_label} — pre-filtered universe ({ts}, count={len(tickers)})"]
    path.write_text("\n".join(header + tickers) + "\n", encoding="utf-8")


def main() -> None:
    data_dir = Path("data")
    combined: set[str] = set()
    total_excluded = 0

    for key, url in SOURCES.items():
        tickers, excluded = fetch_index_filtered(key, url)
        out_file = data_dir / f"{key}.txt"
        save_ticker_file(out_file, tickers, key.upper())
        combined.update(tickers)
        total_excluded += excluded
        print(f"Saved {len(tickers):4d} kept ({excluded:3d} excluded) -> {out_file}")

    all_sorted = sorted(combined)
    sp1500_file = Path("sp1500.txt")
    save_ticker_file(sp1500_file, all_sorted, "S&P Composite 1500 (500 + 400 + 600)")
    print(f"Saved {len(all_sorted):4d} unique filtered tickers -> {sp1500_file} (total excluded: {total_excluded})")


if __name__ == "__main__":
    main()