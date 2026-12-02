import argparse
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from bs4 import BeautifulSoup
import requests

TARGET_TAGS = {
    "Revenues": [
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
    ],
    "GrossProfit": ["GrossProfit"],
    "OperatingIncome": ["OperatingIncomeLoss"],
    "NetIncome": ["NetIncomeLoss"],
    "DilutedEPS": ["EarningsPerShareDiluted"],
    "OperatingCashFlow": ["NetCashProvidedByUsedInOperatingActivities"],
    "CapEx": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "CapitalExpendituresIncurredButNotYetPaid",
    ],
    "DepreciationAndAmortization": [
        "DepreciationDepletionAndAmortization",
        "DepreciationAndAmortization",
    ],
    "CashAndEquivalents": [
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ],
    "ShortTermInvestments": [
        "MarketableSecuritiesCurrent",
        "ShortTermInvestments",
        "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
    ],
    "LongTermDebt": [
        "LongTermDebtNoncurrent",
        "LongTermDebt",
        "LongTermDebtAndCapitalLeaseObligations",
    ],
    "ShortTermDebt": [
        "LongTermDebtCurrent",
        "ShortTermBorrowings",
        "DebtCurrent",
    ],
    "ContractLiabilitiesCurrent": ["ContractWithCustomerLiabilityCurrent"],
    "SharesOutstanding": [
        "CommonStockSharesOutstanding",
        "WeightedAverageNumberOfDilutedSharesOutstanding",
    ],
    "ShareBasedCompensation": ["ShareBasedCompensation"],
    "ShareRepurchases": ["PaymentsForRepurchaseOfCommonStock"],
    "DividendsPerShare": ["CommonStockDividendsPerShareDeclared"],
}

PAGE_BREAK = "\n" + ("*" * 80) + "\n"


class SecClient:
    def __init__(self, user_agent: str):
        if "@" not in user_agent:
            raise ValueError("SEC fair-access rules require a contact email in User-Agent.")
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        })

    def get_json(self, url: str) -> dict:
        time.sleep(0.15)
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return resp.json()

    def get_text(self, url: str) -> str:
        time.sleep(0.15)
        resp = self.session.get(url, timeout=30)
        resp.raise_for_status()
        return resp.text


def resolve_cik(client: SecClient, ticker: str) -> tuple[str, str]:
    tickers_data = client.get_json("https://www.sec.gov/files/company_tickers.json")
    target = ticker.strip().upper()
    for entry in tickers_data.values():
        if entry.get("ticker", "").upper() == target:
            return str(entry["cik_str"]).zfill(10), entry.get("title", target)
    raise LookupError(f"Ticker '{target}' not found in SEC company_tickers.json")


def get_filings_in_window(submissions: dict, cutoff_date: str) -> list[dict]:
    recent = submissions.get("filings", {}).get("recent", {})
    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    report_dates = recent.get("reportDate", [])
    accns = recent.get("accessionNumber", [])
    docs = recent.get("primaryDocument", [])

    matches = []
    for i, form in enumerate(forms):
        filed = dates[i] if i < len(dates) else ""
        if form in ("10-Q", "10-K") and filed >= cutoff_date:
            matches.append({
                "form": form,
                "filed": filed,
                "reportDate": report_dates[i] if i < len(report_dates) else "N/A",
                "accn": accns[i],
                "primaryDocument": docs[i],
            })
    return matches


def extract_xbrl_for_filing(facts_json: dict, accn: str) -> str:
    us_gaap = facts_json.get("facts", {}).get("us-gaap", {})
    dei = facts_json.get("facts", {}).get("dei", {})
    rows = []

    for label, candidates in TARGET_TAGS.items():
        for tag in candidates:
            ns_dict = us_gaap if tag in us_gaap else (dei if tag in dei else None)
            if not ns_dict:
                continue

            units_dict = ns_dict[tag].get("units", {})
            unit_key = next(iter(units_dict.keys()), None)
            if not unit_key:
                continue

            filing_records = [r for r in units_dict[unit_key] if r.get("accn") == accn]
            if not filing_records:
                continue

            seen = set()
            for r in filing_records:
                period = f"{r['start']} -> {r['end']}" if "start" in r else f"As of {r['end']}"
                val = f"{r['val']:,.4f}" if isinstance(r["val"], float) else f"{r['val']:,}"
                line = f"- {label} (`{tag}`, {unit_key}): {period} = {val} (FP: {r.get('fp', 'N/A')})"
                if line not in seen:
                    seen.add(line)
                    rows.append(line)
            break

    return "\n".join(rows) if rows else "No matching scoped XBRL tags found for this accession."


def extract_narrative_for_filing(
    client: SecClient,
    cik_padded: str,
    filing: dict,
    max_chars: int = 28000,
) -> str:
    accn_no_dashes = filing["accn"].replace("-", "")
    cik_int = str(int(cik_padded))
    url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accn_no_dashes}/{filing['primaryDocument']}"

    raw_html = client.get_text(url)
    soup = BeautifulSoup(raw_html, "html.parser")

    for tag in soup(["script", "style", "ix:header", "ix:hidden"]):
        tag.decompose()
    for hidden in soup.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        hidden.decompose()

    clean_text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n", strip=True))
    min_body_pos = int(len(clean_text) * 0.15)  # Skip most TOC / cover-page hits

    patterns = [
        (
            "LIQUIDITY & CASH FLOWS",
            r"(?i)(liquidity\s+and\s+capital\s+resources|summary\s+of\s+cash\s+flows|cash\s+flows\s+from\s+operating\s+activities)",
            5500,
        ),
        (
            "MD&A RESULTS & OUTLOOK",
            r"(?i)(item\s+2\.\s*management['’]s\s+discussion|item\s+7\.\s*management['’]s\s+discussion|results\s+of\s+operations)",
            6000,
        ),
        (
            "DEBT & CREDIT FACILITIES",
            r"(?i)(note\s+\d+\s*[–-]\s*debt|credit\s+facilit|revolving\s+credit|term\s+loan\s+facilit)",
            5500,
        ),
        (
            "LEGAL & CONTINGENCIES",
            r"(?i)(note\s+\d+\s*[–-]\s*commitments\s+and\s+contingenc|part\s+ii[\s\S]{0,60}?item\s+1\.\s*legal\s+proceedings|legal\s+proceedings)",
            5500,
        ),
        (
            "KEY RISK FACTORS",
            r"(?i)(item\s+1a\.\s*risk\s+factors)",
            4500,
        ),
    ]

    snippets = [f"Source URL: {url}\n"]
    used_spans = []
    total_len = len(snippets[0])

    for section_label, pat, slice_len in patterns:
        for match in re.finditer(pat, clean_text):
            if match.start() < min_body_pos:
                continue

            start = max(0, match.start() - 120)
            end = min(len(clean_text), match.start() + slice_len)
            if any(not (end < s or start > e) for s, e in used_spans):
                continue

            chunk = f"**** SECTION EXCERPT: {section_label} ****\n{clean_text[start:end].strip()}"
            remaining = max_chars - total_len
            if remaining <= 200:
                return "\n\n".join(snippets)

            if len(chunk) > remaining:
                chunk = chunk[:remaining].rsplit("\n", 1)[0].strip()

            used_spans.append((start, end))
            snippets.append(chunk)
            total_len += len(chunk) + 2
            break  # Take first substantive body match per category to keep coverage broad

    return "\n\n".join(snippets)


def main():
    parser = argparse.ArgumentParser(description="Export per-filing scoped SEC data separated by **** page breaks.")
    parser.add_argument("ticker", help="Stock ticker symbol (e.g., AGX)")
    parser.add_argument("--months", type=int, default=12, choices=[6, 12, 24], help="Lookback window in months")
    parser.add_argument("--user-agent", required=True, help="Required SEC User-Agent (e.g., 'Matthew Werner your@email.com')")
    parser.add_argument("--out-dir", default="sec_exports", help="Base directory for output .txt docs")
    args = parser.parse_args()

    ticker_clean = args.ticker.strip().upper()
    client = SecClient(args.user_agent)
    cik_padded, company_name = resolve_cik(client, ticker_clean)
    cutoff = (datetime.utcnow() - timedelta(days=args.months * 31)).strftime("%Y-%m-%d")

    submissions = client.get_json(f"https://data.sec.gov/submissions/CIK{cik_padded}.json")
    facts = client.get_json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik_padded}.json")
    filings = get_filings_in_window(submissions, cutoff)

    ticker_dir = Path(args.out_dir) / ticker_clean
    ticker_dir.mkdir(parents=True, exist_ok=True)

    combined_blocks = []
    total = len(filings)

    for idx, f in enumerate(filings, start=1):
        xbrl_txt = extract_xbrl_for_filing(facts, f["accn"])
        narr_txt = extract_narrative_for_filing(client, cik_padded, f)

        block = (
            f"{PAGE_BREAK}"
            f"FILING {idx} OF {total} | Form {f['form']} | Filed: {f['filed']} | Period End: {f['reportDate']}\n"
            f"Company: {company_name} ({ticker_clean}) | CIK: {cik_padded} | Accn: {f['accn']}"
            f"{PAGE_BREAK}"
            f"SCOPED XBRL METRICS\n"
            f"{xbrl_txt}"
            f"{PAGE_BREAK}"
            f"NARRATIVE EXCERPTS (MD&A, DEBT, LEGAL)\n"
            f"{narr_txt}"
        )

        individual_path = ticker_dir / f"{ticker_clean}_{f['form'].replace('-', '')}_{f['filed']}.txt"
        individual_path.write_text(block.strip() + "\n", encoding="utf-8")
        combined_blocks.append(block.strip())
        print(f"Wrote {individual_path} ({len(block):,} chars)")

    combined_path = ticker_dir / f"{ticker_clean}_{args.months}m_by_filing.txt"
    combined_text = "\n\n".join(combined_blocks) + "\n"
    combined_path.write_text(combined_text, encoding="utf-8")
    print(f"Wrote combined doc: {combined_path} ({len(combined_text):,} chars across {total} filings)")


if __name__ == "__main__":
    main()