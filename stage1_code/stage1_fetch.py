#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1 - Data Fetching Pipeline (SEC + Prices)

What this script does (Stage 1):
1) Download SEC ticker<->CIK mapping (company_tickers.json)
2) For each ticker:
   - Resolve CIK
   - Download Submissions JSON (filing metadata + SIC)
   - Download Company Facts JSON (XBRL aggregated fundamentals)
   - (Optional) Download recent filing documents (e.g., 10-Q/10-K) from EDGAR Archives
3) Download daily price history CSV from Stooq (no API key) for each ticker
4) Save everything to disk + write a manifest (CSV + JSON) with status per ticker

Design goals:
- Robust: retries, backoff, timeouts, rate limiting, atomic writes
- "No crash" behavior: errors are recorded in manifest; the script continues
- Minimal dependencies: Python standard library only

IMPORTANT:
- SEC requests MUST include a declared User-Agent (name + contact).
  Set it via --sec-user-agent or env var SEC_USER_AGENT.
- Be polite with rate limiting (SEC max is 10 req/sec; we default to 5).

Usage examples:
  python stage1_fetch.py --tickers AAPL MSFT NVDA --out data
  python stage1_fetch.py --ticker-file tickers.txt --out data --refresh
  SEC_USER_AGENT="Your Name you@email.com" python stage1_fetch.py --tickers AAPL --out data
  python stage1_fetch.py --tickers AAPL --download-filings --forms 10-Q 10-K --max-filings 8

Outputs (inside --out):
  raw/sec/company_tickers.json
  raw/sec/submissions/CIK##########.json
  raw/sec/companyfacts/CIK##########.json
  raw/sec/filings/CIK##########/<accession_no_dashes>/<primaryDocument>  (optional)
  raw/prices/stooq/<TICKER>.csv
  derived/company_index.csv
  derived/fetch_report.json
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# -----------------------------
# Logging
# -----------------------------

def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("stage1")
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if called twice
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh.setLevel(logging.INFO)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.setLevel(logging.INFO)

    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


# -----------------------------
# Small utilities
# -----------------------------

def now_utc_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes atomically (tmp + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    tmp.replace(path)


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def safe_json_loads(data: bytes) -> Optional[dict]:
    """
    Try decoding JSON with a couple of sensible fallbacks.
    Return dict or None.
    """
    for enc in ("utf-8", "utf-8-sig"):
        try:
            return json.loads(data.decode(enc))
        except Exception:
            continue
    return None


def read_tickers_from_file(p: Path) -> List[str]:
    """
    Read tickers from a file (one ticker per line, allow commas/spaces).
    """
    try:
        raw = p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []
    tokens: List[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = re.split(r"[,\s]+", line)
        for t in parts:
            if t:
                tokens.append(t.strip())
    return tokens


def normalize_ticker(t: str) -> str:
    """Normalize ticker to uppercase (preserve '-' and '.')."""
    return t.strip().upper()


# -----------------------------
# Rate limiter
# -----------------------------

class RateLimiter:
    """Simple global rate limiter (max_requests_per_second)."""
    def __init__(self, max_per_second: float):
        self.max_per_second = max(0.1, float(max_per_second))
        self.min_interval = 1.0 / self.max_per_second
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        sleep_for = self._last + self.min_interval - now
        if sleep_for > 0:
            time.sleep(sleep_for)
        self._last = time.monotonic()


# -----------------------------
# HTTP client (urllib)
# -----------------------------

@dataclass
class HttpResponse:
    ok: bool
    status: Optional[int]
    url: str
    error: Optional[str]
    data: bytes


class HttpClient:
    """
    A tiny HTTP client with:
    - user-agent
    - retries + exponential backoff
    - gzip handling
    - global rate limiting
    """

    def __init__(
        self,
        user_agent: str,
        timeout: float = 30.0,
        max_retries: int = 4,
        backoff_base: float = 0.9,
        rate_limiter: Optional[RateLimiter] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.rate_limiter = rate_limiter or RateLimiter(5)
        self.logger = logger or logging.getLogger("stage1")

    def get(self, url: str, extra_headers: Optional[Dict[str, str]] = None) -> HttpResponse:
        headers = {
            "User-Agent": self.user_agent,
            # Avoid brotli ("br") because stdlib can't decode it easily.
            "Accept-Encoding": "gzip",
            "Accept": "*/*",
            "Connection": "close",
        }
        if extra_headers:
            headers.update(extra_headers)

        last_err: Optional[str] = None
        last_status: Optional[int] = None
        last_data: bytes = b""

        for attempt in range(1, self.max_retries + 1):
            try:
                self.rate_limiter.wait()
                req = urllib.request.Request(url=url, headers=headers, method="GET")
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    last_status = getattr(resp, "status", None) or resp.getcode()
                    raw = resp.read()

                    # Handle gzip if present
                    enc = (resp.headers.get("Content-Encoding") or "").lower().strip()
                    if enc == "gzip":
                        try:
                            raw = gzip.decompress(raw)
                        except Exception:
                            pass

                    return HttpResponse(ok=True, status=last_status, url=url, error=None, data=raw)

            except urllib.error.HTTPError as e:
                last_status = getattr(e, "code", None)
                try:
                    last_data = e.read() or b""
                except Exception:
                    last_data = b""
                last_err = f"HTTPError {last_status}: {getattr(e, 'reason', '')}"

                # For 403/429, back off harder
                if last_status in (403, 429):
                    sleep_s = self.backoff_base * (2 ** (attempt - 1)) + random.random()
                else:
                    sleep_s = self.backoff_base * (2 ** (attempt - 1)) + random.random() * 0.2

                self.logger.warning(
                    f"[HTTP] {url} attempt {attempt}/{self.max_retries} failed: {last_err}; sleep {sleep_s:.2f}s"
                )
                time.sleep(sleep_s)

                # If it is a 404, retrying likely won't help; stop early.
                if last_status == 404:
                    return HttpResponse(ok=False, status=last_status, url=url, error=last_err, data=last_data)

            except urllib.error.URLError as e:
                last_err = f"URLError: {getattr(e, 'reason', str(e))}"
                sleep_s = self.backoff_base * (2 ** (attempt - 1)) + random.random() * 0.2
                self.logger.warning(
                    f"[HTTP] {url} attempt {attempt}/{self.max_retries} failed: {last_err}; sleep {sleep_s:.2f}s"
                )
                time.sleep(sleep_s)

            except Exception as e:
                last_err = f"Exception: {type(e).__name__}: {e}"
                sleep_s = self.backoff_base * (2 ** (attempt - 1)) + random.random() * 0.2
                self.logger.warning(
                    f"[HTTP] {url} attempt {attempt}/{self.max_retries} failed: {last_err}; sleep {sleep_s:.2f}s"
                )
                time.sleep(sleep_s)

        return HttpResponse(ok=False, status=last_status, url=url, error=last_err, data=last_data)


# -----------------------------
# SEC fetchers
# -----------------------------

SEC_TICKER_CIK_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL_TMPL = "https://data.sec.gov/submissions/CIK{cik10}.json"
SEC_COMPANYFACTS_URL_TMPL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"

SEC_ARCHIVES_FILING_TMPL = (
    "https://www.sec.gov/Archives/edgar/data/{cik_no_leading}/{accession_nodash}/{primary_doc}"
)


def cik_to_10(cik: int) -> str:
    return f"{int(cik):010d}"


def accession_nodash(accession: str) -> str:
    return accession.replace("-", "").strip()


@dataclass
class CompanyMeta:
    ticker: str
    cik: Optional[int]
    company_name: Optional[str]
    sic: Optional[str]
    sic_description: Optional[str]
    exchanges: Optional[str]  # join list
    sec_ok: bool
    price_ok: bool
    filings_downloaded: int
    errors: str
    paths: Dict[str, str]


def load_or_fetch_ticker_cik_map(
    client: HttpClient,
    out_path: Path,
    refresh: bool,
) -> Dict[str, int]:
    """
    Return mapping {TICKER -> CIK(int)}.
    Save raw SEC JSON to out_path.
    """
    if out_path.exists() and not refresh:
        try:
            obj = safe_json_loads(out_path.read_bytes())
            if isinstance(obj, dict):
                mapping: Dict[str, int] = {}
                for _, row in obj.items():
                    try:
                        t = normalize_ticker(str(row.get("ticker", "")))
                        c = int(row.get("cik_str"))
                        if t:
                            mapping[t] = c
                    except Exception:
                        continue
                if mapping:
                    return mapping
        except Exception:
            pass

    resp = client.get(SEC_TICKER_CIK_URL)
    if not resp.ok:
        return {}

    atomic_write_bytes(out_path, resp.data)

    obj = safe_json_loads(resp.data)
    if not isinstance(obj, dict):
        return {}

    mapping: Dict[str, int] = {}
    for _, row in obj.items():
        try:
            t = normalize_ticker(str(row.get("ticker", "")))
            c = int(row.get("cik_str"))
            if t:
                mapping[t] = c
        except Exception:
            continue
    return mapping


def fetch_json_cached(
    client: HttpClient,
    url: str,
    out_path: Path,
    refresh: bool,
    logger: logging.Logger,
) -> Tuple[bool, Optional[dict], str]:
    """
    Fetch JSON (or return cached if exists).
    Returns (ok, parsed_json_or_none, error_message).
    """
    if out_path.exists() and not refresh:
        try:
            obj = safe_json_loads(out_path.read_bytes())
            if isinstance(obj, dict):
                return True, obj, ""
        except Exception:
            pass

    resp = client.get(url)
    if not resp.ok:
        return False, None, resp.error or "unknown_error"

    atomic_write_bytes(out_path, resp.data)
    obj = safe_json_loads(resp.data)
    if not isinstance(obj, dict):
        logger.warning(f"[SEC] JSON parse failed for {url} (saved raw to {out_path})")
        return False, None, "json_parse_failed"
    return True, obj, ""


def looks_like_html_or_error(data: bytes) -> bool:
    try:
        head = data[:200].decode("utf-8", errors="ignore").lower()
    except Exception:
        return False
    if "<html" in head or "<!doctype html" in head:
        return True
    return False


def download_recent_filings(
    client: HttpClient,
    submissions_obj: dict,
    cik: int,
    out_base: Path,
    forms: List[str],
    max_filings: int,
    refresh: bool,
    logger: logging.Logger,
) -> Tuple[int, List[str]]:
    """
    Download recent filings' primary documents for the given form types.
    Returns (downloaded_count, error_list)
    """
    errors: List[str] = []
    downloaded = 0

    try:
        filings = submissions_obj.get("filings", {})
        recent = filings.get("recent", {}) if isinstance(filings, dict) else {}
        if not isinstance(recent, dict):
            return 0, ["recent_missing"]

        form_arr = recent.get("form", [])
        acc_arr = recent.get("accessionNumber", [])
        doc_arr = recent.get("primaryDocument", [])
        date_arr = recent.get("filingDate", [])

        if not (isinstance(form_arr, list) and isinstance(acc_arr, list) and isinstance(doc_arr, list)):
            return 0, ["recent_arrays_missing"]

        n = min(len(form_arr), len(acc_arr), len(doc_arr), len(date_arr) if isinstance(date_arr, list) else len(form_arr))
        wanted = set([f.strip().upper() for f in forms if f.strip()])

        # iterate in order (most recent first)
        for i in range(n):
            form = str(form_arr[i]).strip().upper()
            if form not in wanted:
                continue
            accession = str(acc_arr[i]).strip()
            primary_doc = str(doc_arr[i]).strip()
            if not accession or not primary_doc:
                continue

            acc_nodash = accession_nodash(accession)
            cik_no_leading = str(int(cik))

            url = SEC_ARCHIVES_FILING_TMPL.format(
                cik_no_leading=cik_no_leading,
                accession_nodash=acc_nodash,
                primary_doc=primary_doc,
            )

            out_path = out_base / "raw" / "sec" / "filings" / f"CIK{cik_to_10(cik)}" / acc_nodash / primary_doc

            if out_path.exists() and not refresh:
                downloaded += 1
                if downloaded >= max_filings:
                    break
                continue

            resp = client.get(url)
            if not resp.ok or not resp.data or looks_like_html_or_error(resp.data):
                errors.append(f"filing_download_fail:{form}:{accession}")
            else:
                atomic_write_bytes(out_path, resp.data)
                downloaded += 1

            if downloaded >= max_filings:
                break

    except Exception as e:
        errors.append(f"filings_exception:{type(e).__name__}:{e}")

    return downloaded, errors


# -----------------------------
# Price fetcher (Stooq)
# -----------------------------

STOOQ_CSV_URL_TMPL = "https://stooq.com/q/d/l/?s={symbol}&i=d"


def stooq_symbol_candidates(ticker: str) -> List[str]:
    """
    Create a list of candidate symbols for Stooq.
    For US tickers: AAPL -> AAPL.US
    Some share class tickers: BRK-B -> BRK-B.US (works), or BRK.B.US (sometimes)
    We'll try a few.
    """
    t = normalize_ticker(ticker)
    candidates: List[str] = []

    def add(sym: str) -> None:
        sym = sym.strip()
        if sym and sym not in candidates:
            candidates.append(sym)

    add(f"{t}.US")

    # Alternative punctuation variants
    if "-" in t:
        add(f"{t.replace('-', '.')}.US")
    if "." in t:
        add(f"{t.replace('.', '-')}.US")

    # Lowercase variants (some servers are picky)
    add(f"{t.lower()}.us")
    if "-" in t:
        add(f"{t.lower().replace('-', '.')}.us")
    if "." in t:
        add(f"{t.lower().replace('.', '-')}.us")

    return candidates


def looks_like_stooq_csv(data: bytes) -> bool:
    """
    Very lightweight validation: check header contains Date and Close.
    """
    try:
        head = data[:200].decode("utf-8", errors="ignore").strip()
    except Exception:
        return False
    if not head:
        return False
    if "<html" in head.lower():
        return False
    if "Date" not in head:
        return False
    if "Close" not in head:
        return False
    return True


def fetch_stooq_prices(
    client: HttpClient,
    ticker: str,
    out_path: Path,
    refresh: bool,
) -> Tuple[bool, Optional[str], str]:
    """
    Fetch daily historical prices CSV from Stooq for a ticker.
    Returns (ok, used_symbol, error_message).
    """
    if out_path.exists() and not refresh:
        try:
            if out_path.stat().st_size > 40:
                return True, None, ""
        except Exception:
            pass

    for sym in stooq_symbol_candidates(ticker):
        url = STOOQ_CSV_URL_TMPL.format(symbol=sym)
        resp = client.get(url)
        if not resp.ok:
            continue
        if not looks_like_stooq_csv(resp.data):
            continue
        atomic_write_bytes(out_path, resp.data)
        return True, sym, ""

    return False, None, "no_price_data"


# -----------------------------
# Manifest writers
# -----------------------------

def write_company_index_csv(path: Path, rows: List[CompanyMeta]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "ticker", "cik", "company_name", "sic", "sic_description", "exchanges",
        "sec_ok", "price_ok", "filings_downloaded", "errors",
        "sec_submissions_path", "sec_companyfacts_path", "price_path"
    ]
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            d = {
                "ticker": r.ticker,
                "cik": r.cik if r.cik is not None else "",
                "company_name": r.company_name or "",
                "sic": r.sic or "",
                "sic_description": r.sic_description or "",
                "exchanges": r.exchanges or "",
                "sec_ok": int(bool(r.sec_ok)),
                "price_ok": int(bool(r.price_ok)),
                "filings_downloaded": int(r.filings_downloaded),
                "errors": r.errors or "",
                "sec_submissions_path": r.paths.get("submissions", ""),
                "sec_companyfacts_path": r.paths.get("companyfacts", ""),
                "price_path": r.paths.get("prices", ""),
            }
            w.writerow(d)
    tmp.replace(path)


def write_fetch_report_json(path: Path, rows: List[CompanyMeta], args_dict: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "generated_at_utc": now_utc_iso(),
        "args": args_dict,
        "num_companies": len(rows),
        "companies": [asdict(r) for r in rows],
    }
    atomic_write_text(path, json.dumps(report, ensure_ascii=False, indent=2))


# -----------------------------
# Main pipeline
# -----------------------------

def run_stage1(
    tickers: List[str],
    out_dir: Path,
    sec_user_agent: str,
    requests_per_second: float,
    refresh: bool,
    skip_sec: bool,
    skip_prices: bool,
    download_filings: bool,
    forms: List[str],
    max_filings: int,
) -> int:
    out_dir = out_dir.resolve()
    raw_sec_dir = out_dir / "raw" / "sec"
    raw_prices_dir = out_dir / "raw" / "prices" / "stooq"
    derived_dir = out_dir / "derived"
    logs_dir = out_dir / "logs"

    logger = setup_logger(logs_dir / "stage1_fetch.log")
    logger.info("Stage 1 starting")
    logger.info(f"Output dir: {out_dir}")
    logger.info(f"Tickers: {tickers}")

    rate_limiter = RateLimiter(max_per_second=requests_per_second)
    client = HttpClient(
        user_agent=sec_user_agent,
        timeout=30.0,
        max_retries=4,
        backoff_base=0.9,
        rate_limiter=rate_limiter,
        logger=logger,
    )

    # 1) Ticker->CIK mapping
    ticker_map_path = raw_sec_dir / "company_tickers.json"
    ticker_to_cik: Dict[str, int] = {}
    if not skip_sec:
        logger.info("Fetching SEC ticker<->CIK map...")
        ticker_to_cik = load_or_fetch_ticker_cik_map(client, ticker_map_path, refresh=refresh)
        logger.info(f"Loaded CIK map size: {len(ticker_to_cik)}")
        if not ticker_to_cik:
            logger.warning("CIK map is empty. SEC requests may be blocked if User-Agent is missing/invalid.")
    else:
        logger.info("skip_sec=True, will not fetch SEC data.")

    results: List[CompanyMeta] = []

    for raw_t in tickers:
        t = normalize_ticker(raw_t)
        if not t:
            continue

        errors: List[str] = []
        paths: Dict[str, str] = {}

        cik = ticker_to_cik.get(t) if ticker_to_cik else None
        company_name = None
        sic = None
        sic_desc = None
        exchanges = None
        sec_ok = False
        price_ok = False
        filings_downloaded = 0

        submissions_obj: Optional[dict] = None

        # 2) SEC submissions + company facts
        if not skip_sec:
            if cik is None:
                errors.append("cik_not_found")
            else:
                cik10 = cik_to_10(cik)

                submissions_path = raw_sec_dir / "submissions" / f"CIK{cik10}.json"
                companyfacts_path = raw_sec_dir / "companyfacts" / f"CIK{cik10}.json"
                paths["submissions"] = str(submissions_path.relative_to(out_dir))
                paths["companyfacts"] = str(companyfacts_path.relative_to(out_dir))

                sub_url = SEC_SUBMISSIONS_URL_TMPL.format(cik10=cik10)
                facts_url = SEC_COMPANYFACTS_URL_TMPL.format(cik10=cik10)

                ok_sub, sub_obj, sub_err = fetch_json_cached(client, sub_url, submissions_path, refresh, logger)
                ok_facts, facts_obj, facts_err = fetch_json_cached(client, facts_url, companyfacts_path, refresh, logger)

                if not ok_sub:
                    errors.append(f"submissions:{sub_err or 'fail'}")
                if not ok_facts:
                    errors.append(f"companyfacts:{facts_err or 'fail'}")

                submissions_obj = sub_obj if isinstance(sub_obj, dict) else None

                # Extract metadata
                if isinstance(sub_obj, dict):
                    company_name = sub_obj.get("name") or company_name
                    sic = str(sub_obj.get("sic")) if sub_obj.get("sic") is not None else sic
                    sic_desc = sub_obj.get("sicDescription") or sic_desc
                    exch_list = sub_obj.get("exchanges")
                    if isinstance(exch_list, list):
                        exchanges = ",".join([str(x) for x in exch_list if x is not None])
                if isinstance(facts_obj, dict):
                    company_name = facts_obj.get("entityName") or company_name

                sec_ok = bool(ok_sub and ok_facts)

                # 2b) Optional: download filings
                if download_filings and submissions_obj and cik is not None:
                    f_count, f_errors = download_recent_filings(
                        client=client,
                        submissions_obj=submissions_obj,
                        cik=cik,
                        out_base=out_dir,
                        forms=forms,
                        max_filings=max(0, int(max_filings)),
                        refresh=refresh,
                        logger=logger,
                    )
                    filings_downloaded = int(f_count)
                    errors.extend(f_errors)

        # 3) Prices
        if not skip_prices:
            price_path = raw_prices_dir / f"{t}.csv"
            paths["prices"] = str(price_path.relative_to(out_dir))
            ok_price, used_sym, perr = fetch_stooq_prices(client, t, price_path, refresh)
            if not ok_price:
                errors.append(f"prices:{perr or 'fail'}")
            price_ok = bool(ok_price)
            if used_sym:
                paths["prices_symbol"] = used_sym
        else:
            logger.info("skip_prices=True, will not fetch price data.")

        cm = CompanyMeta(
            ticker=t,
            cik=cik,
            company_name=company_name,
            sic=sic,
            sic_description=sic_desc,
            exchanges=exchanges,
            sec_ok=sec_ok if not skip_sec else False,
            price_ok=price_ok if not skip_prices else False,
            filings_downloaded=filings_downloaded,
            errors=";".join([e for e in errors if e]),
            paths=paths,
        )
        results.append(cm)

        status = "OK" if (cm.sec_ok or skip_sec) and (cm.price_ok or skip_prices) else "WARN"
        logger.info(
            f"[{status}] {t} cik={cik or ''} sec_ok={cm.sec_ok} price_ok={cm.price_ok} "
            f"filings={cm.filings_downloaded} errors={cm.errors}"
        )

    # Write manifests
    write_company_index_csv(derived_dir / "company_index.csv", results)
    write_fetch_report_json(
        derived_dir / "fetch_report.json",
        results,
        args_dict={
            "tickers": tickers,
            "out_dir": str(out_dir),
            "refresh": refresh,
            "skip_sec": skip_sec,
            "skip_prices": skip_prices,
            "download_filings": download_filings,
            "forms": forms,
            "max_filings": max_filings,
            "requests_per_second": requests_per_second,
        },
    )

    logger.info("Stage 1 done.")
    logger.info(f"Index CSV: {derived_dir / 'company_index.csv'}")
    logger.info(f"Report JSON: {derived_dir / 'fetch_report.json'}")

    # Always exit 0 (no crash). Errors are in the manifest.
    return 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 1: Fetch SEC + price data (robust, no dependencies).")
    p.add_argument("--tickers", nargs="*", default=[], help="Tickers, e.g. AAPL MSFT NVDA")
    p.add_argument("--ticker-file", type=str, default="", help="Path to a text file with tickers (one per line).")
    p.add_argument("--out", type=str, default="data", help="Output directory")
    p.add_argument("--refresh", action="store_true", help="Re-download even if cached files exist.")
    p.add_argument("--skip-sec", action="store_true", help="Skip all SEC downloads.")
    p.add_argument("--skip-prices", action="store_true", help="Skip all price downloads.")
    p.add_argument("--requests-per-second", type=float, default=5.0, help="Global max request rate (default 5).")

    p.add_argument(
        "--sec-user-agent",
        type=str,
        default="",
        help="SEC required User-Agent (name + email). If empty, will use env SEC_USER_AGENT.",
    )

    p.add_argument(
        "--download-filings",
        action="store_true",
        help="Download recent filing primary documents (EDGAR Archives).",
    )
    p.add_argument(
        "--forms",
        nargs="*",
        default=["10-Q", "10-K"],
        help="Forms to download if --download-filings is set (default: 10-Q 10-K).",
    )
    p.add_argument(
        "--max-filings",
        type=int,
        default=10,
        help="Max number of filings to download per ticker (default 10).",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    tickers: List[str] = [normalize_ticker(t) for t in (args.tickers or []) if t.strip()]

    if args.ticker_file:
        tickers.extend(read_tickers_from_file(Path(args.ticker_file)))

    # Deduplicate while preserving order
    seen = set()
    deduped: List[str] = []
    for t in tickers:
        t = normalize_ticker(t)
        if t and t not in seen:
            deduped.append(t)
            seen.add(t)
    tickers = deduped

    if not tickers:
        print("No tickers provided. Example: python stage1_fetch.py --tickers AAPL MSFT")
        return 0

    sec_user_agent = args.sec_user_agent.strip() or os.environ.get("SEC_USER_AGENT", "").strip()
    if not sec_user_agent and not args.skip_sec:
        # We still run, but SEC may block. We warn loudly.
        sec_user_agent = "ExampleApp your_email@example.com"
        print(
            "WARNING: SEC User-Agent not provided. Set --sec-user-agent or env SEC_USER_AGENT.\n"
            "         Using placeholder User-Agent; SEC may return 403.\n"
        )

    try:
        return run_stage1(
            tickers=tickers,
            out_dir=Path(args.out),
            sec_user_agent=sec_user_agent,
            requests_per_second=float(args.requests_per_second),
            refresh=bool(args.refresh),
            skip_sec=bool(args.skip_sec),
            skip_prices=bool(args.skip_prices),
            download_filings=bool(args.download_filings),
            forms=[str(x) for x in (args.forms or [])],
            max_filings=int(args.max_filings),
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 0
    except Exception as e:
        # Last-resort catch to honor "no crash" requirement.
        print(f"FATAL (caught): {type(e).__name__}: {e}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
