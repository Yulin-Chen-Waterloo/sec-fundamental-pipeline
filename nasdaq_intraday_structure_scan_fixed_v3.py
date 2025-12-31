#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nasdaq_intraday_structure_scan.py

What it does
------------
Screen NASDAQ tickers for intraday "structure" patterns (trend continuation / reversal),
then rank by how often those patterns appear (probability per day).

Patterns (high-level, like your charts)
--------------------------------------
1) 顺势 (trend continuation)
   - Uptrend: HH + HL, then breakout above the last swing high
   - Downtrend: LL + LH, then breakdown below the last swing low

2) 反转 (structure reversal)
   - In downtrend: breakout above the last swing high (break of structure up)
   - In uptrend: breakdown below the last swing low (break of structure down)

Important Yahoo/yfinance limitation
-----------------------------------
Yahoo Finance DOES NOT provide true 3-minute bars for 1-year history.
If you need "1y @ 3m", you must use another data vendor.

This script still satisfies your "1 year" requirement by default using 60m bars:
    --period 1y --interval 60m
and it converts volume to an estimated "per 3 minutes" basis:
    avg_vol_3m = avg_vol_bar * (3 / interval_minutes)

If you want finer bars (more day-trade-like), you can run:
    --period 60d --interval 5m
but that is only ~60 days because of Yahoo limits.

Usage examples (Windows PowerShell)
-----------------------------------
1) Start from your alpha ranking CSV order (recommended):
   py nasdaq_intraday_structure_scan.py --ranking_csv out\\nasdaq_alpha_ranking_2025-12-19.csv --max_tickers 200

2) Full run (can take long):
   py nasdaq_intraday_structure_scan.py --ranking_csv out\\nasdaq_alpha_ranking_2025-12-19.csv

3) More day-trade-like but shorter history:
   py nasdaq_intraday_structure_scan.py --ranking_csv out\\nasdaq_alpha_ranking_2025-12-19.csv --period 60d --interval 5m

Outputs
-------
- out/structure_scan_results.jsonl            (resume-safe, one line per ticker)
- out/nasdaq_structure_rank_YYYY-MM-DD.csv    (final ranking)

Not investment advice.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yfinance as yf


NASDAQ_LISTED_URL = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
NY_TZ = "America/New_York"


# -----------------------------
# Helpers
# -----------------------------
def today_ymd() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d")


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def chunked(seq: Sequence[str], n: int) -> Iterable[List[str]]:
    for i in range(0, len(seq), n):
        yield list(seq[i : i + n])


def safe_float(x) -> float:
    try:
        if x is None:
            return float("nan")
        if isinstance(x, (float, int, np.floating, np.integer)):
            return float(x)
        if isinstance(x, str):
            x = x.replace(",", "").strip()
        return float(x)
    except Exception:
        return float("nan")


def interval_to_minutes(interval: str) -> float:
    """Convert Yahoo interval string to minutes."""
    s = interval.strip().lower()
    if s.endswith("m"):
        return float(s[:-1])
    if s.endswith("h"):
        return float(s[:-1]) * 60.0
    if s.endswith("d"):
        return float(s[:-1]) * 390.0  # roughly one US trading day in minutes
    raise ValueError(f"Unsupported interval: {interval}")


# -----------------------------
# Universe
# -----------------------------
def fetch_nasdaq_tickers(include_etfs: bool = False) -> List[str]:
    """
    Pull NASDAQ-listed symbols from NASDAQ Trader directory.
    """
    df = pd.read_csv(NASDAQ_LISTED_URL, sep="|", dtype=str)
    df = df[df["Symbol"].notna()]
    df = df[~df["Symbol"].str.contains("File Creation Time", na=False)]

    if "Test Issue" in df.columns:
        df = df[df["Test Issue"].fillna("N") == "N"]

    if not include_etfs and "ETF" in df.columns:
        df = df[df["ETF"].fillna("N") == "N"]

    tickers = df["Symbol"].astype(str).str.strip().tolist()
    tickers = [t.replace(".", "-") for t in tickers if t]
    return sorted(set(tickers))


def load_tickers_from_ranking_csv(path: Path) -> Tuple[List[str], Optional[pd.DataFrame]]:
    """
    Load alpha ranking csv produced by your previous script.
    Returns tickers in the file order + dataframe indexed by ticker (if parse succeeds).
    """
    df = pd.read_csv(path)
    if df.empty:
        return [], None

    # Common cases:
    # 1) file saved with index => first column is like "ticker" or unnamed.
    # 2) file has a 'ticker' column.
    if "ticker" in df.columns:
        tickers = df["ticker"].astype(str).tolist()
        df = df.set_index("ticker")
        return tickers, df

    # If first column looks like tickers (often "Unnamed: 0")
    first_col = df.columns[0]
    tickers = df[first_col].astype(str).tolist()
    df = df.set_index(first_col)
    df.index.name = "ticker"
    return tickers, df


# -----------------------------
# Daily last-close prescreen
# -----------------------------
def download_last_close(
    tickers: List[str],
    batch_size: int = 200,
    pause: float = 0.8,
    threads: bool = True,
) -> pd.Series:
    """
    Download last available daily close (or adj close) for tickers.
    Uses period=5d to be lightweight.
    Returns: Series indexed by ticker, value = last close float.
    """
    last_map: Dict[str, float] = {}

    for b, batch in enumerate(chunked(tickers, batch_size), start=1):
        try:
            data = yf.download(
                tickers=batch,
                period="5d",
                interval="1d",
                auto_adjust=False,
                group_by="column",
                progress=False,
                threads=threads,
            )
        except Exception as e:
            print(f"[WARN] daily batch {b} failed: {e}", file=sys.stderr)
            time.sleep(pause)
            continue

        # MultiIndex: first level fields, second level tickers
        if isinstance(data.columns, pd.MultiIndex):
            field = "Adj Close" if ("Adj Close" in data.columns.get_level_values(0)) else "Close"
            if field in data.columns.get_level_values(0):
                df_field = data[field]
            else:
                df_field = pd.DataFrame(index=data.index)
        else:
            # single ticker (rare here)
            field = "Adj Close" if "Adj Close" in data.columns else "Close"
            df_field = data[[field]].rename(columns={field: batch[0]}) if field in data.columns else pd.DataFrame(index=data.index)

        if df_field is not None and not df_field.empty:
            for t in df_field.columns:
                s = pd.to_numeric(df_field[t], errors="coerce").dropna()
                if s.empty:
                    continue
                last_map[str(t)] = float(s.iloc[-1])

        time.sleep(pause)

    return pd.Series(last_map, name="last_close")


# -----------------------------
# Intraday download + filtering
# -----------------------------
def download_intraday_one(
    ticker: str,
    period: str,
    interval: str,
    pause: float = 0.6,
) -> pd.DataFrame:
    """Download intraday bars for a single ticker.

    Why this exists:
    - yfinance/yahoo sometimes returns a MultiIndex columns DataFrame even for a single ticker,
      and calling df.columns.astype(str) will raise:
        "Setting a MultiIndex dtype to anything other than object is not supported"

    Strategy:
    1) Prefer Ticker().history() (usually returns single-level columns)
    2) Fallback to yf.download()
    3) If MultiIndex columns, safely extract OHLCV.
    """
    df = pd.DataFrame()

    # 1) Prefer .history() to avoid MultiIndex columns
    try:
        tk = yf.Ticker(ticker)
        df = tk.history(
            period=period,
            interval=interval,
            auto_adjust=False,
            prepost=False,
            actions=False,
        )
    except Exception:
        df = pd.DataFrame()

    # 2) Fallback to download() if needed
    if df is None or df.empty:
        try:
            df = yf.download(
                tickers=ticker,
                period=period,
                interval=interval,
                auto_adjust=False,
                group_by="column",
                progress=False,
                threads=False,
                prepost=False,
            )
        except Exception as e:
            time.sleep(pause)
            raise RuntimeError(f"download failed: {e}") from e

    time.sleep(pause)

    if df is None or df.empty:
        return pd.DataFrame()

    # 3) Normalize columns to single-level OHLCV
    need = ["Open", "High", "Low", "Close", "Volume"]

    if isinstance(df.columns, pd.MultiIndex):
        # Try both (field, ticker) and (ticker, field)
        lvl0 = df.columns.get_level_values(0)
        lvl1 = df.columns.get_level_values(1)

        lvl0_lower = [str(x).strip().lower() for x in lvl0]
        lvl1_lower = [str(x).strip().lower() for x in lvl1]
        need_lower = [c.lower() for c in need]

        out = pd.DataFrame(index=df.index)

        def pick_ticker_col(sub: pd.DataFrame) -> pd.Series:
            if not isinstance(sub, pd.DataFrame):
                return pd.to_numeric(sub, errors="coerce")
            # Prefer exact ticker match (case-insensitive)
            for col in sub.columns:
                if str(col).strip().upper() == ticker.upper():
                    return pd.to_numeric(sub[col], errors="coerce")
            return pd.to_numeric(sub.iloc[:, 0], errors="coerce")

        if set(need_lower).issubset(set(lvl0_lower)):
            # Level 0 is fields
            for field in need:
                # find actual label in level 0 (case-insensitive)
                actual = None
                for lbl in df.columns.levels[0]:
                    if str(lbl).strip().lower() == field.lower():
                        actual = lbl
                        break
                if actual is None:
                    continue
                sub = df[actual]
                out[field] = pick_ticker_col(sub)
            df = out
        elif set(need_lower).issubset(set(lvl1_lower)):
            # Level 1 is fields
            for field in need:
                actual = None
                for lbl in df.columns.levels[1]:
                    if str(lbl).strip().lower() == field.lower():
                        actual = lbl
                        break
                if actual is None:
                    continue
                sub = df.xs(actual, axis=1, level=1)
                out[field] = pick_ticker_col(sub)
            df = out
        else:
            return pd.DataFrame()
    else:
        # Single-level columns
        cols_lower = {str(c).strip().lower(): c for c in df.columns}
        # Allow lowercase variants
        for field in need:
            if field.lower() not in cols_lower:
                return pd.DataFrame()
        df = df[[cols_lower["open"], cols_lower["high"], cols_lower["low"], cols_lower["close"], cols_lower["volume"]]].copy()
        df.columns = need

    # Cleanup
    df = df.dropna(subset=["Close"])
    return df

def to_ny_timezone(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure index is America/New_York timezone.

    Yahoo/yfinance intraday indices are usually tz-aware (often UTC). Sometimes they are tz-naive.
    If tz-naive, we *first* assume UTC and convert to NY, then sanity-check whether bars fall into
    regular session. If that looks wrong, we fall back to localizing as NY.
    """
    if df.empty:
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        return df

    idx = df.index

    # tz-aware -> convert
    if idx.tz is not None:
        try:
            out = df.copy()
            out.index = idx.tz_convert(NY_TZ)
            return out
        except Exception:
            return df

    # tz-naive -> try UTC->NY, sanity-check, else NY
    try:
        df_utc = df.copy()
        df_utc.index = idx.tz_localize("UTC").tz_convert(NY_TZ)
        try:
            in_session = df_utc.between_time("09:30", "16:00")
            frac = len(in_session) / max(1, len(df_utc))
        except Exception:
            frac = 1.0

        if frac < 0.2:
            df_ny = df.copy()
            df_ny.index = idx.tz_localize(NY_TZ)
            return df_ny
        return df_utc
    except Exception:
        try:
            df_ny = df.copy()
            df_ny.index = idx.tz_localize(NY_TZ)
            return df_ny
        except Exception:
            return df



def filter_regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only regular trading hours 09:30-16:00 NY time (approx).
    """
    if df.empty:
        return df
    df = to_ny_timezone(df)

    if isinstance(df.index, pd.DatetimeIndex):
        try:
            df = df.between_time("09:30", "16:00")
        except Exception:
            # If between_time fails (rare), do a manual mask
            t = df.index.time
            start = dt.time(9, 30)
            end = dt.time(16, 0)
            mask = np.array([(ti >= start and ti <= end) for ti in t], dtype=bool)
            df = df.loc[mask]
    return df


# -----------------------------
# Pivots + structure signals
# -----------------------------
Pivot = Tuple[int, str, float]  # (bar_index, 'H' or 'L', price)


def find_pivots(high: np.ndarray, low: np.ndarray, n: int = 2) -> List[Pivot]:
    """
    Simple fractal pivot detection with 'unique' extrema to avoid flats.
    Returns a cleaned list of alternating pivot highs/lows.
    """
    L = len(high)
    pivots: List[Pivot] = []
    if L < 2 * n + 1:
        return pivots

    for i in range(n, L - n):
        h = high[i]
        if np.isfinite(h):
            left = high[i - n : i]
            right = high[i + 1 : i + n + 1]
            if len(left) and len(right):
                if h > np.nanmax(left) and h > np.nanmax(right):
                    pivots.append((i, "H", float(h)))

        l = low[i]
        if np.isfinite(l):
            left = low[i - n : i]
            right = low[i + 1 : i + n + 1]
            if len(left) and len(right):
                if l < np.nanmin(left) and l < np.nanmin(right):
                    pivots.append((i, "L", float(l)))

    pivots.sort(key=lambda x: x[0])

    # Remove consecutive same-type pivots by keeping the more extreme one
    cleaned: List[Pivot] = []
    for p in pivots:
        if not cleaned:
            cleaned.append(p)
            continue
        last = cleaned[-1]
        if p[1] == last[1]:
            # same type
            if p[1] == "H" and p[2] >= last[2]:
                cleaned[-1] = p
            elif p[1] == "L" and p[2] <= last[2]:
                cleaned[-1] = p
        else:
            cleaned.append(p)

    return cleaned


def scan_day_signals(
    ohlcv: pd.DataFrame,
    pivot_n: int = 2,
    buffer_bps: float = 0.0,
) -> Dict[str, int]:
    """
    Scan one day's intraday bars for:
      - trend continuation events
      - reversal events
    using pivots + break-of-structure logic.

    Returns counters:
      trend_events, reversal_events, bull_trend_events, bear_trend_events,
      bull_rev_events, bear_rev_events
    """
    highs = pd.to_numeric(ohlcv["High"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(ohlcv["Low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(ohlcv["Close"], errors="coerce").to_numpy(dtype=float)

    pivots = find_pivots(highs, lows, n=pivot_n)
    pivot_highs = {i: price for (i, typ, price) in pivots if typ == "H"}
    pivot_lows = {i: price for (i, typ, price) in pivots if typ == "L"}

    last_highs: List[float] = []
    last_lows: List[float] = []

    trend_state = "range"  # 'up' | 'down' | 'range'
    prev_close = float("nan")

    trend_events = 0
    reversal_events = 0
    bull_trend_events = 0
    bear_trend_events = 0
    bull_rev_events = 0
    bear_rev_events = 0

    for i in range(len(closes)):
        if i in pivot_highs:
            last_highs.append(pivot_highs[i])
        if i in pivot_lows:
            last_lows.append(pivot_lows[i])

        if len(last_highs) >= 2 and len(last_lows) >= 2:
            if last_highs[-1] > last_highs[-2] and last_lows[-1] > last_lows[-2]:
                trend_state = "up"
            elif last_highs[-1] < last_highs[-2] and last_lows[-1] < last_lows[-2]:
                trend_state = "down"
            else:
                trend_state = "range"

        swing_high = last_highs[-1] if last_highs else float("nan")
        swing_low = last_lows[-1] if last_lows else float("nan")

        c = closes[i]
        if not (np.isfinite(prev_close) and np.isfinite(c)):
            prev_close = c
            continue

        # Convert buffer from bps to absolute price levels
        bh = swing_high * buffer_bps / 10000.0 if np.isfinite(swing_high) else float("nan")
        bl = swing_low * buffer_bps / 10000.0 if np.isfinite(swing_low) else float("nan")

        # 顺势：沿当前趋势方向突破
        if trend_state == "up" and np.isfinite(swing_high):
            if prev_close <= (swing_high + bh) and c > (swing_high + bh):
                trend_events += 1
                bull_trend_events += 1

        if trend_state == "down" and np.isfinite(swing_low):
            if prev_close >= (swing_low - bl) and c < (swing_low - bl):
                trend_events += 1
                bear_trend_events += 1

        # 反转：对趋势的关键结构位发生反向突破
        if trend_state == "down" and np.isfinite(swing_high):
            if prev_close <= (swing_high + bh) and c > (swing_high + bh):
                reversal_events += 1
                bull_rev_events += 1

        if trend_state == "up" and np.isfinite(swing_low):
            if prev_close >= (swing_low - bl) and c < (swing_low - bl):
                reversal_events += 1
                bear_rev_events += 1

        prev_close = c

    return {
        "trend_events": trend_events,
        "reversal_events": reversal_events,
        "bull_trend_events": bull_trend_events,
        "bear_trend_events": bear_trend_events,
        "bull_rev_events": bull_rev_events,
        "bear_rev_events": bear_rev_events,
    }


def analyze_ticker_intraday(
    df: pd.DataFrame,
    interval_minutes: float,
    pivot_n: int,
    buffer_bps: float,
    min_bars_per_day: int,
) -> Dict[str, float]:
    """
    Analyze one ticker intraday dataframe (RTH only).
    Returns day-level rates + event counts.
    """
    if df.empty:
        return {"sample_days": 0}

    df = df.copy()
    # Use date in NY time if possible (index already NY tz after filter_regular_session)
    if isinstance(df.index, pd.DatetimeIndex):
        df["date"] = df.index.date
    else:
        # should not happen
        df["date"] = pd.NaT

    days = 0
    trend_days = 0
    reversal_days = 0
    any_days = 0

    trend_events_total = 0
    reversal_events_total = 0
    bull_trend_total = 0
    bear_trend_total = 0
    bull_rev_total = 0
    bear_rev_total = 0

    for _, g in df.groupby("date"):
        if len(g) < int(min_bars_per_day):
            continue
        days += 1

        counts = scan_day_signals(g, pivot_n=pivot_n, buffer_bps=buffer_bps)

        trend_events = int(counts["trend_events"])
        reversal_events = int(counts["reversal_events"])

        trend_events_total += trend_events
        reversal_events_total += reversal_events

        bull_trend_total += int(counts["bull_trend_events"])
        bear_trend_total += int(counts["bear_trend_events"])
        bull_rev_total += int(counts["bull_rev_events"])
        bear_rev_total += int(counts["bear_rev_events"])

        has_trend = trend_events > 0
        has_rev = reversal_events > 0

        if has_trend:
            trend_days += 1
        if has_rev:
            reversal_days += 1
        if has_trend or has_rev:
            any_days += 1

    if days == 0:
        return {"sample_days": 0}

    return {
        "sample_days": float(days),
        "trend_days": float(trend_days),
        "reversal_days": float(reversal_days),
        "any_days": float(any_days),
        "trend_events": float(trend_events_total),
        "reversal_events": float(reversal_events_total),
        "bull_trend_events": float(bull_trend_total),
        "bear_trend_events": float(bear_trend_total),
        "bull_rev_events": float(bull_rev_total),
        "bear_rev_events": float(bear_rev_total),
    }


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="NASDAQ intraday structure scan (trend/reversal frequency).")

    # Universe
    parser.add_argument("--ranking_csv", default="", help="Path to alpha ranking CSV (optional, used for scan order & join).")
    parser.add_argument("--include_etfs", action="store_true", help="Include ETFs in NASDAQ universe.")
    parser.add_argument("--max_tickers", type=int, default=0, help="Debug: limit number of tickers scanned (0 = all).")

    # Data
    parser.add_argument("--period", default="1y", help="yfinance period (default 1y). For finer intraday use 60d etc.")
    parser.add_argument("--interval", default="60m", help="yfinance interval (default 60m). Eg 60m, 5m.")
    parser.add_argument("--pause", type=float, default=0.6, help="Sleep seconds between Yahoo calls.")
    parser.add_argument("--daily_batch_size", type=int, default=200, help="Batch size for daily last-close prescreen.")
    parser.add_argument("--threads", action="store_true", help="Use threads in yfinance batch downloads (daily prescreen).")

    # Filters
    parser.add_argument("--min_price", type=float, default=100.0, help="Min last price (>=).")
    parser.add_argument("--min_vol_3m", type=float, default=100.0, help="Min avg volume per 3 minutes (>=).")
    parser.add_argument("--min_days", type=int, default=30, help="Min number of valid trading days in sample to keep ticker.")

    # Structure params
    parser.add_argument("--pivot_n", type=int, default=2, help="Pivot lookback bars on each side (2~5 typical).")
    parser.add_argument("--buffer_bps", type=float, default=0.0, help="Breakout buffer in bps (0 = no buffer).")
    parser.add_argument("--min_bars_per_day", type=int, default=0, help="Min bars per day to consider (0 = auto).")

    # Output & resume
    parser.add_argument("--out_dir", default="out", help="Output directory.")
    parser.add_argument("--no_resume", action="store_true", help="Disable resume (recompute everything).")

    args = parser.parse_args()

    out_dir = ensure_dir(Path(args.out_dir))
    resume = not args.no_resume

    interval_minutes = interval_to_minutes(args.interval)
    if args.min_bars_per_day and args.min_bars_per_day > 0:
        min_bars_per_day = int(args.min_bars_per_day)
    else:
        # Auto default based on bar size
        if interval_minutes >= 60:
            min_bars_per_day = 5
        elif interval_minutes >= 15:
            min_bars_per_day = 15
        else:
            min_bars_per_day = 40

    # --- Load tickers ---
    ranking_df: Optional[pd.DataFrame] = None
    if args.ranking_csv:
        ranking_path = Path(args.ranking_csv)
        if not ranking_path.exists():
            print(f"[ERROR] ranking_csv not found: {ranking_path}", file=sys.stderr)
            sys.exit(1)
        tickers, ranking_df = load_tickers_from_ranking_csv(ranking_path)
        tickers = [t.replace(".", "-") for t in tickers]
        print(f"[INFO] Loaded {len(tickers)} tickers from ranking CSV (scan order).")
    else:
        tickers = fetch_nasdaq_tickers(include_etfs=args.include_etfs)
        print(f"[INFO] Loaded NASDAQ universe tickers: {len(tickers)}")

    if args.max_tickers and args.max_tickers > 0:
        tickers = tickers[: args.max_tickers]
        print(f"[INFO] Limiting to first {len(tickers)} tickers (debug).")

    # --- Prescreen: last close (price) + (optional) avg daily volume estimate from ranking ---
    print("[INFO] Prescreen: downloading last close (daily, period=5d) ...")
    last_close = download_last_close(
        tickers=tickers,
        batch_size=args.daily_batch_size,
        pause=max(0.2, args.pause),
        threads=args.threads,
    )

    avg_daily_vol_from_ranking: Optional[pd.Series] = None
    if ranking_df is not None and "avg_volume" in ranking_df.columns:
        avg_daily_vol_from_ranking = pd.to_numeric(ranking_df["avg_volume"], errors="coerce")
        print("[INFO] Prescreen: using avg_volume from ranking CSV as avg daily volume estimate.")

    candidates: List[str] = []
    for t in tickers:
        lp = safe_float(last_close.get(t))
        if not np.isfinite(lp) or lp < float(args.min_price):
            continue

        # Volume prescreen (rough): daily avg volume / 130 ≈ per-3min avg shares
        if avg_daily_vol_from_ranking is not None:
            dv = safe_float(avg_daily_vol_from_ranking.get(t))
            if np.isfinite(dv):
                vol_3m_est = dv / 130.0
                if vol_3m_est < float(args.min_vol_3m):
                    continue

        candidates.append(t)

    print(f"[INFO] Candidates after prescreen: {len(candidates)}")

    # --- Resume file ---
    results_jsonl = out_dir / "structure_scan_results.jsonl"
    done: set[str] = set()
    if resume and results_jsonl.exists():
        try:
            with results_jsonl.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        tt = obj.get("ticker")
                        if isinstance(tt, str) and tt:
                            done.add(tt)
                    except Exception:
                        continue
            if done:
                print(f"[INFO] Resume enabled. Already processed: {len(done)} tickers.")
        except Exception:
            pass

    # --- Process tickers ---
    processed_count = 0
    kept_count = 0

    with results_jsonl.open("a" if (resume and results_jsonl.exists()) else "w", encoding="utf-8") as f:
        for i, t in enumerate(candidates, start=1):
            if t in done:
                continue

            processed_count += 1
            if processed_count % 25 == 1:
                print(f"[INFO] Progress: {processed_count} / {len(candidates)} (ticker={t})")

            row: Dict[str, object] = {"ticker": t}
            row["interval"] = args.interval
            row["period"] = args.period
            row["min_bars_per_day"] = min_bars_per_day

            lp = safe_float(last_close.get(t))
            row["last_close_daily"] = lp

            try:
                df = download_intraday_one(t, period=args.period, interval=args.interval, pause=args.pause)
            except Exception as e:
                row["error"] = str(e)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue

            df = filter_regular_session(df)
            if df.empty:
                row["error"] = "empty intraday after session filter"
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue

            # Last close from intraday sample
            try:
                last_px = float(pd.to_numeric(df["Close"], errors="coerce").dropna().iloc[-1])
            except Exception:
                last_px = float("nan")
            row["last_close_intraday"] = last_px

            # Average volume per bar -> per 3 minutes equivalent
            vol_series = pd.to_numeric(df["Volume"], errors="coerce").dropna()
            if vol_series.empty:
                row["error"] = "no volume data"
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue

            avg_vol_bar = float(vol_series.mean())
            avg_vol_3m = avg_vol_bar * (3.0 / interval_minutes) if interval_minutes > 0 else float("nan")

            row["avg_vol_bar"] = avg_vol_bar
            row["avg_vol_3m"] = avg_vol_3m

            # Enforce filters using intraday-derived values too
            if (not np.isfinite(last_px)) or last_px < float(args.min_price):
                row["skipped"] = "price_filter"
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue

            if (not np.isfinite(avg_vol_3m)) or avg_vol_3m < float(args.min_vol_3m):
                row["skipped"] = "volume_filter"
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue

            metrics = analyze_ticker_intraday(
                df=df,
                interval_minutes=interval_minutes,
                pivot_n=int(args.pivot_n),
                buffer_bps=float(args.buffer_bps),
                min_bars_per_day=min_bars_per_day,
            )

            if int(metrics.get("sample_days", 0)) < int(args.min_days):
                row.update(metrics)
                row["skipped"] = "min_days"
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue

            row.update(metrics)
            kept_count += 1

            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    print(f"[INFO] Finished processing candidates. kept_count={kept_count}")

    # --- Finalize ranking ---
    records: List[Dict[str, object]] = []
    try:
        with results_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except Exception:
                    continue
    except Exception as e:
        print(f"[ERROR] failed reading results jsonl: {e}", file=sys.stderr)
        sys.exit(1)

    if not records:
        print("[ERROR] No results. Check network / Yahoo access / parameters.", file=sys.stderr)
        sys.exit(1)

    res = pd.DataFrame(records)
    if "ticker" not in res.columns:
        print("[ERROR] result file missing ticker column.", file=sys.stderr)
        sys.exit(1)

    res = res.set_index("ticker")

    # Keep only fully computed (not skipped / not error)
    computed = res.copy()
    if "error" in computed.columns:
        computed = computed[computed["error"].isna()]
    if "skipped" in computed.columns:
        computed = computed[computed["skipped"].isna()]

    # numeric conversions
    for c in [
        "sample_days",
        "trend_days",
        "reversal_days",
        "any_days",
        "trend_events",
        "reversal_events",
        "avg_vol_3m",
        "last_close_intraday",
    ]:
        if c in computed.columns:
            computed[c] = pd.to_numeric(computed[c], errors="coerce")

    computed_required_cols = [
        "sample_days",
        "trend_days",
        "reversal_days",
        "any_days",
        "trend_events",
        "reversal_events",
        "avg_vol_3m",
        "last_close_intraday",
    ]
    for c in computed_required_cols:
        if c not in computed.columns:
            computed[c] = np.nan

    computed = computed.dropna(subset=["sample_days", "avg_vol_3m", "last_close_intraday"])
    computed = computed[computed["sample_days"] >= int(args.min_days)]
    computed = computed[computed["last_close_intraday"] >= float(args.min_price)]
    computed = computed[computed["avg_vol_3m"] >= float(args.min_vol_3m)]

    if computed.empty:
        print("[WARN] No tickers passed the intraday structure filters.", file=sys.stderr)

        # Diagnose why (use the full res table which includes skipped/error rows)
        if "skipped" in res.columns:
            try:
                skipped_counts = res["skipped"].value_counts(dropna=False).head(20)
                print("\n[SKIPPED COUNTS]\n" + skipped_counts.to_string(), file=sys.stderr)
            except Exception:
                pass
        if "error" in res.columns:
            try:
                error_counts = res["error"].value_counts(dropna=False).head(20)
                print("\n[ERROR COUNTS]\n" + error_counts.to_string(), file=sys.stderr)
            except Exception:
                pass

        out_csv = out_dir / f"nasdaq_structure_rank_{today_ymd()}.csv"
        computed.to_csv(out_csv)
        print(f"[INFO] Saved (empty) final ranking: {out_csv}")
        return


    # rates
    computed["trend_rate"] = computed["trend_days"] / computed["sample_days"]
    computed["reversal_rate"] = computed["reversal_days"] / computed["sample_days"]
    computed["any_rate"] = computed["any_days"] / computed["sample_days"]
    computed["trend_events_per_day"] = computed["trend_events"] / computed["sample_days"]
    computed["reversal_events_per_day"] = computed["reversal_events"] / computed["sample_days"]

    # Join alpha ranking info if provided
    if ranking_df is not None:
        # ensure numeric in ranking
        joined = computed.join(ranking_df, how="left", rsuffix="_alpha")
    else:
        joined = computed

    # Sort: "顺势/反转几率越高者排序为好"
    sort_cols = ["any_rate", "reversal_rate", "trend_rate", "avg_vol_3m"]
    sort_cols = [c for c in sort_cols if c in joined.columns]
    joined = joined.sort_values(sort_cols, ascending=[False] * len(sort_cols))

    out_csv = out_dir / f"nasdaq_structure_rank_{today_ymd()}.csv"
    joined.to_csv(out_csv)

    print(f"[INFO] Saved final ranking: {out_csv}")
    # preview top 20
    preview_cols = [
        "any_rate",
        "reversal_rate",
        "trend_rate",
        "sample_days",
        "avg_vol_3m",
        "last_close_intraday",
        "trend_events_per_day",
        "reversal_events_per_day",
    ]
    preview_cols += [c for c in ["alpha_ratio", "ret_1y"] if c in joined.columns]
    preview_cols = [c for c in preview_cols if c in joined.columns]

    print("\n[TOP 20 PREVIEW]")
    try:
        print(joined.head(20)[preview_cols].to_string())
    except Exception:
        print(joined.head(20).to_string())


if __name__ == "__main__":
    main()
