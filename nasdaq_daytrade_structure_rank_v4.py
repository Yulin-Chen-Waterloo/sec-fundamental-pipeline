#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
nasdaq_daytrade_structure_rank_v4.py

Your requested workflow (in order)
----------------------------------
1) 必须先 "跑赢大盘" ：从 alpha ranking CSV 里筛出 alpha_ratio > 0 的股票（可调阈值）
2) 在跑赢大盘的基础上，再筛选：
   - 价格 >= 100
   - 平均每 3 分钟成交量 >= 100  （用当前 interval 的成交量换算成 3m 等价）
3) 只统计 “白天 RTH (09:30-16:00, NY time)” 的顺势/反转结构出现概率
4) 最终按“顺势或反转几率”从高到低排序（并把 alpha 作为次级排序）

Important Yahoo/yfinance limitation
-----------------------------------
Yahoo Finance 无法提供 “1 年的 3 分钟K线”。
所以默认用：
    --period 1y --interval 60m
并把成交量换算为 “每3分钟等价成交量”:
    avg_vol_3m = avg_vol_bar * (3 / interval_minutes)

如果你想更贴近 day trade 的结构（更细粒度），只能用较短历史，例如：
    --period 60d --interval 5m

Usage (Windows PowerShell)
--------------------------
# ① 确保你的 alpha ranking 是全量 NASDAQ（不要 --max_tickers）
# py nasdaq_alpha_scan.py --no_fundamentals

# ② 从 alpha ranking 扫 day-trade 结构（只保留跑赢大盘的股票）
py nasdaq_daytrade_structure_rank_v4.py --ranking_csv out\nasdaq_alpha_ranking_2025-12-19.csv --no_resume

# ③ 调试：只跑前 300 个 alpha 排名前列
py nasdaq_daytrade_structure_rank_v4.py --ranking_csv out\nasdaq_alpha_ranking_2025-12-19.csv --top_alpha_n 300 --no_resume

Outputs
-------
- out/structure_scan_results_v4.jsonl
- out/nasdaq_daytrade_structure_rank_YYYY-MM-DD.csv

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
    s = interval.strip().lower()
    if s.endswith("m"):
        return float(s[:-1])
    if s.endswith("h"):
        return float(s[:-1]) * 60.0
    if s.endswith("d"):
        return float(s[:-1]) * 390.0
    raise ValueError(f"Unsupported interval: {interval}")


# -----------------------------
# Universe / ranking load
# -----------------------------
def fetch_nasdaq_tickers(include_etfs: bool = False) -> List[str]:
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


def load_ranking_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        raise RuntimeError(f"Ranking CSV is empty: {path}")

    if "ticker" in df.columns:
        df["ticker"] = df["ticker"].astype(str)
        df = df.set_index("ticker")
    else:
        first_col = df.columns[0]
        df[first_col] = df[first_col].astype(str)
        df = df.set_index(first_col)
        df.index.name = "ticker"

    # normalize index tickers
    df.index = df.index.astype(str).str.replace(".", "-", regex=False)

    # Ensure numeric columns are numeric
    for c in ["alpha_ratio", "alpha_diff", "ret_1y", "avg_volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Sort by alpha if available
    if "alpha_ratio" in df.columns and df["alpha_ratio"].notna().any():
        df = df.sort_values("alpha_ratio", ascending=False)
    elif "alpha_diff" in df.columns and df["alpha_diff"].notna().any():
        df = df.sort_values("alpha_diff", ascending=False)
    elif "ret_1y" in df.columns and df["ret_1y"].notna().any():
        df = df.sort_values("ret_1y", ascending=False)

    return df


# -----------------------------
# Prescreen daily last price
# -----------------------------
def download_last_close(
    tickers: List[str],
    batch_size: int = 200,
    pause: float = 0.6,
    threads: bool = True,
) -> pd.Series:
    last_map: Dict[str, float] = {}

    for batch in chunked(tickers, batch_size):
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
        except Exception:
            time.sleep(pause)
            continue

        if isinstance(data.columns, pd.MultiIndex):
            field = "Adj Close" if ("Adj Close" in data.columns.get_level_values(0)) else "Close"
            if field in data.columns.get_level_values(0):
                df_field = data[field]
            else:
                df_field = pd.DataFrame(index=data.index)
        else:
            field = "Adj Close" if "Adj Close" in data.columns else "Close"
            if field in data.columns:
                df_field = data[[field]].rename(columns={field: batch[0]})
            else:
                df_field = pd.DataFrame(index=data.index)

        if df_field is not None and not df_field.empty:
            for t in df_field.columns:
                s = pd.to_numeric(df_field[t], errors="coerce").dropna()
                if s.empty:
                    continue
                last_map[str(t)] = float(s.iloc[-1])

        time.sleep(pause)

    return pd.Series(last_map, name="last_close")


# -----------------------------
# Intraday download + session filter
# -----------------------------
def download_intraday_one(
    ticker: str,
    period: str,
    interval: str,
    pause: float = 0.6,
    timeout: int = 12,
) -> pd.DataFrame:
    """
    Prefer Ticker().history because it typically avoids MultiIndex columns.
    Fallback to yf.download if needed.
    """
    df = pd.DataFrame()

    try:
        tk = yf.Ticker(ticker)
        df = tk.history(
            period=period,
            interval=interval,
            auto_adjust=False,
            actions=False,
            prepost=False,
            timeout=timeout,
        )
    except Exception:
        df = pd.DataFrame()
    finally:
        time.sleep(pause)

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
                timeout=timeout,
            )
        except Exception:
            df = pd.DataFrame()
        finally:
            time.sleep(pause)

    if df is None or df.empty:
        return pd.DataFrame()

    # Standardize columns (some returns include lowercase or extra columns)
    cols = {str(c).lower(): c for c in df.columns}
    def pick(name: str) -> Optional[str]:
        return cols.get(name.lower())

    need = ["open", "high", "low", "close", "volume"]
    picked = [pick(n) for n in need]
    if any(p is None for p in picked):
        return pd.DataFrame()

    out = df[[picked[0], picked[1], picked[2], picked[3], picked[4]]].copy()
    out.columns = ["Open", "High", "Low", "Close", "Volume"]
    out = out.dropna(subset=["Close"])
    return out


def _between_time_safe(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    if df.empty:
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        return df
    try:
        return df.between_time(start, end)
    except Exception:
        t = df.index.time
        s = dt.time(int(start.split(":")[0]), int(start.split(":")[1]))
        e = dt.time(int(end.split(":")[0]), int(end.split(":")[1]))
        mask = np.array([(ti >= s and ti <= e) for ti in t], dtype=bool)
        return df.loc[mask]


def filter_regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only RTH (09:30-16:00) in NY time.
    Robust for tz-naive index by trying both:
      - interpret as NY
      - interpret as UTC -> convert to NY
    Choose whichever yields more rows.
    """
    if df.empty:
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        return df

    idx = df.index
    if idx.tz is None:
        # Try interpret as NY
        a = df.copy()
        try:
            a.index = a.index.tz_localize(NY_TZ)
            a = _between_time_safe(a, "09:30", "16:00")
        except Exception:
            a = pd.DataFrame()

        # Try interpret as UTC -> NY
        b = df.copy()
        try:
            b.index = b.index.tz_localize("UTC").tz_convert(NY_TZ)
            b = _between_time_safe(b, "09:30", "16:00")
        except Exception:
            b = pd.DataFrame()

        # Choose the one with more rows (and more unique dates as tie-break)
        if a.empty and b.empty:
            return pd.DataFrame()
        if a.empty:
            return b
        if b.empty:
            return a

        a_days = a.index.normalize().nunique() if isinstance(a.index, pd.DatetimeIndex) else 0
        b_days = b.index.normalize().nunique() if isinstance(b.index, pd.DatetimeIndex) else 0
        if b_days > a_days:
            return b
        if a_days > b_days:
            return a
        return b if len(b) > len(a) else a

    # tz-aware
    out = df.copy()
    try:
        out.index = out.index.tz_convert(NY_TZ)
    except Exception:
        pass
    out = _between_time_safe(out, "09:30", "16:00")
    return out


# -----------------------------
# Pivots + continuous structure scan
# -----------------------------
Pivot = Tuple[int, str, float]  # (bar_index, 'H' or 'L', price)


def find_pivots(high: np.ndarray, low: np.ndarray, n: int = 2) -> List[Pivot]:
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
            if p[1] == "H" and p[2] >= last[2]:
                cleaned[-1] = p
            elif p[1] == "L" and p[2] <= last[2]:
                cleaned[-1] = p
        else:
            cleaned.append(p)

    return cleaned


def scan_signals_continuous(
    df: pd.DataFrame,
    pivot_n: int,
    buffer_bps: float,
    valid_dates: set,
) -> Dict[str, float]:
    """
    Continuous scan across the full intraday series (RTH only),
    then compute day-level probabilities.

    Returns:
      sample_days, trend_days, reversal_days, any_days,
      trend_events, reversal_events,
      bull/bear breakdown...
    """
    highs = pd.to_numeric(df["High"], errors="coerce").to_numpy(dtype=float)
    lows = pd.to_numeric(df["Low"], errors="coerce").to_numpy(dtype=float)
    closes = pd.to_numeric(df["Close"], errors="coerce").to_numpy(dtype=float)

    pivots = find_pivots(highs, lows, n=pivot_n)
    pivot_highs = {i: price for (i, typ, price) in pivots if typ == "H"}
    pivot_lows = {i: price for (i, typ, price) in pivots if typ == "L"}

    last_highs: List[float] = []
    last_lows: List[float] = []

    trend_state = "range"  # up/down/range

    trend_events = 0
    reversal_events = 0
    bull_trend_events = 0
    bear_trend_events = 0
    bull_rev_events = 0
    bear_rev_events = 0

    trend_dates: set = set()
    reversal_dates: set = set()

    # Use prev close crossing logic
    prev_close = closes[0] if len(closes) else float("nan")

    for i in range(1, len(closes)):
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

        date_i = df.index[i].date() if isinstance(df.index, pd.DatetimeIndex) else None
        if date_i is None or date_i not in valid_dates:
            prev_close = c
            continue

        bh = swing_high * buffer_bps / 10000.0 if np.isfinite(swing_high) else float("nan")
        bl = swing_low * buffer_bps / 10000.0 if np.isfinite(swing_low) else float("nan")

        # 顺势：沿趋势方向突破
        if trend_state == "up" and np.isfinite(swing_high):
            if prev_close <= (swing_high + bh) and c > (swing_high + bh):
                trend_events += 1
                bull_trend_events += 1
                trend_dates.add(date_i)

        if trend_state == "down" and np.isfinite(swing_low):
            if prev_close >= (swing_low - bl) and c < (swing_low - bl):
                trend_events += 1
                bear_trend_events += 1
                trend_dates.add(date_i)

        # 反转：对趋势的关键结构位发生反向突破（Break of Structure）
        if trend_state == "down" and np.isfinite(swing_high):
            if prev_close <= (swing_high + bh) and c > (swing_high + bh):
                reversal_events += 1
                bull_rev_events += 1
                reversal_dates.add(date_i)

        if trend_state == "up" and np.isfinite(swing_low):
            if prev_close >= (swing_low - bl) and c < (swing_low - bl):
                reversal_events += 1
                bear_rev_events += 1
                reversal_dates.add(date_i)

        prev_close = c

    any_dates = trend_dates.union(reversal_dates)

    sample_days = float(len(valid_dates))
    trend_days = float(len(trend_dates))
    reversal_days = float(len(reversal_dates))
    any_days = float(len(any_dates))

    return {
        "sample_days": sample_days,
        "trend_days": trend_days,
        "reversal_days": reversal_days,
        "any_days": any_days,
        "trend_events": float(trend_events),
        "reversal_events": float(reversal_events),
        "bull_trend_events": float(bull_trend_events),
        "bear_trend_events": float(bear_trend_events),
        "bull_rev_events": float(bull_rev_events),
        "bear_rev_events": float(bear_rev_events),
    }


def analyze_ticker_intraday(
    df: pd.DataFrame,
    interval_minutes: float,
    pivot_n: int,
    buffer_bps: float,
    min_bars_per_day: int,
) -> Dict[str, float]:
    """
    Compute RTH-only structure metrics for one ticker, using continuous scan.
    """
    if df.empty:
        return {"sample_days": 0.0}

    # valid days
    if not isinstance(df.index, pd.DatetimeIndex):
        return {"sample_days": 0.0}

    date_counts = pd.Series(df.index.date).value_counts()
    valid_dates = set(date_counts[date_counts >= int(min_bars_per_day)].index.tolist())
    if not valid_dates:
        return {"sample_days": 0.0}

    metrics = scan_signals_continuous(
        df=df,
        pivot_n=int(pivot_n),
        buffer_bps=float(buffer_bps),
        valid_dates=valid_dates,
    )
    return metrics


# -----------------------------
# Main
# -----------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Rank NASDAQ outperformers by intraday structure (trend/reversal) probability.")

    parser.add_argument("--ranking_csv", required=True, help="Alpha ranking CSV from nasdaq_alpha_scan.py")
    parser.add_argument("--top_alpha_n", type=int, default=0, help="Only consider the top N tickers by alpha ranking (0=all).")
    parser.add_argument("--min_alpha_ratio", type=float, default=0.0, help="Require alpha_ratio >= this threshold (default 0 => outperform).")

    # Data
    parser.add_argument("--period", default="1y", help="yfinance period")
    parser.add_argument("--interval", default="60m", help="yfinance interval")
    parser.add_argument("--pause", type=float, default=0.6, help="Sleep seconds between Yahoo calls")
    parser.add_argument("--threads", action="store_true", help="Use threads in daily prescreen batch")

    # Filters
    parser.add_argument("--min_price", type=float, default=100.0)
    parser.add_argument("--min_vol_3m", type=float, default=100.0)
    parser.add_argument("--min_days", type=int, default=30, help="Min valid RTH days to keep ticker")

    # Structure params
    parser.add_argument("--pivot_n", type=int, default=2, help="Pivot window (2 works for 60m).")
    parser.add_argument("--buffer_bps", type=float, default=0.0, help="Breakout buffer bps")
    parser.add_argument("--min_bars_per_day", type=int, default=0, help="0=auto based on interval")

    # Output / resume
    parser.add_argument("--out_dir", default="out")
    parser.add_argument("--no_resume", action="store_true")

    args = parser.parse_args()
    out_dir = ensure_dir(Path(args.out_dir))
    resume = not args.no_resume

    interval_minutes = interval_to_minutes(args.interval)
    if args.min_bars_per_day and args.min_bars_per_day > 0:
        min_bars_per_day = int(args.min_bars_per_day)
    else:
        # auto based on bar size
        if interval_minutes >= 60:
            min_bars_per_day = 5   # 60m bars ~ 6-7 per day
        elif interval_minutes >= 15:
            min_bars_per_day = 15
        else:
            min_bars_per_day = 40

    # Load ranking
    ranking_path = Path(args.ranking_csv)
    if not ranking_path.exists():
        print(f"[ERROR] ranking_csv not found: {ranking_path}", file=sys.stderr)
        sys.exit(1)

    ranking_df = load_ranking_csv(ranking_path)
    if "alpha_ratio" in ranking_df.columns:
        ranking_df = ranking_df[ranking_df["alpha_ratio"] >= float(args.min_alpha_ratio)]
    else:
        print("[WARN] ranking_csv has no alpha_ratio column; cannot filter outperformers by alpha_ratio.", file=sys.stderr)

    if args.top_alpha_n and args.top_alpha_n > 0:
        ranking_df = ranking_df.head(int(args.top_alpha_n))

    tickers = ranking_df.index.astype(str).tolist()

    print(f"[INFO] Loaded {len(tickers)} tickers from ranking CSV after alpha filter.")
    if len(tickers) == 0:
        print("[ERROR] No tickers remain after alpha filter. Check --min_alpha_ratio or ranking csv.", file=sys.stderr)
        sys.exit(1)

    # Prescreen last close for price
    print("[INFO] Prescreen: downloading last close (daily, period=5d) ...")
    last_close = download_last_close(
        tickers=tickers,
        batch_size=200,
        pause=max(0.2, args.pause),
        threads=args.threads,
    )

    # Quick volume prescreen from daily avg_volume in ranking (if available)
    avg_daily_vol = None
    if "avg_volume" in ranking_df.columns:
        avg_daily_vol = ranking_df["avg_volume"]
        print("[INFO] Prescreen: using avg_volume from ranking CSV (daily avg) to prune illiquid tickers.")

    candidates: List[str] = []
    for t in tickers:
        lp = safe_float(last_close.get(t))
        if not np.isfinite(lp) or lp < float(args.min_price):
            continue

        if avg_daily_vol is not None:
            dv = safe_float(avg_daily_vol.get(t))
            if np.isfinite(dv):
                # daily avg volume -> per-3m estimate (390/3=130 slices)
                if (dv / 130.0) < float(args.min_vol_3m):
                    continue

        candidates.append(t)

    print(f"[INFO] Candidates after prescreen (price/volume): {len(candidates)}")

    results_jsonl = out_dir / "structure_scan_results_v4.jsonl"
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

    # Scan tickers
    errors: Dict[str, int] = {}
    skipped: Dict[str, int] = {}
    kept_count = 0

    mode = "a" if (resume and results_jsonl.exists()) else "w"
    with results_jsonl.open(mode, encoding="utf-8") as f:
        for idx, t in enumerate(candidates, start=1):
            if t in done:
                continue

            if idx % 20 == 1:
                print(f"[INFO] Progress: {idx} / {len(candidates)} (ticker={t})")

            row: Dict[str, object] = {"ticker": t, "period": args.period, "interval": args.interval}
            row["min_bars_per_day"] = min_bars_per_day
            row["last_close_daily"] = safe_float(last_close.get(t))

            df = download_intraday_one(t, period=args.period, interval=args.interval, pause=args.pause)
            df = filter_regular_session(df)

            if df.empty:
                row["error"] = "empty intraday after download/session filter"
                errors[row["error"]] = errors.get(row["error"], 0) + 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue

            # price from intraday
            try:
                last_px = float(pd.to_numeric(df["Close"], errors="coerce").dropna().iloc[-1])
            except Exception:
                last_px = float("nan")
            row["last_close_intraday"] = last_px

            # avg volume per bar -> per 3m equivalent
            vol = pd.to_numeric(df["Volume"], errors="coerce").dropna()
            if vol.empty:
                row["error"] = "no volume data"
                errors[row["error"]] = errors.get(row["error"], 0) + 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue

            avg_vol_bar = float(vol.mean())
            avg_vol_3m = avg_vol_bar * (3.0 / interval_minutes) if interval_minutes > 0 else float("nan")
            row["avg_vol_bar"] = avg_vol_bar
            row["avg_vol_3m"] = avg_vol_3m

            # hard filters
            if (not np.isfinite(last_px)) or last_px < float(args.min_price):
                row["skipped"] = "price_filter"
                skipped[row["skipped"]] = skipped.get(row["skipped"], 0) + 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue

            if (not np.isfinite(avg_vol_3m)) or avg_vol_3m < float(args.min_vol_3m):
                row["skipped"] = "volume_filter"
                skipped[row["skipped"]] = skipped.get(row["skipped"], 0) + 1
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
            row.update(metrics)

            if int(row.get("sample_days", 0)) < int(args.min_days):
                row["skipped"] = "min_days"
                skipped[row["skipped"]] = skipped.get(row["skipped"], 0) + 1
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                continue

            kept_count += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    print(f"[INFO] Finished. kept_count={kept_count}")

    # Build final table
    records: List[Dict[str, object]] = []
    with results_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                continue

    res = pd.DataFrame(records)
    if res.empty or "ticker" not in res.columns:
        print("[ERROR] No readable results. Check jsonl.", file=sys.stderr)
        sys.exit(1)

    res = res.set_index("ticker")

    computed = res.copy()
    if "error" in computed.columns:
        computed = computed[computed["error"].isna()]
    if "skipped" in computed.columns:
        computed = computed[computed["skipped"].isna()]

    required = ["sample_days", "avg_vol_3m", "last_close_intraday", "trend_days", "reversal_days", "any_days", "trend_events", "reversal_events"]
    for c in required:
        if c in computed.columns:
            computed[c] = pd.to_numeric(computed[c], errors="coerce")

    if computed.empty:
        print("[WARN] No tickers passed the intraday structure filters.")
        if errors:
            print("\n[ERROR COUNTS]")
            for k, v in sorted(errors.items(), key=lambda x: -x[1]):
                print(f"{k:50s} {v}")
        if skipped:
            print("\n[SKIPPED COUNTS]")
            for k, v in sorted(skipped.items(), key=lambda x: -x[1]):
                print(f"{k:50s} {v}")
        out_csv = out_dir / f"nasdaq_daytrade_structure_rank_{today_ymd()}.csv"
        pd.DataFrame().to_csv(out_csv)
        print(f"[INFO] Saved (empty) final ranking: {out_csv}")
        return

    computed = computed.dropna(subset=["sample_days", "avg_vol_3m", "last_close_intraday"])
    computed = computed[computed["sample_days"] >= int(args.min_days)]
    computed = computed[computed["last_close_intraday"] >= float(args.min_price)]
    computed = computed[computed["avg_vol_3m"] >= float(args.min_vol_3m)]

    # rates
    computed["trend_rate"] = computed["trend_days"] / computed["sample_days"]
    computed["reversal_rate"] = computed["reversal_days"] / computed["sample_days"]
    computed["any_rate"] = computed["any_days"] / computed["sample_days"]
    computed["trend_events_per_day"] = computed["trend_events"] / computed["sample_days"]
    computed["reversal_events_per_day"] = computed["reversal_events"] / computed["sample_days"]

    # Join alpha info
    joined = computed.join(ranking_df, how="left", rsuffix="_alpha")

    # Final sort: first structure probability, then alpha as tie-breaker
    sort_cols = ["any_rate", "reversal_rate", "trend_rate"]
    sort_asc = [False, False, False]
    if "alpha_ratio" in joined.columns:
        sort_cols.append("alpha_ratio")
        sort_asc.append(False)
    sort_cols.append("avg_vol_3m")
    sort_asc.append(False)

    joined = joined.sort_values(sort_cols, ascending=sort_asc)

    out_csv = out_dir / f"nasdaq_daytrade_structure_rank_{today_ymd()}.csv"
    joined.to_csv(out_csv)
    print(f"[INFO] Saved final ranking: {out_csv}")

    # Preview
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
    for c in ["alpha_ratio", "ret_1y"]:
        if c in joined.columns:
            preview_cols.append(c)

    preview_cols = [c for c in preview_cols if c in joined.columns]

    print("\n[TOP 20 PREVIEW]")
    print(joined.head(20)[preview_cols].to_string(index=True))


if __name__ == "__main__":
    main()
