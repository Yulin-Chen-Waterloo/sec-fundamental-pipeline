# -*- coding: utf-8 -*-
"""
swing_rater.py

A simple, reusable "0-10 swing suitability rater" for 3-minute OHLCV CSV files.

Input
-----
CSV with columns:
  time, open, high, low, close, volume (or Volume)
time can include timezone offsets (e.g., -04:00 / -05:00).

Output
------
- rating (0~10): "可波段性" score based on *historical structure statistics*.
- best_style: "顺势波段" / "箱体波段" / "混合波段" (descriptive)
- daily_range_estimate: robust estimates of typical daily move:
    - median & IQR (25~75%) of daily High-Low range
    - median & IQR of daily True Range (includes gaps)
    - ATR(14) median (Wilder/EMA alpha=1/14)

Notes
-----
This is NOT trading advice. It's a descriptive score based on your intraday data.

Dependencies: pandas, numpy
"""

from __future__ import annotations

import os
import math
import datetime as dt
from typing import Dict, Optional

import numpy as np
import pandas as pd


# -------------------------
# Helpers
# -------------------------
def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()

def stdev(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).std(ddof=0)

def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1
    ).max(axis=1)
    return tr

def wilder_ema(s: pd.Series, n: int) -> pd.Series:
    # Wilder smoothing == EMA with alpha = 1/n (adjust=False)
    return s.ewm(alpha=1/n, adjust=False, min_periods=n).mean()

def wilder_smooth_like_pine(series: pd.Series, n: int) -> pd.Series:
    """
    Replicate Pine style smoothing used in the ADX/DI v4 script:
      smoothed := nz(smoothed[1]) - nz(smoothed[1])/n + value
    """
    arr = series.to_numpy(dtype=float)
    out = np.zeros_like(arr, dtype=float)
    prev = 0.0
    for i, v in enumerate(arr):
        if np.isnan(v):
            v = 0.0
        prev = prev - (prev / n) + v
        out[i] = prev
    return pd.Series(out, index=series.index)

def linreg_last(y: pd.Series, n: int) -> pd.Series:
    """
    linreg(y, n, 0): regression line value at the last bar of each window.
    """
    L = n
    x = np.arange(L, dtype=float)
    sum_x = x.sum()
    sum_x2 = (x**2).sum()
    denom = L * sum_x2 - sum_x**2
    if denom == 0:
        return pd.Series(np.nan, index=y.index)

    roll = y.rolling(L, min_periods=L)
    sum_y = roll.sum()
    sum_xy = roll.apply(lambda a: float(np.dot(x, a)), raw=True)

    slope = (L * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / L
    return intercept + slope * (L - 1)

def efficiency_ratio(close: pd.Series, n: int = 30) -> pd.Series:
    delta = (close - close.shift(n)).abs()
    vol = close.diff().abs().rolling(n, min_periods=n).sum()
    return delta / vol.replace(0, np.nan)

def clip01(x: float) -> float:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return 0.0
    return float(max(0.0, min(1.0, x)))

def safe(x) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


# -------------------------
# Load
# -------------------------
def load_intraday_csv(path: str, tz: str = "America/New_York", rth_only: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "Volume" in df.columns and "volume" not in df.columns:
        df = df.rename(columns={"Volume": "volume"})
    if "volume" not in df.columns:
        df["volume"] = np.nan

    need = {"time","open","high","low","close"}
    if not need.issubset(df.columns):
        raise ValueError(f"CSV missing columns: {sorted(need - set(df.columns))}")

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time")

    # convert timezone if possible
    try:
        df["time"] = df["time"].dt.tz_convert(tz)
    except Exception:
        # keep UTC
        pass

    df["time"] = df["time"].dt.tz_localize(None)
    df = df.set_index("time")

    for c in ["open","high","low","close","volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open","high","low","close"]).copy()

    if rth_only:
        t = df.index.time
        df = df[(t >= dt.time(9,30)) & (t <= dt.time(16,0))].copy()

    df["date"] = df.index.date
    return df


# -------------------------
# Indicators (your 3 scripts)
# -------------------------
def compute_sqzmom(df: pd.DataFrame, length: int = 20, lengthKC: int = 20, multKC: float = 1.5, useTrueRange: bool = True) -> pd.DataFrame:
    """
    Squeeze Momentum (LazyBear) with YOUR pasted code behavior:
      dev = multKC * stdev(close, length)
    """
    close, high, low = df["close"], df["high"], df["low"]

    basis = sma(close, length)
    dev = multKC * stdev(close, length)
    upperBB = basis + dev
    lowerBB = basis - dev

    ma = sma(close, lengthKC)
    rng = true_range(high, low, close) if useTrueRange else (high - low)
    rangema = sma(rng, lengthKC)
    upperKC = ma + rangema * multKC
    lowerKC = ma - rangema * multKC

    sqz_on = (lowerBB > lowerKC) & (upperBB < upperKC)
    sqz_off = (lowerBB < lowerKC) & (upperBB > upperKC)

    # val
    hh = high.rolling(lengthKC, min_periods=lengthKC).max()
    ll = low.rolling(lengthKC, min_periods=lengthKC).min()
    mid = ((hh + ll)/2 + sma(close, lengthKC)) / 2
    val = linreg_last(close - mid, lengthKC)

    out = pd.DataFrame({"sqzmom": val, "sqz_on": sqz_on.astype(bool), "sqz_off": sqz_off.astype(bool),
                        "bb_upper": upperBB, "bb_lower": lowerBB}, index=df.index)
    return out

def compute_adx_di(df: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    high, low, close = df["high"], df["low"], df["close"]
    tr = true_range(high, low, close)

    dm_plus_raw = high - high.shift(1)
    dm_minus_raw = low.shift(1) - low

    dm_plus = np.where(dm_plus_raw > dm_minus_raw, np.maximum(dm_plus_raw, 0.0), 0.0)
    dm_minus = np.where(dm_minus_raw > dm_plus_raw, np.maximum(dm_minus_raw, 0.0), 0.0)
    dm_plus = pd.Series(dm_plus, index=df.index)
    dm_minus = pd.Series(dm_minus, index=df.index)

    sm_tr = wilder_smooth_like_pine(tr, n)
    sm_p  = wilder_smooth_like_pine(dm_plus, n)
    sm_m  = wilder_smooth_like_pine(dm_minus, n)

    di_plus = 100.0 * sm_p / sm_tr.replace(0, np.nan)
    di_minus = 100.0 * sm_m / sm_tr.replace(0, np.nan)

    dx = (100.0 * (di_plus - di_minus).abs() / (di_plus + di_minus)).replace([np.inf, -np.inf], np.nan)
    adx = sma(dx, n)

    atr14 = wilder_smooth_like_pine(tr, 14) / 14.0
    return pd.DataFrame({"di_plus": di_plus, "di_minus": di_minus, "di_spread": di_plus - di_minus, "adx": adx, "atr14": atr14}, index=df.index)

def compute_vix_fix(df: pd.DataFrame, pd_len: int = 22, bbl: int = 20, mult: float = 2.0, lb: int = 50, ph: float = 0.85) -> pd.DataFrame:
    close, low = df["close"], df["low"]
    highest_close = close.rolling(pd_len, min_periods=pd_len).max()
    wvf = (highest_close - low) / highest_close.replace(0, np.nan) * 100.0

    mid = sma(wvf, bbl)
    upper = mid + mult * stdev(wvf, bbl)
    range_high = wvf.rolling(lb, min_periods=lb).max() * ph

    spike = (wvf >= upper) | (wvf >= range_high)
    return pd.DataFrame({"wvf": wvf, "wvf_spike": spike.astype(bool)}, index=df.index)


# -------------------------
# Regime & episodes (simple)
# -------------------------
def compute_regime(df: pd.DataFrame,
                   adx_trend: float = 22.0,
                   adx_range: float = 18.0,
                   er_len: int = 30,
                   er_trend: float = 0.25,
                   er_range: float = 0.18,
                   bb_width_range: float = 0.0075,
                   sqzmom_abs_range: float = 0.4) -> pd.DataFrame:
    """
    Returns df with:
      er, bb_width, vwap_dist_atr, vol_z, regime ∈ {trend_up, trend_down, range, other}
    """
    out = df.copy()

    # compute vwap (intraday per day)
    tp = (out["high"] + out["low"] + out["close"]) / 3.0
    cum_tp_vol = (tp * out["volume"]).groupby(out["date"]).cumsum()
    cum_vol = out["volume"].groupby(out["date"]).cumsum()
    vwap = cum_tp_vol / cum_vol.replace(0, np.nan)
    out["vwap"] = vwap

    # ER
    out["er"] = efficiency_ratio(out["close"], er_len)

    # BB width from our BB
    if "bb_upper" in out.columns and "bb_lower" in out.columns:
        basis = sma(out["close"], 20)
        out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / basis
    else:
        out["bb_width"] = np.nan

    # vwap dist in ATR units
    out["vwap_dist_atr"] = (out["close"] - out["vwap"]) / out["atr14"].replace(0, np.nan)

    # volume z
    vol_mean = out["volume"].rolling(50, min_periods=50).mean()
    vol_std = out["volume"].rolling(50, min_periods=50).std(ddof=0)
    out["vol_z"] = (out["volume"] - vol_mean) / vol_std

    trend_cond = (out["adx"] >= adx_trend) & (out["er"] >= er_trend)
    range_cond = (out["adx"] <= adx_range) & (out["er"] <= er_range) & (out["bb_width"] <= bb_width_range) & (out["sqzmom"].abs() <= sqzmom_abs_range)

    trend_dir = np.where(out["di_plus"] > out["di_minus"], 1, -1)

    out["regime"] = "other"
    out.loc[range_cond, "regime"] = "range"
    out.loc[trend_cond & (trend_dir == 1), "regime"] = "trend_up"
    out.loc[trend_cond & (trend_dir == -1), "regime"] = "trend_down"

    return out

def build_episodes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compress contiguous regime segments into episodes, resetting at day boundaries.
    """
    change = (df["regime"] != df["regime"].shift(1)) | (df["date"] != df["date"].shift(1))
    df = df.copy()
    df["episode_id"] = change.cumsum()

    eps = df[df["regime"].isin(["trend_up","trend_down","range"])].copy()
    if eps.empty:
        return pd.DataFrame()

    ep = eps.groupby("episode_id").agg(
        start_time=("close", lambda x: x.index[0]),
        end_time=("close", lambda x: x.index[-1]),
        date=("date","first"),
        regime=("regime","first"),
        bars=("close","size"),
        close_start=("close","first"),
        close_end=("close","last"),
        high_max=("high","max"),
        low_min=("low","min"),
        sqzmom_median=("sqzmom","median"),
        adx_median=("adx","median"),
        di_spread_median=("di_spread","median"),
        wvf_median=("wvf","median"),
        wvf_spike_rate=("wvf_spike","mean"),
        atr_median=("atr14","median"),
    ).reset_index()

    ep["duration_min"] = ep["bars"] * 3
    ep["amplitude_atr"] = (ep["high_max"] - ep["low_min"]) / ep["atr_median"].replace(0, np.nan)
    return ep


# -------------------------
# Daily range estimate (robust)
# -------------------------
def daily_range_stats(df: pd.DataFrame) -> Dict[str, float]:
    """
    Robust daily move estimates using:
      - daily High-Low range
      - daily True Range (includes gaps)
      - ATR(14) (Wilder EMA) on daily TR

    Returns both $ and % (relative to daily open).
    """
    daily = df.groupby("date").agg(
        open=("open","first"),
        high=("high","max"),
        low=("low","min"),
        close=("close","last"),
        volume=("volume","sum")
    ).dropna()

    daily["hl_range"] = daily["high"] - daily["low"]
    daily["hl_range_pct"] = daily["hl_range"] / daily["open"].replace(0, np.nan)

    prev_close = daily["close"].shift(1)
    daily["tr"] = pd.concat(
        [
            (daily["high"] - daily["low"]),
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs()
        ],
        axis=1
    ).max(axis=1)
    daily["tr_pct"] = daily["tr"] / daily["open"].replace(0, np.nan)

    daily["atr14"] = wilder_ema(daily["tr"], 14)
    daily["atr14_pct"] = daily["atr14"] / daily["open"].replace(0, np.nan)

    def pack(s: pd.Series) -> Dict[str, float]:
        s = s.dropna()
        if s.empty:
            return {"median": float("nan"), "mean": float("nan"), "p25": float("nan"), "p75": float("nan"), "p90": float("nan")}
        return {
            "median": safe(s.median()),
            "mean": safe(s.mean()),
            "p25": safe(s.quantile(0.25)),
            "p75": safe(s.quantile(0.75)),
            "p90": safe(s.quantile(0.90)),
        }

    out = {
        "n_days": int(len(daily)),
        # High-Low
        **{f"daily_hl_{k}": v for k, v in pack(daily["hl_range"]).items()},
        **{f"daily_hl_pct_{k}": v for k, v in pack(daily["hl_range_pct"]).items()},
        # True Range
        **{f"daily_tr_{k}": v for k, v in pack(daily["tr"]).items()},
        **{f"daily_tr_pct_{k}": v for k, v in pack(daily["tr_pct"]).items()},
        # ATR14
        "atr14_median": safe(daily["atr14"].median()),
        "atr14_pct_median": safe(daily["atr14_pct"].median()),
    }
    return out


# -------------------------
# Rating (0-10)
# -------------------------
def swing_rating(df: pd.DataFrame, episodes: pd.DataFrame) -> Dict[str, float | str]:
    """
    0~10 "可波段性" score based on:
      - presence of usable structure (trend+range vs other)
      - typical episode duration (median)
      - typical episode amplitude (ATR units)
      - jumpiness penalty (too many big 3-min bars)
    """

    # bar fractions
    trend_frac = df["regime"].isin(["trend_up","trend_down"]).mean()
    range_frac = (df["regime"] == "range").mean()
    other_frac = (df["regime"] == "other").mean()
    structured = 1.0 - other_frac

    # episode metrics
    if episodes is None or episodes.empty:
        trend_dur_med = range_dur_med = float("nan")
        trend_amp_med = range_amp_med = float("nan")
    else:
        trend_eps = episodes[episodes["regime"].isin(["trend_up","trend_down"])]
        range_eps = episodes[episodes["regime"] == "range"]

        trend_dur_med = safe(trend_eps["duration_min"].median())
        range_dur_med = safe(range_eps["duration_min"].median())

        trend_amp_med = safe(trend_eps["amplitude_atr"].median())
        range_amp_med = safe(range_eps["amplitude_atr"].median())

    # jumpiness (3-min)
    ret = df["close"].pct_change().abs()
    tail_0_5 = safe((ret > 0.005).mean())  # >0.5%
    tail_1_0 = safe((ret > 0.010).mean())  # >1.0%

    # sub-scores (0~10)
    # You can tune denominators to match your style.
    score_structure = 10.0 * clip01(structured / 0.60)  # 60% structured ~ full score

    score_trend = 10.0 * (
        0.45 * clip01(trend_frac / 0.25) +
        0.25 * clip01((trend_dur_med if not math.isnan(trend_dur_med) else 0) / 15.0) +
        0.30 * clip01((trend_amp_med if not math.isnan(trend_amp_med) else 0) / 2.0)
    )
    score_range = 10.0 * (
        0.45 * clip01(range_frac / 0.20) +
        0.25 * clip01((range_dur_med if not math.isnan(range_dur_med) else 0) / 12.0) +
        0.30 * clip01((range_amp_med if not math.isnan(range_amp_med) else 0) / 2.0)
    )

    # base: emphasize "best fit" + some structure requirement
    base = 0.35 * score_structure + 0.65 * max(score_trend, score_range)

    # penalties (0~4)
    # if tail_0_5 > 6% of bars, start penalizing; if >26%, max penalty
    pen_jump = 2.5 * clip01((tail_0_5 - 0.06) / 0.20) + 1.5 * clip01((tail_1_0 - 0.01) / 0.05)

    # if too much "other", penalize a bit (already reflected by structure score, but keep gentle)
    pen_other = 1.5 * clip01(other_frac / 0.70)

    rating = max(0.0, min(10.0, base - pen_jump - pen_other))

    # style
    if score_trend > score_range + 1.0:
        best = "顺势波段"
    elif score_range > score_trend + 1.0:
        best = "箱体波段"
    else:
        best = "混合波段"

    return {
        "rating_0_10": safe(rating),
        "best_style": best,
        "score_structure": safe(score_structure),
        "score_trend": safe(score_trend),
        "score_range": safe(score_range),
        "pen_jumpiness": safe(pen_jump),
        "pen_other": safe(pen_other),
        "trend_bar_frac": safe(trend_frac),
        "range_bar_frac": safe(range_frac),
        "other_bar_frac": safe(other_frac),
        "tail_absret_gt_0.5pct": safe(tail_0_5),
        "tail_absret_gt_1pct": safe(tail_1_0),
    }


# -------------------------
# Main API
# -------------------------
def rate_csv(path: str, tz: str = "America/New_York") -> Dict[str, object]:
    """
    One-call function:
      return {"rating":..., "daily_range":..., "details":...}
    """
    df = load_intraday_csv(path, tz=tz, rth_only=True)

    # indicators
    sqz = compute_sqzmom(df)
    dmi = compute_adx_di(df)
    vxf = compute_vix_fix(df)

    bars = df.join([sqz, dmi, vxf])

    # regime + episodes
    bars = compute_regime(bars)
    eps = build_episodes(bars)

    # daily range stats
    dr = daily_range_stats(bars)

    # rating
    r = swing_rating(bars, eps)

    return {
        "file": os.path.basename(path),
        "n_days": int(dr.get("n_days", 0)),
        "rating": r,
        "daily_range": dr,
    }


# -------------------------
# CLI usage
# -------------------------
if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="Path to 3-minute OHLCV CSV")
    ap.add_argument("--tz", default="America/New_York")
    args = ap.parse_args()

    report = rate_csv(args.csv, tz=args.tz)
    print(json.dumps(report, ensure_ascii=False, indent=2))
