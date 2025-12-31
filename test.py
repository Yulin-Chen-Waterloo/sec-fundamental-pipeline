# -*- coding: utf-8 -*-
"""
Intraday regime analyzer (3-min bars)
- Compute: SQZMOM (LazyBear), ADX/DI (v4 style), Williams Vix Fix
- Classify bars into: trend_up / trend_down (顺势) vs range (箱体波段)
- Detect reversals (反转): Break-of-Structure + context filters
- Output: episodes & reversal events with indicator stats
"""

import pandas as pd
import numpy as np
import datetime as dt
from typing import List, Tuple, Optional, Dict


# ---------------------------
# Basic helpers
# ---------------------------
def sma(series: pd.Series, length: int) -> pd.Series:
    return series.rolling(length, min_periods=length).mean()

def stdev(series: pd.Series, length: int) -> pd.Series:
    # Pine stdev() 的 ddof=0（population）
    return series.rolling(length, min_periods=length).std(ddof=0)

def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1
    ).max(axis=1)
    return tr

def compute_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    tr = true_range(df["high"], df["low"], df["close"])
    return tr.rolling(length, min_periods=length).mean()

def efficiency_ratio(close: pd.Series, length: int = 20) -> pd.Series:
    """
    Kaufman Efficiency Ratio (0~1):
    越高越像趋势，越低越像震荡/噪音
    """
    change = (close - close.shift(length)).abs()
    volatility = close.diff().abs().rolling(length, min_periods=length).sum()
    return change / volatility.replace(0, np.nan)

def linreg_last(y: pd.Series, length: int) -> pd.Series:
    """
    复刻 Pine: linreg(y, length, 0) —— 返回窗口最后一根对应的回归线值
    """
    L = length
    x = np.arange(L, dtype=float)
    sum_x = x.sum()
    sum_x2 = (x ** 2).sum()
    denom = L * sum_x2 - sum_x ** 2
    if denom == 0:
        return pd.Series(np.nan, index=y.index)

    y_roll = y.rolling(L, min_periods=L)
    sum_y = y_roll.sum()
    sum_xy = y_roll.apply(lambda arr: np.dot(x, arr), raw=True)

    slope = (L * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / L
    return intercept + slope * (L - 1)


def load_ohlcv(csv_path: str, tz: str = "America/New_York") -> pd.DataFrame:
    """
    读取你给的 CSV:
      time, open, high, low, close, Volume(可选)
    处理 -04:00/-05:00 混合：先转 UTC 再转 NY（如果系统缺 tzdata 则保留 UTC）
    """
    df = pd.read_csv(csv_path)
    if "time" not in df.columns:
        raise ValueError("CSV 必须包含 time 列")

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).copy()

    try:
        df["time"] = df["time"].dt.tz_convert(tz)
    except Exception:
        # 没有 tzdata 也能跑：保留 UTC
        pass

    df["time"] = df["time"].dt.tz_localize(None)
    df = df.sort_values("time").set_index("time")

    for col in ["open", "high", "low", "close"]:
        if col not in df.columns:
            raise ValueError(f"CSV 缺少 {col} 列")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    vol_col = next((c for c in df.columns if c.lower() == "volume"), None)
    if vol_col:
        df[vol_col] = pd.to_numeric(df[vol_col], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"])
    return df


# ---------------------------
# Indicators
# ---------------------------
def compute_sqzmom(
    df: pd.DataFrame,
    bb_length: int = 20,
    bb_mult: float = 2.0,
    kc_length: int = 20,
    kc_mult: float = 1.5,
    use_true_range_kc: bool = True,
    bb_uses_kc_mult: bool = True,
) -> pd.DataFrame:
    """
    LazyBear SQZMOM（按你贴的脚本逻辑）
    - 注意：你贴的版本里 BB 的 dev 用的是 multKC（kc_mult），不是 bb_mult。
      如果你想用“标准版本”（BB=2.0, KC=1.5），把 bb_uses_kc_mult=False。
    """
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # BB
    basis = sma(close, bb_length)
    dev_mult = kc_mult if bb_uses_kc_mult else bb_mult
    dev = dev_mult * stdev(close, bb_length)
    upper_bb = basis + dev
    lower_bb = basis - dev

    # KC
    ma = sma(close, kc_length)
    rng = true_range(high, low, close) if use_true_range_kc else (high - low)
    rangema = sma(rng, kc_length)
    upper_kc = ma + rangema * kc_mult
    lower_kc = ma - rangema * kc_mult

    sqz_on = (lower_bb > lower_kc) & (upper_bb < upper_kc)
    sqz_off = (lower_bb < lower_kc) & (upper_bb > upper_kc)
    no_sqz = (~sqz_on) & (~sqz_off)

    # val = linreg( close - avg(avg(hh,ll), sma(close)), kc_length, 0 )
    hh = high.rolling(kc_length, min_periods=kc_length).max()
    ll = low.rolling(kc_length, min_periods=kc_length).min()
    mid = (hh + ll) / 2.0
    sma_close = sma(close, kc_length)
    baseline = (mid + sma_close) / 2.0
    x = close - baseline
    val = linreg_last(x, kc_length)

    return pd.DataFrame(
        {
            "sqz_on": sqz_on.astype("boolean"),
            "sqz_off": sqz_off.astype("boolean"),
            "no_sqz": no_sqz.astype("boolean"),
            "sqzmom": val,
        },
        index=df.index
    )


def wilder_smooth(series: pd.Series, length: int) -> pd.Series:
    """
    复刻你 ADX 脚本里的 Wilder 平滑：
      smoothed := prev - prev/len + value
    """
    out = np.zeros(len(series), dtype=float)
    prev = 0.0
    arr = series.fillna(0.0).to_numpy()
    for i, v in enumerate(arr):
        prev = prev - (prev / length) + v
        out[i] = prev
    return pd.Series(out, index=series.index)


def compute_adx_di(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    """
    复刻你贴的 ADX and DI for v4
    - TR/DM 用 Wilder 平滑
    - ADX = sma(DX, len)（注意这点与你脚本一致）
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    prev_high = high.shift(1)
    prev_low = low.shift(1)

    tr = pd.concat(
        [(high - low).abs(), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1
    ).max(axis=1)

    dm_plus = np.where(
        (high - prev_high) > (prev_low - low),
        np.maximum(high - prev_high, 0.0),
        0.0
    )
    dm_minus = np.where(
        (prev_low - low) > (high - prev_high),
        np.maximum(prev_low - low, 0.0),
        0.0
    )

    dm_plus = pd.Series(dm_plus, index=df.index)
    dm_minus = pd.Series(dm_minus, index=df.index)

    sm_tr = wilder_smooth(tr, length)
    sm_dm_plus = wilder_smooth(dm_plus, length)
    sm_dm_minus = wilder_smooth(dm_minus, length)

    di_plus = (sm_dm_plus / sm_tr) * 100.0
    di_minus = (sm_dm_minus / sm_tr) * 100.0

    dx = (di_plus - di_minus).abs() / (di_plus + di_minus).replace(0, np.nan) * 100.0
    adx = sma(dx, length)

    return pd.DataFrame(
        {"di_plus": di_plus, "di_minus": di_minus, "adx": adx},
        index=df.index
    )


def compute_vix_fix(
    df: pd.DataFrame,
    pd_lookback: int = 22,
    bb_length: int = 20,
    bb_mult: float = 2.0,
    perc_lookback: int = 50,
    ph: float = 0.85,
    pl: float = 1.01,
) -> pd.DataFrame:
    """
    复刻 Williams Vix Fix（你贴的 CM_Williams_Vix_Fix 核心逻辑）
    """
    close = df["close"]
    low = df["low"]

    hh_close = close.rolling(pd_lookback, min_periods=pd_lookback).max()
    wvf = (hh_close - low) / hh_close.replace(0, np.nan) * 100.0

    mid = sma(wvf, bb_length)
    sdev = bb_mult * stdev(wvf, bb_length)
    upper = mid + sdev
    lower = mid - sdev

    range_high = wvf.rolling(perc_lookback, min_periods=perc_lookback).max() * ph
    range_low = wvf.rolling(perc_lookback, min_periods=perc_lookback).min() * pl

    spike = (wvf >= upper) | (wvf >= range_high)

    return pd.DataFrame(
        {
            "wvf": wvf,
            "wvf_upper": upper,
            "wvf_lower": lower,
            "wvf_range_high": range_high,
            "wvf_range_low": range_low,
            "wvf_spike": spike.astype("boolean"),
        },
        index=df.index
    )


# ---------------------------
# Intraday segments
# ---------------------------
def intraday_segment(ts: pd.Timestamp, segments: List[Tuple[str, str, str]]) -> str:
    t = ts.time()
    for name, start, end in segments:
        s = dt.datetime.strptime(start, "%H:%M").time()
        e = dt.datetime.strptime(end, "%H:%M").time()
        if s <= t < e:
            return name
    return "offhours"


DEFAULT_SEGMENTS = [
    ("open", "09:30", "10:30"),
    ("mid_morning", "10:30", "12:00"),
    ("midday", "12:00", "13:30"),
    ("afternoon", "13:30", "15:00"),
    ("close", "15:00", "16:00"),
]


# ---------------------------
# Regime classification (顺势 vs 箱体)
# ---------------------------
def classify_regime_bars(
    day_df: pd.DataFrame,
    adx_trend: float = 20.0,
    di_spread: float = 5.0,
    er_trend: float = 0.35,
    sqz_on_forces_range: bool = True,
) -> pd.Series:
    """
    只输出三分钟级别的 regime（每根K一个标签）：
      - trend_up / trend_down（顺势）
      - range（箱体波段）

    规则（可调参）：
      趋势：ADX>=adx_trend 且 |DI+-DI-|>=di_spread 且 ER>=er_trend
      否则：range
      另外：sqz_on 可选择强制 range（默认是 True）
    """
    direction = day_df["di_plus"] - day_df["di_minus"]
    trend_cond = (
        (day_df["adx"] >= adx_trend) &
        (direction.abs() >= di_spread) &
        (day_df["er20"] >= er_trend)
    )
    regime = pd.Series(
        np.where(trend_cond, np.where(direction >= 0, "trend_up", "trend_down"), "range"),
        index=day_df.index
    )

    if sqz_on_forces_range:
        regime = regime.mask(day_df["sqz_on"].fillna(False), "range")

    return regime


def enforce_min_trend_run(regime: pd.Series, min_trend_bars: int = 5) -> pd.Series:
    """
    去噪：把太短的趋势段（<min_trend_bars）打回 range，减少“1根趋势”那种噪音。
    """
    if min_trend_bars <= 1 or regime.empty:
        return regime

    change = regime != regime.shift(1)
    grp = change.cumsum()
    counts = grp.value_counts().to_dict()

    out = regime.copy()
    for g, size in counts.items():
        lab = regime[grp == g].iloc[0]
        if lab in ("trend_up", "trend_down") and size < min_trend_bars:
            out.loc[grp == g] = "range"
    return out


# ---------------------------
# Episodes (连续段) + stats
# ---------------------------
def episodes_from_regime(regime: pd.Series) -> pd.DataFrame:
    if regime.empty:
        return pd.DataFrame(columns=["start_time", "end_time", "regime", "bars"])

    change = regime != regime.shift(1)
    grp = change.cumsum()

    records = []
    for g in grp.unique():
        idx = regime.index[grp == g]
        lab = regime.loc[idx[0]]
        records.append(
            {"start_time": idx[0], "end_time": idx[-1], "regime": lab, "bars": int(len(idx))}
        )
    return pd.DataFrame(records)


def add_episode_stats(df: pd.DataFrame, episodes: pd.DataFrame, vol_col: Optional[str] = None) -> pd.DataFrame:
    if episodes.empty:
        return episodes

    def stats(s: pd.Series) -> Dict[str, float]:
        return {
            "mean": float(s.mean(skipna=True)),
            "median": float(s.median(skipna=True)),
            "std": float(s.std(skipna=True)),
            "min": float(s.min(skipna=True)),
            "max": float(s.max(skipna=True)),
        }

    out_rows = []
    for _, ep in episodes.iterrows():
        seg = df.loc[ep["start_time"]: ep["end_time"]]
        if seg.empty:
            continue

        row = dict(ep)
        row["duration_min"] = (seg.index[-1] - seg.index[0]).total_seconds() / 60.0

        row["start_close"] = float(seg["close"].iloc[0])
        row["end_close"] = float(seg["close"].iloc[-1])
        row["return_pct"] = (row["end_close"] / row["start_close"] - 1.0) * 100.0

        row["episode_high"] = float(seg["high"].max())
        row["episode_low"] = float(seg["low"].min())
        row["range_width_pct"] = (row["episode_high"] - row["episode_low"]) / row["start_close"] * 100.0

        row["segment_majority"] = seg["segment"].mode().iloc[0] if "segment" in seg.columns and not seg["segment"].mode().empty else None

        # 指标 stats（你要的“均值/中位数/...”）
        for name in ["sqzmom", "adx", "di_plus", "di_minus", "wvf"]:
            if name in seg.columns:
                st = stats(seg[name])
                for k, v in st.items():
                    row[f"{name}_{k}"] = v

        # 关键状态/特征
        if "sqz_on" in seg.columns:
            row["sqz_on_rate"] = float(seg["sqz_on"].fillna(False).mean())
        if "sqz_off" in seg.columns:
            row["sqz_off_rate"] = float(seg["sqz_off"].fillna(False).mean())
        if "wvf_spike" in seg.columns:
            row["wvf_spike_rate"] = float(seg["wvf_spike"].fillna(False).mean())
            row["wvf_spike_count"] = int(seg["wvf_spike"].fillna(False).sum())

        if "di_plus" in seg.columns and "di_minus" in seg.columns:
            di_spread = seg["di_plus"] - seg["di_minus"]
            row["di_spread_mean"] = float(di_spread.mean(skipna=True))
            row["di_spread_median"] = float(di_spread.median(skipna=True))

        if vol_col and vol_col in seg.columns:
            row["volume_mean"] = float(seg[vol_col].mean(skipna=True))
            row["volume_median"] = float(seg[vol_col].median(skipna=True))
            if "rel_volume" in seg.columns:
                row["rel_volume_mean"] = float(seg["rel_volume"].mean(skipna=True))
                row["rel_volume_median"] = float(seg["rel_volume"].median(skipna=True))

        out_rows.append(row)

    return pd.DataFrame(out_rows)


# ---------------------------
# Reversal detection (反转事件)
# ---------------------------
def extract_swings(day_df: pd.DataFrame, pivot_len: int = 5) -> pd.DataFrame:
    """
    简单 pivot：center window 找局部高低点（用于回测/统计）
    """
    if len(day_df) < (2 * pivot_len + 1):
        return pd.DataFrame(columns=["type", "price"], index=pd.DatetimeIndex([], name="time"))

    win = 2 * pivot_len + 1
    roll_max = day_df["high"].rolling(win, center=True).max()
    roll_min = day_df["low"].rolling(win, center=True).min()
    piv_h = (day_df["high"] == roll_max)
    piv_l = (day_df["low"] == roll_min)

    pivots = []
    for ts, is_h, is_l in zip(day_df.index, piv_h.to_numpy(), piv_l.to_numpy()):
        if is_h:
            pivots.append((ts, "H", float(day_df.loc[ts, "high"])))
        if is_l:
            pivots.append((ts, "L", float(day_df.loc[ts, "low"])))

    if not pivots:
        return pd.DataFrame(columns=["type", "price"], index=pd.DatetimeIndex([], name="time"))

    piv = pd.DataFrame(pivots, columns=["time", "type", "price"]).sort_values("time").set_index("time")

    # 合并连续同类 pivot（保留更极端的那个）
    reduced = []
    for ts, row in piv.iterrows():
        t = row["type"]
        p = row["price"]
        if not reduced:
            reduced.append((ts, t, p))
        else:
            last_ts, last_t, last_p = reduced[-1]
            if t == last_t:
                if t == "H" and p >= last_p:
                    reduced[-1] = (ts, t, p)
                elif t == "L" and p <= last_p:
                    reduced[-1] = (ts, t, p)
            else:
                reduced.append((ts, t, p))

    return pd.DataFrame(reduced, columns=["time", "type", "price"]).set_index("time")


def detect_reversals(
    day_df: pd.DataFrame,
    pivot_len: int = 5,
    context_lookback: int = 20,
    require_sqzmom_sign: bool = True,
    require_di_dominance: bool = True,
    bos_use_close: bool = True
) -> pd.DataFrame:
    """
    反转事件（用于统计/标注）：
      - Bullish：价格向上突破最近 pivot high（BOS）且过去一段时间更偏空，再配合 DI / SQZMOM 过滤
      - Bearish：价格向下跌破最近 pivot low（BOS）且过去一段时间更偏多
    """
    if day_df.empty:
        return pd.DataFrame(columns=["time", "type"])

    swings = extract_swings(day_df, pivot_len=pivot_len)
    if swings.empty:
        return pd.DataFrame(columns=["time", "type"])

    last_piv_high = pd.Series(np.nan, index=day_df.index)
    last_piv_low = pd.Series(np.nan, index=day_df.index)

    for ts, row in swings.iterrows():
        if ts not in day_df.index:
            continue
        if row["type"] == "H":
            last_piv_high.loc[ts] = row["price"]
        else:
            last_piv_low.loc[ts] = row["price"]

    last_piv_high = last_piv_high.ffill()
    last_piv_low = last_piv_low.ffill()

    price = day_df["close"] if bos_use_close else day_df["high"]
    prev_price = price.shift(1)

    # BOS cross
    cross_above = (prev_price < last_piv_high.shift(1)) & (price >= last_piv_high)
    cross_below = (prev_price > last_piv_low.shift(1)) & (price <= last_piv_low)

    bearish_context = (day_df["di_minus"] > day_df["di_plus"]).astype(float).rolling(
        context_lookback, min_periods=context_lookback
    ).mean()
    bullish_context = (day_df["di_plus"] > day_df["di_minus"]).astype(float).rolling(
        context_lookback, min_periods=context_lookback
    ).mean()

    bull = cross_above
    bear = cross_below

    if require_di_dominance:
        bull = bull & (day_df["di_plus"] > day_df["di_minus"]) & (bearish_context >= 0.6)
        bear = bear & (day_df["di_minus"] > day_df["di_plus"]) & (bullish_context >= 0.6)

    if require_sqzmom_sign and "sqzmom" in day_df.columns:
        bull = bull & (day_df["sqzmom"] > 0)
        bear = bear & (day_df["sqzmom"] < 0)

    events = []
    for ts in day_df.index[bull.fillna(False)]:
        events.append({"time": ts, "type": "bullish", "bos_level": float(last_piv_high.loc[ts])})
    for ts in day_df.index[bear.fillna(False)]:
        events.append({"time": ts, "type": "bearish", "bos_level": float(last_piv_low.loc[ts])})

    if not events:
        return pd.DataFrame(columns=["time", "type", "bos_level"])

    ev = pd.DataFrame(events).sort_values("time").drop_duplicates(subset=["time", "type"]).set_index("time")

    # 把你关心的“临场数值”都拉进来
    cols_to_pull = [
        "sqzmom", "sqz_on", "sqz_off",
        "adx", "di_plus", "di_minus",
        "wvf", "wvf_spike",
        "er20", "segment"
    ]
    for c in cols_to_pull:
        if c in day_df.columns:
            ev[c] = day_df.loc[ev.index, c].values

    # 事件前 N 根的均值/中位数/最大值（临场快速读）
    prev_n = 10
    for c in ["sqzmom", "adx", "wvf"]:
        if c in day_df.columns:
            ev[f"{c}_mean_prev{prev_n}"] = [
                float(day_df.loc[:t, c].tail(prev_n).mean(skipna=True)) for t in ev.index
            ]
            ev[f"{c}_median_prev{prev_n}"] = [
                float(day_df.loc[:t, c].tail(prev_n).median(skipna=True)) for t in ev.index
            ]
            ev[f"{c}_max_prev{prev_n}"] = [
                float(day_df.loc[:t, c].tail(prev_n).max(skipna=True)) for t in ev.index
            ]

    return ev.reset_index()


# ---------------------------
# Bar-level indicator summary (按时间段/状态聚合)
# ---------------------------
def bar_level_indicator_summary(bars_df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in ["sqzmom", "adx", "di_plus", "di_minus", "wvf", "er20", "rel_volume"] if c in bars_df.columns]
    if not cols:
        return pd.DataFrame()

    grouped = bars_df.groupby(["date", "segment", "regime"])[cols].agg(["mean", "median", "std"])
    grouped.columns = ["_".join(col).strip() for col in grouped.columns.to_flat_index()]
    return grouped.reset_index()


# ---------------------------
# Main pipeline
# ---------------------------
def analyze_intraday(
    csv_path: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    segments: List[Tuple[str, str, str]] = DEFAULT_SEGMENTS,
    pivot_len: int = 5,
    adx_trend: float = 20.0,
    di_spread: float = 5.0,
    er_trend: float = 0.35,
    min_trend_bars: int = 5,
    context_lookback: int = 20,
) -> Dict[str, pd.DataFrame]:
    df = load_ohlcv(csv_path)
    vol_col = next((c for c in df.columns if c.lower() == "volume"), None)

    if start:
        df = df[df.index >= pd.to_datetime(start)]
    if end:
        df = df[df.index <= pd.to_datetime(end)]

    # indicators
    sqz = compute_sqzmom(df)
    adx = compute_adx_di(df)
    vix = compute_vix_fix(df)
    atr14 = compute_atr(df, 14).rename("atr14")
    er20 = efficiency_ratio(df["close"], 20).rename("er20")

    bars = df.join([sqz, adx, vix, atr14, er20])
    bars["date"] = bars.index.date
    bars["segment"] = [intraday_segment(ts, segments) for ts in bars.index]

    if vol_col:
        bars["rel_volume"] = bars[vol_col] / bars[vol_col].rolling(20, min_periods=20).median()

    episodes_all = []
    reversals_all = []

    # day by day (更贴近你“1天分段分析”的需求)
    for d, day_df in bars.groupby("date", sort=True):
        day_df = day_df.copy()

        raw_regime = classify_regime_bars(
            day_df,
            adx_trend=adx_trend,
            di_spread=di_spread,
            er_trend=er_trend,
            sqz_on_forces_range=True
        )
        day_df["regime"] = enforce_min_trend_run(raw_regime, min_trend_bars=min_trend_bars)

        # episodes
        eps = episodes_from_regime(day_df["regime"])
        if not eps.empty:
            eps["date"] = d
            eps = add_episode_stats(day_df, eps, vol_col=vol_col)
            eps["action"] = np.where(eps["regime"].isin(["trend_up", "trend_down"]), "顺势", "箱体波段")
            episodes_all.append(eps)

        # reversals
        rev = detect_reversals(day_df, pivot_len=pivot_len, context_lookback=context_lookback)
        if not rev.empty:
            rev["date"] = d
            reversals_all.append(rev)

        # write back
        bars.loc[day_df.index, "regime"] = day_df["regime"]

    episodes_df = pd.concat(episodes_all, ignore_index=True) if episodes_all else pd.DataFrame()
    reversals_df = pd.concat(reversals_all, ignore_index=True) if reversals_all else pd.DataFrame()

    # summaries
    daily_episode_counts = (
        episodes_df.groupby(["date", "action"]).size().unstack(fill_value=0).reset_index()
        if not episodes_df.empty else pd.DataFrame()
    )

    daily_reversal_counts = (
        reversals_df.groupby(["date", "type"]).size().unstack(fill_value=0).reset_index()
        if not reversals_df.empty else pd.DataFrame()
    )

    segment_bars_summary = bars.groupby(["date", "segment", "regime"]).size().reset_index(name="bars")
    segment_bars_summary["minutes"] = segment_bars_summary["bars"] * 3

    segment_episode_counts = (
        episodes_df.groupby(["date", "segment_majority", "action"]).size().reset_index(name="episodes")
        if (not episodes_df.empty and "segment_majority" in episodes_df.columns) else pd.DataFrame()
    )

    segment_event_counts = (
        reversals_df.groupby(["date", "segment", "type"]).size().reset_index(name="events")
        if (not reversals_df.empty and "segment" in reversals_df.columns) else pd.DataFrame()
    )

    bar_indicator_summary = bar_level_indicator_summary(bars)

    return {
        "bars": bars,
        "episodes": episodes_df,
        "reversals": reversals_df,
        "daily_episode_counts": daily_episode_counts,
        "daily_reversal_counts": daily_reversal_counts,
        "segment_bars_summary": segment_bars_summary,
        "segment_episode_counts": segment_episode_counts,
        "segment_event_counts": segment_event_counts,
        "bar_indicator_summary": bar_indicator_summary,
    }


# ---------------------------
# Example usage
# ---------------------------
if __name__ == "__main__":
    CSV_PATH = r"BATS_MU, 3.csv"  # 改成你的路径

    # 例如：只分析某个时间段（可不填）
    START = None  # "2025-12-01"
    END = None    # "2025-12-18"

    res = analyze_intraday(
        CSV_PATH,
        start=START,
        end=END,
        pivot_len=5,         # 3分钟：5=15分钟 pivot；想更“慢”就 8~12
        adx_trend=20.0,      # 你常用 20
        di_spread=5.0,       # DI 差值过滤（可调）
        er_trend=0.35,       # 趋势效率过滤（可调）
        min_trend_bars=5,    # 去掉“1~2根K趋势段”的噪音（可调）
        context_lookback=20  # 反转上下文（20根=60分钟）
    )

    print("\n=== 每日：顺势/箱体 段数 ===")
    print(res["daily_episode_counts"].head(10))

    print("\n=== 每日：反转事件数 ===")
    print(res["daily_reversal_counts"].head(10))

    print("\n=== Episodes（每段起止时间 + 指标均值/中位数等）示例 ===")
    print(res["episodes"].head(5))

    print("\n=== Reversals（反转事件时间 + 当时指标值/前10根统计）示例 ===")
    print(res["reversals"].head(5))

    # 你可以导出 CSV 做进一步分析
    res["episodes"].to_csv("mu_episodes.csv", index=False)
    res["reversals"].to_csv("mu_reversals.csv", index=False)
    res["bar_indicator_summary"].to_csv("mu_bar_indicator_summary.csv", index=False)
    res["segment_bars_summary"].to_csv("mu_segment_bars_summary.csv", index=False)
    res["segment_episode_counts"].to_csv("mu_segment_episode_counts.csv", index=False)
    res["segment_event_counts"].to_csv("mu_segment_event_counts.csv", index=False)

    print("\n已导出：mu_episodes.csv / mu_reversals.csv / mu_bar_indicator_summary.csv / ...")
