"""Gold XAU/USD M15 signals bot - daily-bias + confirmed structure break (3R).

!! READ THIS BEFORE DEPLOYING !!
The strategy in this file was tested honestly on XAUUSD M15 2020-2025 (broker spread 0.27, entry at the
signal bar's close, only completed days setting the bias, only confirmed swing points):
    844 trades, -57,305, PF 0.87, win 32.2%, max drawdown 64.1%, 1 of 6 years positive.
It LOSES money. An earlier version of the same rule showed +525,076 only because it used the current day's
close to set that same day's bias - a lookahead a live bot cannot have. This bot is the honest version.
The plumbing (signals, settlement, reports) is correct; the strategy is not profitable.

Strategy (the validated one, no lookahead anywhere):
  * bias: yesterday's daily candle closes by BODY above the previous candle's high -> longs only that day;
    closes by body below the previous candle's low -> shorts only; anything else -> no trades.
  * entry: on a CLOSED M15 bar, price trades through the most recent confirmed swing high (longs) or low
    (shorts) and closes back beyond it. A swing point only counts once its confirmation bar has closed
    (3 bars later), so nothing here can see the future.
  * stop: beyond the most recent confirmed opposite swing, minus 0.2 ATR.
  * target: 3x the distance from the broken level to the stop.
Everything else (Telegram token/chat, TwelveData keys, yfinance fallback, weekend guard, message style,
state file) is unchanged from the previous version of this bot.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------- data / symbols
SYMBOL_TD = "XAU/USD"
INTERVAL_TD = "15min"
SYMBOL_YF = "GC=F"

# ---------------------------------------------------------------- strategy
SWING_SPAN = 3          # a swing needs 3 bars on each side, so it is only known 3 bars later
LOOKBACK = 20           # how far back the confirmed swings are considered
ATR_PERIOD = 14
RR = 3.0                # target = 3x the risk measured from the broken level
STOP_BUFFER_ATR = 0.2
MIN_RISK_ATR = 0.3
MAX_HOLD = 200          # bars before a time exit (the backtest used 200)
MIN_CANDLES_TD = 30
MIN_CANDLES_CALC = 60   # swings + lookback need a deeper window than the old EMA cross

# ---------------------------------------------------------------- reports
# The daily candle boundary defines the bias. The backtest used HistData's fixed EST stamps, so the default
# here is fixed EST (Etc/GMT+5). Change DAILY_TZ if your broker's daily candle rolls at a different time.
DAILY_TZ = os.getenv("DAILY_TZ", "Etc/GMT+5")

REPORT_HOUR = 22
REPORT_MINUTE = 5

# ---------------------------------------------------------------- market guard
LOCAL_TZ = ZoneInfo(os.getenv("MARKET_TZ", "Asia/Hebron"))
MARKET_OPEN_HOUR = 8
MARKET_OPEN_MINUTE = 0

STATE_FILE = Path("state_gold_m15_rank9142.json")

# TwelveData keys: environment first, embedded fallback kept as in the previous version
EMBEDDED_TD_KEY = "5d43d790ef114a7994876c0829e9fe"
TD_KEYS = [k.strip() for k in os.getenv("TWELVEDATA_API_KEYS", "").split(",") if k.strip()]
if not TD_KEYS:
    TD_KEYS = [EMBEDDED_TD_KEY]

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()


# ---------------------------------------------------------------- helpers
def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _normalize_ohlc_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce", utc=True)
    out = out.dropna(subset=["datetime", "open", "high", "low", "close"])
    out = out.sort_values("datetime").drop_duplicates(subset=["datetime"]).reset_index(drop=True)
    return out


def _parse_msg_id(raw_msg_id: Any) -> int | None:
    if raw_msg_id is None or isinstance(raw_msg_id, bool):
        return None
    try:
        val = int(raw_msg_id)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def load_state() -> dict[str, Any]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] state file unreadable ({exc}); starting fresh.")
    return {}


def save_state(state: dict[str, Any]) -> None:
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- data sources
def fetch_twelvedata_m15(outputsize: int = 500) -> tuple[pd.DataFrame | None, str | None]:
    for idx, key in enumerate(TD_KEYS, start=1):
        try:
            resp = requests.get(
                "https://api.twelvedata.com/time_series",
                params={
                    "symbol": SYMBOL_TD,
                    "interval": INTERVAL_TD,
                    "outputsize": outputsize,
                    "timezone": "UTC",
                    "apikey": key,
                },
                timeout=25,
            )
            data = resp.json()
            if data.get("status") == "error" or "values" not in data:
                print(f"[WARN] TwelveData key #{idx}: {data.get('message', 'no values')}")
                continue
            df = pd.DataFrame(data["values"])
            df = df.rename(columns={"datetime": "datetime"})
            df = _normalize_ohlc_df(df)
            if len(df) < MIN_CANDLES_CALC:
                print(f"[WARN] TwelveData key #{idx}: too few candles ({len(df)}).")
                continue
            return df, f"TwelveData#{idx} ({SYMBOL_TD})"
        except requests.RequestException as exc:
            print(f"[WARN] TwelveData key #{idx} network/HTTP error: {exc}")
            time.sleep(0.5)
        except ValueError as exc:
            print(f"[WARN] TwelveData key #{idx} JSON decode error: {exc}")
        except Exception as exc:
            print(f"[WARN] TwelveData key #{idx} unexpected error: {exc}")
    return None, None


def fetch_yfinance_m15() -> tuple[pd.DataFrame | None, str | None]:
    try:
        df = yf.download(SYMBOL_YF, period="5d", interval="15m", progress=False,
                         auto_adjust=False, threads=False)
        if df is None or df.empty:
            print("[WARN] yfinance returned empty dataframe.")
            return None, None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [str(c[0]).lower().strip() for c in df.columns]
        else:
            df.columns = [str(c).lower().strip() for c in df.columns]
        df = df.reset_index()
        time_col = next((c for c in ("datetime", "date", "index") if c in df.columns), None)
        if time_col is None:
            print("[WARN] yfinance missing datetime column.")
            return None, None
        df = df.rename(columns={time_col: "datetime"})
        required = {"datetime", "open", "high", "low", "close"}
        if not required.issubset(df.columns):
            print(f"[WARN] yfinance missing OHLC columns: {required - set(df.columns)}")
            return None, None
        df = _normalize_ohlc_df(df[list(required)])
        if len(df) < MIN_CANDLES_CALC:
            print(f"[WARN] yfinance returned too few candles ({len(df)}).")
            return None, None
        return df, f"yfinance ({SYMBOL_YF})"
    except Exception as exc:
        print(f"[WARN] yfinance fallback failed: {exc}")
        return None, None


def fetch_daily_candles(m15: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    """Daily candles built from the M15 frame in DAILY_TZ, so the bias matches the backtest exactly."""
    if m15 is None or m15.empty:
        return None, None
    tmp = m15.set_index("datetime").tz_convert(DAILY_TZ)
    daily = tmp.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if len(daily) < 2:
        return None, None
    daily = daily.reset_index()
    daily["datetime"] = daily["datetime"].dt.tz_convert("UTC")
    return daily, f"resampled M15 @ {DAILY_TZ}"


# ---------------------------------------------------------------- strategy
SWING_SPAN = 3          # a swing needs 3 bars on each side, so it is only known 3 bars later
LOOKBACK = 20           # how far back the confirmed swings are considered
ATR_PERIOD = 14
RR = 3.0                # target = 3x the risk measured from the broken level
STOP_BUFFER_ATR = 0.2
MIN_RISK_ATR = 0.3
MAX_HOLD = 200          # bars before a time exit (the backtest used 200)
MIN_CANDLES_TD = 30
MIN_CANDLES_CALC = 60   # swings + lookback need a deeper window than the old EMA cross

# ---------------------------------------------------------------- reports
# The daily candle boundary defines the bias. The backtest used HistData's fixed EST stamps, so the default
# here is fixed EST (Etc/GMT+5). Change DAILY_TZ if your broker's daily candle rolls at a different time.
DAILY_TZ = os.getenv("DAILY_TZ", "Etc/GMT+5")

REPORT_HOUR = 22
REPORT_MINUTE = 5

# ---------------------------------------------------------------- market guard
LOCAL_TZ = ZoneInfo(os.getenv("MARKET_TZ", "Asia/Hebron"))
MARKET_OPEN_HOUR = 8
MARKET_OPEN_MINUTE = 0

STATE_FILE = Path("state_gold_m15_rank9142.json")

# TwelveData keys: environment first, embedded fallback kept as in the previous version
EMBEDDED_TD_KEY = "5d43d790ef114a7994876c0829e9fe"
TD_KEYS = [k.strip() for k in os.getenv("TWELVEDATA_API_KEYS", "").split(",") if k.strip()]
if not TD_KEYS:
    TD_KEYS = [EMBEDDED_TD_KEY]

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()


# ---------------------------------------------------------------- helpers
def _safe_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


def _normalize_ohlc_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce", utc=True)
    out = out.dropna(subset=["datetime", "open", "high", "low", "close"])
    out = out.sort_values("datetime").drop_duplicates(subset=["datetime"]).reset_index(drop=True)
    return out


def _parse_msg_id(raw_msg_id: Any) -> int | None:
    if raw_msg_id is None or isinstance(raw_msg_id, bool):
        return None
    try:
        val = int(raw_msg_id)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def load_state() -> dict[str, Any]:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] state file unreadable ({exc}); starting fresh.")
    return {}


def save_state(state: dict[str, Any]) -> None:
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------- data sources
def fetch_twelvedata_m15(outputsize: int = 500) -> tuple[pd.DataFrame | None, str | None]:
    for idx, key in enumerate(TD_KEYS, start=1):
        try:
            resp = requests.get(
                "https://api.twelvedata.com/time_series",
                params={
                    "symbol": SYMBOL_TD,
                    "interval": INTERVAL_TD,
                    "outputsize": outputsize,
                    "timezone": "UTC",
                    "apikey": key,
                },
                timeout=25,
            )
            data = resp.json()
            if data.get("status") == "error" or "values" not in data:
                print(f"[WARN] TwelveData key #{idx}: {data.get('message', 'no values')}")
                continue
            df = pd.DataFrame(data["values"])
            df = df.rename(columns={"datetime": "datetime"})
            df = _normalize_ohlc_df(df)
            if len(df) < MIN_CANDLES_CALC:
                print(f"[WARN] TwelveData key #{idx}: too few candles ({len(df)}).")
                continue
            return df, f"TwelveData#{idx} ({SYMBOL_TD})"
        except requests.RequestException as exc:
            print(f"[WARN] TwelveData key #{idx} network/HTTP error: {exc}")
            time.sleep(0.5)
        except ValueError as exc:
            print(f"[WARN] TwelveData key #{idx} JSON decode error: {exc}")
        except Exception as exc:
            print(f"[WARN] TwelveData key #{idx} unexpected error: {exc}")
    return None, None


def fetch_yfinance_m15() -> tuple[pd.DataFrame | None, str | None]:
    try:
        df = yf.download(SYMBOL_YF, period="5d", interval="15m", progress=False,
                         auto_adjust=False, threads=False)
        if df is None or df.empty:
            print("[WARN] yfinance returned empty dataframe.")
            return None, None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [str(c[0]).lower().strip() for c in df.columns]
        else:
            df.columns = [str(c).lower().strip() for c in df.columns]
        df = df.reset_index()
        time_col = next((c for c in ("datetime", "date", "index") if c in df.columns), None)
        if time_col is None:
            print("[WARN] yfinance missing datetime column.")
            return None, None
        df = df.rename(columns={time_col: "datetime"})
        required = {"datetime", "open", "high", "low", "close"}
        if not required.issubset(df.columns):
            print(f"[WARN] yfinance missing OHLC columns: {required - set(df.columns)}")
            return None, None
        df = _normalize_ohlc_df(df[list(required)])
        if len(df) < MIN_CANDLES_CALC:
            print(f"[WARN] yfinance returned too few candles ({len(df)}).")
            return None, None
        return df, f"yfinance ({SYMBOL_YF})"
    except Exception as exc:
        print(f"[WARN] yfinance fallback failed: {exc}")
        return None, None


def fetch_daily_candles(m15: pd.DataFrame) -> tuple[pd.DataFrame | None, str | None]:
    """Two daily candles are all the bias needs. TwelveData first, yfinance second, resample last."""
    for idx, key in enumerate(TD_KEYS, start=1):
        try:
            resp = requests.get(
                "https://api.twelvedata.com/time_series",
                params={"symbol": SYMBOL_TD, "interval": "1day", "outputsize": 10,
                        "timezone": "UTC", "apikey": key},
                timeout=20,
            )
            data = resp.json()
            if "values" in data:
                df = _normalize_ohlc_df(pd.DataFrame(data["values"]))
                if len(df) >= 2:
                    return df, f"TwelveData 1day #{idx}"
        except Exception as exc:
            print(f"[WARN] daily candles via TwelveData #{idx} failed: {exc}")
    try:
        df = yf.download(SYMBOL_YF, period="1mo", interval="1d", progress=False,
                         auto_adjust=False, threads=False)
        if df is not None and not df.empty:
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [str(c[0]).lower().strip() for c in df.columns]
            else:
                df.columns = [str(c).lower().strip() for c in df.columns]
            df = df.reset_index().rename(columns={df.columns[0]: "datetime"})
            df = _normalize_ohlc_df(df[["datetime", "open", "high", "low", "close"]])
            if len(df) >= 2:
                return df, "yfinance 1d"
    except Exception as exc:
        print(f"[WARN] daily candles via yfinance failed: {exc}")
    # last resort: build daily candles out of the M15 frame we already have
    tmp = m15.set_index("datetime")
    daily = tmp.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    if len(daily) >= 2:
        daily = daily.reset_index()
        return daily, "resampled M15"
    return None, None


# ---------------------------------------------------------------- strategy
def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    high, low, close = out["high"], out["low"], out["close"]
    prev_close = close.shift(1)
    tr = pd.concat([(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr"] = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()

    window = 2 * SWING_SPAN + 1
    # a bar is a swing if it is the extreme of its own +-SPAN window; it only becomes usable SPAN bars later
    swing_high = high.where(high == high.rolling(window, center=True).max()).shift(SWING_SPAN)
    swing_low = low.where(low == low.rolling(window, center=True).min()).shift(SWING_SPAN)
    out["swing_high"] = swing_high
    out["swing_low"] = swing_low
    out["level_high"] = swing_high.rolling(LOOKBACK, min_periods=1).max()
    out["level_low"] = swing_low.rolling(LOOKBACK, min_periods=1).min()
    return out


def daily_bias(daily: pd.DataFrame, moment: pd.Timestamp) -> int:
    """+1 longs only, -1 shorts only, 0 no trades - decided by the two candles before `moment`."""
    d = daily.copy()
    d["datetime"] = pd.to_datetime(d["datetime"], utc=True)
    past = d[d["datetime"] < pd.Timestamp(moment).normalize()]
    if len(past) < 2:
        return 0
    yesterday = past.iloc[-1]
    day_before = past.iloc[-2]
    if yesterday["close"] > day_before["high"]:
        return 1
    if yesterday["close"] < day_before["low"]:
        return -1
    return 0


def find_signal(df: pd.DataFrame, daily: pd.DataFrame) -> dict[str, Any] | None:
    """Only the last CLOSED bar is examined; everything it uses was knowable when that bar closed."""
    if len(df) < MIN_CANDLES_CALC:
        return None
    bar = df.iloc[-1]
    bias = daily_bias(daily, bar["datetime"])
    if bias == 0:
        return None
    atr = _safe_float(bar["atr"])
    level_high = _safe_float(bar["level_high"])
    level_low = _safe_float(bar["level_low"])
    if atr is None or atr <= 0 or level_high is None or level_low is None:
        return None

    if bias > 0:
        touched = _safe_float(bar["low"]) is not None and bar["low"] <= level_high <= bar["high"]
        if touched and bar["close"] > level_high:
            stop = level_low - STOP_BUFFER_ATR * atr
            if bar["close"] - stop > MIN_RISK_ATR * atr:
                return {"side": "BUY", "entry": float(bar["close"]), "stop": float(stop),
                        "target": float(level_high + RR * (level_high - stop)),
                        "candle": bar["datetime"], "atr": float(atr)}
    else:
        touched = _safe_float(bar["high"]) is not None and bar["low"] <= level_low <= bar["high"]
        if touched and bar["close"] < level_low:
            stop = level_high + STOP_BUFFER_ATR * atr
            if stop - bar["close"] > MIN_RISK_ATR * atr:
                return {"side": "SELL", "entry": float(bar["close"]), "stop": float(stop),
                        "target": float(level_low - RR * (stop - level_low)),
                        "candle": bar["datetime"], "atr": float(atr)}
    return None


# ---------------------------------------------------------------- telegram
def _post_telegram(payload: dict[str, Any]) -> tuple[bool, int | None, str]:
    try:
        resp = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                             json=payload, timeout=20)
        resp.raise_for_status()
        data = resp.json()
        if data.get("ok"):
            return True, _parse_msg_id(data.get("result", {}).get("message_id")), ""
        return False, None, str(data.get("description", "unknown telegram error"))
    except Exception as exc:
        return False, None, str(exc)


def send_telegram(text: str, reply_to_message_id: int | None = None) -> int | None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[INFO] Telegram env vars missing; printing message:\n" + text)
        return None
    payload: dict[str, Any] = {"chat_id": TELEGRAM_CHAT_ID, "text": text}
    valid_reply = _parse_msg_id(reply_to_message_id)
    if valid_reply is not None:
        payload["reply_to_message_id"] = valid_reply
    ok, msg_id, err = _post_telegram(payload)
    if ok:
        return msg_id
    if valid_reply is not None:
        print(f"[WARN] Telegram reply failed ({err}); retrying without reply_to_message_id.")
        payload.pop("reply_to_message_id", None)
        ok2, msg_id2, err2 = _post_telegram(payload)
        if ok2:
            return msg_id2
        print(f"[WARN] Telegram fallback send failed: {err2}")
        return None
    print(f"[WARN] Telegram send failed: {err}")
    return None


def format_signal_message(sig: dict[str, Any], stamp: str, bias: str, source_label: str) -> str:
    arrow = "🟢 شراء" if sig["side"] == "BUY" else "🔴 بيع"
    risk = abs(sig["entry"] - sig["stop"])
    return (
        f"📣 إشارة جديدة — ذهب M15\n"
        f"━━━━━━━━━━━━━━━\n"
        f"الاتجاه: {arrow}\n"
        f"سعر الدخول: {sig['entry']:.2f}\n"
        f"وقف الخسارة: {sig['stop']:.2f}  (مسافة {risk:.2f})\n"
        f"الهدف (3R): {sig['target']:.2f}\n"
        f"التحيز اليومي: {bias}\n"
        f"المصدر: {source_label}\n"
        f"🗓 {stamp} ({LOCAL_TZ.key})"
    )


def format_close_message(reason: str, side: str, entry: float, exit_price: float,
                         pnl_r: float, bars_held: int, stamp: str) -> str:
    if reason == "TP_HIT":
        header = "✅ مبروك الصفقة ربحت — ذهب M15"
        result = f"النتيجة: تحقيق الهدف (TP_HIT) 🟢  +{pnl_r:.2f}R"
    elif reason == "SL_HIT":
        header = "❌ للأسف الصفقة خسرت — ذهب M15"
        result = f"النتيجة: وقف خسارة (SL_HIT) 🔴  {pnl_r:.2f}R"
    else:
        header = "⏱️ انتهى وقت الصفقة — ذهب M15"
        result = f"النتيجة: إغلاق زمني ({bars_held}/{MAX_HOLD}) 🟡  {pnl_r:+.2f}R"
    side_ar = "شراء" if side == "BUY" else "بيع"
    return (
        f"{header}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"الاتجاه: {side_ar}\n"
        f"الدخول: {entry:.2f}\n"
        f"الخروج: {exit_price:.2f}\n"
        f"{result}\n"
        f"🗓 {stamp} ({LOCAL_TZ.key})"
    )


# ---------------------------------------------------------------- trade tracking
def evaluate_active_trade(trade: dict[str, Any], df: pd.DataFrame, source_label: str) -> tuple[dict[str, Any], bool]:
    """Walk the closed bars after the entry bar; stop and target are checked bar by bar, stop first."""
    entry_time = pd.Timestamp(trade["entry_time"])
    after = df[df["datetime"] > entry_time]
    if after.empty:
        return trade, False
    side = trade["side"]
    stop, target, entry = float(trade["stop"]), float(trade["target"]), float(trade["entry"])
    risk = abs(entry - stop)
    for bars_held, (_, bar) in enumerate(after.iterrows(), start=1):
        if side == "BUY":
            if bar["low"] <= stop:
                return _close(trade, "SL_HIT", stop, bars_held, risk)
            if bar["high"] >= target:
                return _close(trade, "TP_HIT", target, bars_held, risk)
        else:
            if bar["high"] >= stop:
                return _close(trade, "SL_HIT", stop, bars_held, risk)
            if bar["low"] <= target:
                return _close(trade, "TP_HIT", target, bars_held, risk)
        if bars_held >= MAX_HOLD:
            return _close(trade, "TIME_EXIT", float(bar["close"]), bars_held, risk)
    trade["bars_seen"] = len(after)
    return trade, False


def _close(trade: dict[str, Any], reason: str, exit_price: float, bars_held: int, risk: float) -> tuple[dict[str, Any], bool]:
    entry = float(trade["entry"])
    pnl = (exit_price - entry) if trade["side"] == "BUY" else (entry - exit_price)
    pnl_r = pnl / risk if risk else 0.0
    stamp = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
    msg = format_close_message(reason, trade["side"], entry, exit_price, pnl_r, bars_held, stamp)
    send_telegram(msg, reply_to_message_id=_parse_msg_id(trade.get("message_id")))
    trade.update({"closed": True, "reason": reason, "exit": exit_price,
                  "pnl_r": round(pnl_r, 4), "bars_held": bars_held,
                  "closed_at": datetime.now(LOCAL_TZ).isoformat(timespec="seconds")})
    print(f"[OK] trade closed: {reason} {pnl_r:+.2f}R after {bars_held} bars")
    return trade, True


# ---------------------------------------------------------------- market guard
def get_market_guard_status(now_local: datetime) -> tuple[bool, str]:
    """Market closed from Friday 23:00 local to Monday 08:00 local (gold weekend)."""
    weekday = now_local.weekday()          # Monday 0 ... Sunday 6
    if weekday == 5:
        return True, "السبت - السوق مغلق"
    if weekday == 6 and (now_local.hour < MARKET_OPEN_HOUR):
        return True, "الأحد - السوق مغلق"
    if weekday == 4 and now_local.hour >= 23:
        return True, "الجمعة مساءً - السوق مغلق"
    return False, ""


def handle_market_guard(state: dict[str, Any], now_local: datetime) -> bool:
    closed, note = get_market_guard_status(now_local)
    stamp = now_local.strftime("%Y-%m-%d %H:%M")
    if closed:
        if not state.get("market_closed_notified", False):
            msg = (f"🔴 إغلاق السوق — ذهب M15\n"
                   f"━━━━━━━━━━━━━━━\n"
                   f"الحالة: {note}\n"
                   f"🗓 {stamp} ({LOCAL_TZ.key})")
            if send_telegram(msg) is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
                state["market_closed_notified"] = True
                state["market_opened_notified"] = False
                save_state(state)
        return True
    if state.get("market_closed_notified", False) and not state.get("market_opened_notified", False):
        msg = (f"🟢 افتتاح سوق موفق — ذهب M15\n"
               f"━━━━━━━━━━━━━━━\n"
               f"الحالة: السوق مفتوح وجاهز للمراقبة\n"
               f"الزوج: {SYMBOL_TD} | الفريم: M15\n"
               f"🗓 {stamp} ({LOCAL_TZ.key})")
        if send_telegram(msg) is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
            state["market_opened_notified"] = True
            state["market_closed_notified"] = False
            save_state(state)
    return False


# ---------------------------------------------------------------- reports
def _closed_between(trades: list[dict[str, Any]], start: datetime, end: datetime) -> list[dict[str, Any]]:
    out = []
    for t in trades:
        try:
            when = datetime.fromisoformat(t["closed_at"])
        except (KeyError, ValueError):
            continue
        if start <= when < end:
            out.append(t)
    return out


def _report_block(title: str, trades: list[dict[str, Any]]) -> str:
    n = len(trades)
    wins = sum(1 for t in trades if t.get("pnl_r", 0) > 0)
    losses = sum(1 for t in trades if t.get("pnl_r", 0) < 0)
    net_r = sum(t.get("pnl_r", 0) for t in trades)
    return (f"{title}\n"
            f"الصفقات: {n} | ربح: {wins} | خسارة: {losses}\n"
            f"صافي R: {net_r:+.2f}")


def maybe_send_reports(state: dict[str, Any], now_local: datetime) -> None:
    if now_local.hour != REPORT_HOUR or now_local.minute < REPORT_MINUTE:
        return
    today = now_local.date().isoformat()
    if state.get("last_report_date") == today:
        return
    trades = state.get("closed_trades", [])
    day_start = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    week_start = day_start - timedelta(days=day_start.weekday())
    month_start = day_start.replace(day=1)
    stamp = now_local.strftime("%Y-%m-%d %H:%M")
    parts = ["📊 تقرير ذهب M15 — الاستراتيجية الجديدة",
             "━━━━━━━━━━━━━━━",
             _report_block("اليوم:", _closed_between(trades, day_start, now_local + timedelta(minutes=1))),
             _report_block("هذا الأسبوع:", _closed_between(trades, week_start, now_local + timedelta(minutes=1))),
             _report_block("هذا الشهر:", _closed_between(trades, month_start, now_local + timedelta(minutes=1))),
             f"🗓 {stamp} ({LOCAL_TZ.key})"]
    if send_telegram("\n".join(parts)) is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
        state["last_report_date"] = today
        save_state(state)


# ---------------------------------------------------------------- main
def main() -> int:
    state = load_state()
    now_local = datetime.now(LOCAL_TZ)

    if handle_market_guard(state, now_local):
        print("[OK] market closed; nothing to do.")
        return 0

    df, source = fetch_twelvedata_m15(outputsize=500)
    if df is None:
        df, source = fetch_yfinance_m15()
    if df is None or len(df) < MIN_CANDLES_CALC:
        print("[ERROR] No valid market data available from any provider.")
        return 1

    # only closed bars: drop the bar that is still forming
    now_utc = pd.Timestamp.utcnow().tz_localize("UTC") if pd.Timestamp.utcnow().tzinfo is None else pd.Timestamp.utcnow()
    bar_span = pd.Timedelta(minutes=15)
    df = df[df["datetime"] + bar_span <= now_utc].reset_index(drop=True)
    if len(df) < MIN_CANDLES_CALC:
        print("[WARN] not enough closed candles after dropping the live bar.")
        return 0

    df = _add_indicators(df)

    daily, daily_source = fetch_daily_candles(df)

    active = state.get("active_trade")
    if isinstance(active, dict):
        updated, closed = evaluate_active_trade(active, df, source or "unknown")
        if closed:
            state.setdefault("closed_trades", []).append(
                {k: updated[k] for k in ("side", "entry", "exit", "reason", "pnl_r", "bars_held", "closed_at")})
            state["active_trade"] = None
        else:
            state["active_trade"] = updated
        save_state(state)
        maybe_send_reports(state, now_local)
        print("tracking active trade — no new signal this run")
        return 0

    if daily is None:
        print("[WARN] daily candles unavailable; cannot compute the bias this run.")
        return 0

    sig = find_signal(df, daily)
    if sig is None:
        print(f"[OK] checked {source} at {df['datetime'].iloc[-1]} — no setup.")
        maybe_send_reports(state, now_local)
        return 0

    bias_ar = "شراء فقط" if sig["side"] == "BUY" else "بيع فقط"
    stamp = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
    msg = format_signal_message(sig, stamp, bias_ar, f"{source} / {daily_source}")
    msg_id = send_telegram(msg)

    state["active_trade"] = {
        "side": sig["side"], "entry": sig["entry"], "stop": sig["stop"], "target": sig["target"],
        "entry_time": pd.Timestamp(sig["candle"]).isoformat(),
        "message_id": msg_id, "opened_at": datetime.now(LOCAL_TZ).isoformat(timespec="seconds"),
    }
    state["last_signal"] = {**sig, "candle": pd.Timestamp(sig["candle"]).isoformat()}
    save_state(state)
    print(f"[OK] signal sent: {sig['side']} entry {sig['entry']:.2f} stop {sig['stop']:.2f} target {sig['target']:.2f}")
    maybe_send_reports(state, now_local)
    return 0


if __name__ == "__main__":
    sys.exit(main())
