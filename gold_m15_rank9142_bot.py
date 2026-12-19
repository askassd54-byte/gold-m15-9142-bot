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

# إعدادات الاستراتيجية الأساسية (ثابتة)
SYMBOL_TD = "XAU/USD"
INTERVAL_TD = "15min"
SYMBOL_YF = "GC=F"
EMA_FAST = 5
EMA_SLOW = 15
ATR_PERIOD = 7
SL_ATR = 1.0
TP_ATR = 2.2
MAX_HOLD = 10
MIN_CANDLES_TD = 30
MIN_CANDLES_CALC = 20

# إعدادات حارس إجازة السوق (التوقيت المحلي: 00:00 إغلاق -> الاثنين 08:00 افتتاح)
LOCAL_TZ = ZoneInfo(os.getenv("MARKET_TZ", "Asia/Hebron"))
MARKET_OPEN_HOUR = 8
MARKET_OPEN_MINUTE = 0

# مفتاح Twelve Data المضمّن للتجربة (الأولوية تبقى لمتغيرات البيئة)
EMBEDDED_TD_KEY = "5d43d790ef114a7994876c0829e9fe4a"

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
STATE_FILE = Path(os.getenv("STATE_FILE", "state_gold_m15_rank9142.json"))


def get_td_keys() -> list[str]:
    keys: list[str] = []
    env_multi = os.getenv("TWELVEDATA_API_KEYS", "")
    for raw in env_multi.split(","):
        key = raw.strip()
        if key and key not in keys:
            keys.append(key)

    for env_name in ("TD_KEY_1", "TD_KEY_2", "TD_KEY_3", "TWELVEDATA_API_KEY"):
        val = os.getenv(env_name, "").strip()
        if val and val not in keys:
            keys.append(val)

    if EMBEDDED_TD_KEY and EMBEDDED_TD_KEY not in keys:
        keys.append(EMBEDDED_TD_KEY)

    return keys


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if val is None or isinstance(val, bool):
        return default
    try:
        num = float(val)
        return num if np.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _normalize_ohlc_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["datetime"] = pd.to_datetime(out["datetime"], utc=True, errors="coerce")
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = (
        out.dropna(subset=["datetime", "open", "high", "low", "close"])
        .drop_duplicates(subset=["datetime"], keep="last")
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    return out


def fetch_twelvedata_m15(outputsize: int = 120) -> tuple[pd.DataFrame | None, str | None]:
    keys = get_td_keys()
    if not keys:
        print("[WARN] No TwelveData API keys configured.")
        return None, None

    url = "https://api.twelvedata.com/time_series"
    with requests.Session() as session:
        for idx, key in enumerate(keys, start=1):
            params = {
                "symbol": SYMBOL_TD,
                "interval": INTERVAL_TD,
                "outputsize": outputsize,
                "timezone": "UTC",
                "apikey": key,
            }
            try:
                resp = session.get(url, params=params, timeout=20)
                if resp.status_code == 429:
                    print(f"[WARN] TwelveData key #{idx} hit HTTP 429 rate limit; rotating.")
                    continue
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()

                if data.get("status") != "ok" or not isinstance(data.get("values"), list):
                    err_code = data.get("code", "N/A")
                    err_msg = data.get("message", "invalid response")
                    print(f"[WARN] TwelveData key #{idx} rejected ({err_code}): {err_msg}")
                    continue

                df = _normalize_ohlc_df(pd.DataFrame(data["values"]))
                if len(df) < MIN_CANDLES_TD:
                    print(f"[WARN] TwelveData key #{idx} returned too few candles ({len(df)}).")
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
        df = yf.download(
            SYMBOL_YF,
            period="5d",
            interval="15m",
            progress=False,
            auto_adjust=False,
            threads=False,
        )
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


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = out["close"].ewm(span=EMA_FAST, adjust=False).mean()
    out["ema_slow"] = out["close"].ewm(span=EMA_SLOW, adjust=False).mean()

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.ewm(alpha=1.0 / ATR_PERIOD, adjust=False).mean()
    return out


def load_state() -> dict[str, Any]:
    default_state: dict[str, Any] = {
        "active_trade": None,
        "market_closed_notified": False,
        "market_opened_notified": False,
        "weekend_cycle_id": None,
    }
    if STATE_FILE.exists():
        try:
            raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                active = raw.get("active_trade")
                if active is not None and not isinstance(active, dict):
                    active = None
                return {
                    "active_trade": active,
                    "market_closed_notified": bool(raw.get("market_closed_notified", False)),
                    "market_opened_notified": bool(raw.get("market_opened_notified", False)),
                    "weekend_cycle_id": raw.get("weekend_cycle_id"),
                }
        except Exception as exc:
            print(f"[WARN] Failed to parse state file, resetting: {exc}")
    return default_state


def save_state(state: dict[str, Any]) -> None:
    if STATE_FILE.parent and str(STATE_FILE.parent) != ".":
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp_file = STATE_FILE.with_name(f"{STATE_FILE.name}.tmp")
    payload = json.dumps(state, ensure_ascii=False, indent=2)
    tmp_file.write_text(payload, encoding="utf-8")
    os.replace(tmp_file, STATE_FILE)


def _parse_msg_id(raw_msg_id: Any) -> int | None:
    if raw_msg_id is None or isinstance(raw_msg_id, bool):
        return None
    try:
        val = int(raw_msg_id)
        return val if val > 0 else None
    except (TypeError, ValueError):
        return None


def _post_telegram(payload: dict[str, Any]) -> tuple[bool, int | None, str]:
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json=payload,
            timeout=20,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("ok"):
            msg_id = _parse_msg_id(data.get("result", {}).get("message_id"))
            return True, msg_id, ""
        return False, None, str(data.get("description", "unknown telegram error"))
    except Exception as exc:
        return False, None, str(exc)


def send_telegram(text: str, reply_to_message_id: int | None = None) -> int | None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[INFO] Telegram env vars missing; printing message:\n" + text)
        return None

    payload: dict[str, Any] = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
    }
    valid_reply_id = _parse_msg_id(reply_to_message_id)
    if valid_reply_id is not None:
        payload["reply_to_message_id"] = valid_reply_id

    ok, msg_id, err = _post_telegram(payload)
    if ok:
        return msg_id

    if valid_reply_id is not None:
        print(f"[WARN] Telegram reply failed ({err}); retrying without reply_to_message_id.")
        payload.pop("reply_to_message_id", None)
        ok2, msg_id2, err2 = _post_telegram(payload)
        if ok2:
            return msg_id2
        print(f"[WARN] Telegram fallback send failed: {err2}")
        return None

    print(f"[WARN] Telegram send failed: {err}")
    return None


def get_market_guard_status(now_local: datetime) -> tuple[bool, str]:
    """
    إغلاق السوق: عطلة نهاية الأسبوع (السبت والأحد) والإثنين قبل 08:00 بالتوقيت المحلي.
    افتتاح السوق: الإثنين الساعة 08:00 صباحاً بالتوقيت المحلي.
    weekday(): 0=Mon, 1=Tue, 2=Wed, 3=Thu, 4=Fri, 5=Sat, 6=Sun
    """
    wd = now_local.weekday()
    if wd in (5, 6):
        return True, "weekend_closed"
    if wd == 0 and (now_local.hour, now_local.minute) < (MARKET_OPEN_HOUR, MARKET_OPEN_MINUTE):
        return True, "monday_pre_open"
    return False, "open"


def _compute_weekend_cycle_id(now_local: datetime) -> str:
    offset_days = (now_local.weekday() - 5) % 7
    sat_date = now_local.date() - timedelta(days=offset_days)
    return sat_date.isoformat()


def handle_market_guard(state: dict[str, Any], now_local: datetime) -> bool:
    """يرجع True إذا كان البوت محظوراً حالياً ويجب إيقاف التداول."""
    is_closed, reason = get_market_guard_status(now_local)
    stamp = now_local.strftime("%Y-%m-%d %H:%M")

    if is_closed:
        cycle_id = state.get("weekend_cycle_id")
        if not cycle_id:
            cycle_id = _compute_weekend_cycle_id(now_local)
            state["weekend_cycle_id"] = cycle_id

        if not state.get("market_closed_notified", False):
            msg = (
                f"🔒 تم إغلاق السوق — ذهب M15\n"
                f"━━━━━━━━━━━━━━━\n"
                f"الحالة: إجازة نهاية الأسبوع (حظر حتى الاثنين 08:00)\n"
                f"الزوج: {SYMBOL_TD}\n"
                f"🗓️ {stamp} ({LOCAL_TZ.key})"
            )
            sent_id = send_telegram(msg)
            if sent_id is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
                state["market_closed_notified"] = True
                state["market_opened_notified"] = False
            save_state(state)
        print(f"[GUARD] Market closed ({reason}) at {stamp} — skipping signals.")
        return True

    if state.get("market_closed_notified", False) and not state.get("market_opened_notified", False):
        msg = (
            f"🟢 افتتاح سوق موفق — ذهب M15\n"
            f"━━━━━━━━━━━━━━━\n"
            f"الحالة: السوق مفتوح وجاهز للمراقبة\n"
            f"الزوج: {SYMBOL_TD} | الفريم: M15\n"
            f"🗓️ {stamp} ({LOCAL_TZ.key})"
        )
        sent_id = send_telegram(msg)
        if sent_id is not None or not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
            state["market_opened_notified"] = True
            state["market_closed_notified"] = False
            state["weekend_cycle_id"] = None
        save_state(state)

    return False


def format_close_message(
    reason: str,
    side: str,
    entry: float | None,
    exit_price: float,
    bars_held: int,
    source_label: str,
    candle_time: pd.Timestamp,
) -> str:
    if reason == "SL_HIT":
        header = "❌ للأسف الصفقة خسرت — ذهب M15"
        result_line = "النتيجة: وقف خسارة (SL_HIT) 🔴"
    elif reason == "TP_HIT":
        header = "✅ مبروك الصفقة ربحت — ذهب M15"
        result_line = "النتيجة: تحقيق الهدف (TP_HIT) 🟢"
    else:
        header = "⏱️ انتهى وقت الصفقة — ذهب M15"
        result_line = f"النتيجة: إغلاق زمني ({bars_held}/{MAX_HOLD}) 🟡"

    return (
        f"{header}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"الاتجاه: {side} | الدخول: {entry}\n"
        f"سعر الخروج: {round(exit_price, 3)}\n"
        f"{result_line}\n"
        f"عدد الشمعات: {bars_held}/{MAX_HOLD}\n"
        f"المصدر: {source_label}\n"
        f"🗓️ {candle_time.strftime('%Y-%m-%d %H:%M UTC')}"
    )


def evaluate_active_trade(
    trade: dict[str, Any], df: pd.DataFrame, source_label: str
) -> tuple[dict[str, Any] | None, bool]:
    latest = df.iloc[-1]
    candle_time = latest["datetime"]
    high = _safe_float(latest["high"])
    low = _safe_float(latest["low"])
    close = _safe_float(latest["close"])

    if high is None or low is None or close is None or close <= 0:
        print("[WARN] Invalid OHLC values in latest candle; skipping active trade evaluation.")
        return trade, False

    prev_source = str(trade.get("source") or "")
    if prev_source and prev_source != source_label:
        print(f"[WARN] Source changed during active trade: '{prev_source}' -> '{source_label}'")

    try:
        bars_held = int(trade.get("bars_held", 0)) + 1
    except (TypeError, ValueError):
        bars_held = 1
    trade["bars_held"] = bars_held

    side = str(trade.get("side", "BUY")).upper()
    entry = _safe_float(trade.get("entry"), close)
    sl = _safe_float(trade.get("sl"))
    tp = _safe_float(trade.get("tp"))
    if sl is None or tp is None:
        print("[WARN] Active trade missing valid SL/TP; keeping state without closing.")
        return trade, False

    msg_id = _parse_msg_id(trade.get("message_id"))

    reason: str | None = None
    exit_price = close

    if side == "BUY":
        if low <= sl:
            reason = "SL_HIT"
            exit_price = sl
        elif high >= tp:
            reason = "TP_HIT"
            exit_price = tp
    else:
        if high >= sl:
            reason = "SL_HIT"
            exit_price = sl
        elif low <= tp:
            reason = "TP_HIT"
            exit_price = tp

    if reason is None and bars_held >= MAX_HOLD:
        reason = "TIME_EXIT"
        exit_price = close

    if reason:
        msg = format_close_message(
            reason=reason,
            side=side,
            entry=entry,
            exit_price=exit_price,
            bars_held=bars_held,
            source_label=source_label,
            candle_time=candle_time,
        )
        sent_id = send_telegram(msg, reply_to_message_id=msg_id)
        if sent_id is None and TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
            print(f"[WARN] Trade close ({reason}) could not be confirmed on Telegram; closing state anyway.")
        return None, True

    return trade, False


def main() -> int:
    state = load_state()
    now_local = datetime.now(LOCAL_TZ)

    if handle_market_guard(state, now_local):
        return 0

    df, source = fetch_twelvedata_m15(outputsize=120)
    if df is None:
        df, source = fetch_yfinance_m15()
    if df is None or len(df) < MIN_CANDLES_CALC:
        print("[ERROR] No valid market data available from any provider.")
        return 1

    df = compute_indicators(df)
    active_trade = state.get("active_trade")

    if isinstance(active_trade, dict):
        updated, closed = evaluate_active_trade(active_trade, df, source or "unknown")
        state["active_trade"] = None if closed else updated
        save_state(state)
        print("skipping new signal — active trade tracked")
        return 0

    prev = df.iloc[-2]
    curr = df.iloc[-1]

    vals = [
        _safe_float(prev["ema_fast"]),
        _safe_float(prev["ema_slow"]),
        _safe_float(curr["ema_fast"]),
        _safe_float(curr["ema_slow"]),
        _safe_float(curr["close"]),
        _safe_float(curr["atr"]),
    ]
    if any(v is None for v in vals):
        print("[WARN] Indicator, ATR, or close values contain NaN/Inf; skipping run.")
        return 0

    prev_fast, prev_slow, curr_fast, curr_slow, entry, atr = vals
    assert prev_fast is not None and prev_slow is not None
    assert curr_fast is not None and curr_slow is not None
    assert entry is not None and atr is not None

    bull_cross = bool(prev_fast <= prev_slow and curr_fast > curr_slow)
    bear_cross = bool(prev_fast >= prev_slow and curr_fast < curr_slow)

    if not (bull_cross or bear_cross):
        print(f"[OK] Checked {source} at {curr['datetime']} — no crossover.")
        return 0

    side = "BUY" if bull_cross else "SELL"
    if atr <= 0 or entry <= 0:
        print("[WARN] Invalid ATR or entry price; skipping signal.")
        return 0

    sl = entry - SL_ATR * atr if side == "BUY" else entry + SL_ATR * atr
    tp = entry + TP_ATR * atr if side == "BUY" else entry - TP_ATR * atr

    now_utc = pd.Timestamp.now(tz="UTC")
    age_min = max(0.0, (now_utc - curr["datetime"]).total_seconds() / 60.0)

    icon = "🟩" if side == "BUY" else "🟥"
    label = "شراء" if side == "BUY" else "بيع"
    entry_r = round(entry, 3)
    sl_r = round(sl, 3)
    tp_r = round(tp, 3)

    msg = (
        f"{icon} إشارة {label} — ذهب M15\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📍 سعر الدخول: {entry_r}\n"
        f"🔴 وقف الخسارة (SL): {sl_r}\n"
        f"🟢 الهدف (TP): {tp_r}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📊 المصدر: {source} | الرتبة: 9142\n"
        f"⏳ الحد الزمني: {MAX_HOLD} شمعات\n"
        f"🗓️ {curr['datetime'].strftime('%Y-%m-%d %H:%M UTC')} (عمرها {age_min:.1f} د)"
    )

    msg_id = send_telegram(msg)
    if msg_id is None and TELEGRAM_TOKEN and TELEGRAM_CHAT_ID:
        print("[WARN] Signal Telegram delivery failed; state still updated to avoid duplicate spam.")

    state["active_trade"] = {
        "side": side,
        "entry": entry_r,
        "sl": sl_r,
        "tp": tp_r,
        "bars_held": 0,
        "message_id": msg_id,
        "source": source,
        "telegram_sent": msg_id is not None,
    }
    save_state(state)
    print(f"[OK] Signal sent ({side}) from {source}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
