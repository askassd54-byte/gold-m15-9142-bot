import json
import os
from pathlib import Path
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

# مفتاح Twelve Data المضمّن للتجربة بناءً على طلبك (الأولوية تبقى لمتغيرات البيئة)
EMBEDDED_TD_KEY = "5d43d790ef114a7994876c0829e9fe4a"

TELEGRAM_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
STATE_FILE = Path("state_gold_m15_rank9142.json")


def get_td_keys() -> list[str]:
    keys: list[str] = []
    env_multi = os.getenv("TWELVEDATA_API_KEYS", "")
    for k in env_multi.split(","):
        k = k.strip()
        if k and k not in keys:
            keys.append(k)

    for env_name in ("TD_KEY_1", "TD_KEY_2", "TD_KEY_3", "TWELVEDATA_API_KEY"):
        val = os.getenv(env_name, "").strip()
        if val and val not in keys:
            keys.append(val)

    if EMBEDDED_TD_KEY and EMBEDDED_TD_KEY not in keys:
        keys.append(EMBEDDED_TD_KEY)

    return keys


def fetch_twelvedata_m15(outputsize: int = 120) -> tuple[pd.DataFrame | None, str | None]:
    url = "https://api.twelvedata.com/time_series"
    for idx, key in enumerate(get_td_keys(), start=1):
        params = {
            "symbol": SYMBOL_TD,
            "interval": INTERVAL_TD,
            "outputsize": outputsize,
            "timezone": "UTC",
            "apikey": key,
        }
        try:
            resp = requests.get(url, params=params, timeout=20)
            data = resp.json()
            if data.get("status") == "ok" and "values" in data:
                df = pd.DataFrame(data["values"])
                df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
                for col in ("open", "high", "low", "close"):
                    df[col] = pd.to_numeric(df[col], errors="coerce")
                df = df.dropna().sort_values("datetime").reset_index(drop=True)
                if len(df) >= 30:
                    return df, f"TwelveData#{idx} ({SYMBOL_TD})"
        except Exception as exc:
            print(f"[WARN] TwelveData key #{idx} failed: {exc}")
            continue
    return None, None


def fetch_yfinance_m15() -> tuple[pd.DataFrame | None, str | None]:
    try:
        df = yf.download(SYMBOL_YF, period="5d", interval="15m", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None, None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = [c[0].lower() for c in df.columns]
        else:
            df.columns = [str(c).lower() for c in df.columns]
        df = df.reset_index()
        time_col = "datetime" if "datetime" in df.columns else "date"
        df["datetime"] = pd.to_datetime(df[time_col], utc=True)
        df = df[["datetime", "open", "high", "low", "close"]].dropna()
        df = df.sort_values("datetime").reset_index(drop=True)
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
    out["atr"] = tr.ewm(alpha=1 / ATR_PERIOD, adjust=False).mean()
    return out


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"active_trade": None}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def send_telegram(text: str, reply_to_message_id: int | None = None) -> int | None:
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        print("[INFO] Telegram env vars missing; printing message:\n" + text)
        return None
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
    }
    if reply_to_message_id is not None:
        payload["reply_to_message_id"] = reply_to_message_id
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
            json=payload,
            timeout=20,
        )
        data = r.json()
        if data.get("ok"):
            return data["result"]["message_id"]
    except Exception as exc:
        print(f"[WARN] Telegram send failed: {exc}")
    return None


def evaluate_active_trade(trade: dict, df: pd.DataFrame, source_label: str) -> tuple[dict | None, bool]:
    latest = df.iloc[-1]
    candle_time = latest["datetime"]
    high = float(latest["high"])
    low = float(latest["low"])
    close = float(latest["close"])

    bars_held = int(trade.get("bars_held", 0)) + 1
    trade["bars_held"] = bars_held

    side = trade["side"]
    sl = float(trade["sl"])
    tp = float(trade["tp"])
    msg_id = trade.get("message_id")

    reason = None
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
        msg = (
            f"📌 إغلاق صفقة ({reason}) — ذهب M15\n"
            f"━━━━━━━━━━━━━━━\n"
            f"الاتجاه: {side} | الدخول: {trade['entry']}\n"
            f"سعر الخروج: {round(exit_price, 3)}\n"
            f"عدد الشمعات: {bars_held}/{MAX_HOLD}\n"
            f"المصدر: {source_label}\n"
            f"🗓️ {candle_time.strftime('%Y-%m-%d %H:%M UTC')}"
        )
        send_telegram(msg, reply_to_message_id=msg_id)
        return None, True

    return trade, False


def main() -> None:
    df, source = fetch_twelvedata_m15(outputsize=120)
    if df is None:
        df, source = fetch_yfinance_m15()
    if df is None or len(df) < 20:
        print("[ERROR] No market data available.")
        return

    df = compute_indicators(df)
    state = load_state()
    active_trade = state.get("active_trade")

    if active_trade:
        updated, closed = evaluate_active_trade(active_trade, df, source or "unknown")
        if closed:
            state["active_trade"] = None
        else:
            state["active_trade"] = updated
        save_state(state)
        print("skipping new signal — active trade tracked")
        return

    prev = df.iloc[-2]
    curr = df.iloc[-1]

    bull_cross = prev["ema_fast"] <= prev["ema_slow"] and curr["ema_fast"] > curr["ema_slow"]
    bear_cross = prev["ema_fast"] >= prev["ema_slow"] and curr["ema_fast"] < curr["ema_slow"]

    if not (bull_cross or bear_cross):
        print(f"[OK] Checked {source} at {curr['datetime']} — no crossover.")
        return

    side = "BUY" if bull_cross else "SELL"
    entry = float(curr["close"])
    atr = float(curr["atr"])
    if np.isnan(atr) or atr <= 0:
        print("[WARN] Invalid ATR; skipping signal.")
        return

    sl = entry - SL_ATR * atr if side == "BUY" else entry + SL_ATR * atr
    tp = entry + TP_ATR * atr if side == "BUY" else entry - TP_ATR * atr

    now_utc = pd.Timestamp.now(tz="UTC")
    age_min = (now_utc - curr["datetime"]).total_seconds() / 60.0

    icon = "🟩" if side == "BUY" else "🟥"
    label = "شراء" if side == "BUY" else "بيع"
    msg = (
        f"{icon} إشارة {label} — ذهب M15\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📍 سعر الدخول: {round(entry, 3)}\n"
        f"🔴 وقف الخسارة (SL): {round(sl, 3)}\n"
        f"🟢 الهدف (TP): {round(tp, 3)}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📊 المصدر: {source} | الرتبة: 9142\n"
        f"⏳ الحد الزمني: {MAX_HOLD} شمعات\n"
        f"🗓️ {curr['datetime'].strftime('%Y-%m-%d %H:%M UTC')} (عمرها {age_min:.1f} د)"
    )

    msg_id = send_telegram(msg)
    state["active_trade"] = {
        "side": side,
        "entry": round(entry, 3),
        "sl": round(sl, 3),
        "tp": round(tp, 3),
        "bars_held": 0,
        "message_id": msg_id,
        "source": source,
    }
    save_state(state)
    print(f"[OK] Signal sent ({side}) from {source}.")


if __name__ == "__main__":
    main()
