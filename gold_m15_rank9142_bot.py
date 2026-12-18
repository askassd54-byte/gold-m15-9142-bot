from datetime import datetime, timezone
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf

GOLD_CANDIDATES = ["GC=F", "XAUUSD=X"]
STATE_FILE = Path("state_gold_m15_rank9142.json")

# إعدادات الاستراتيجية الفائزة: rank_idx = 9142 (FAST_EMA_CROSS)
FAST_EMA = 5
SLOW_EMA = 15
ATR_PERIOD = 7
SL_ATR = 1.0
TP_ATR = 2.2
MAX_HOLD = 10

# الحد الأقصى لعمر الشمعة بالدقائق قبل اعتبار الإشارة متأخرة ورفض إرسالها
MAX_CANDLE_AGE_MINUTES = 25

# الوضع الطبيعي: لا يرسل إلا عند تحقق إشارة حقيقية جديدة على أحدث شمعة
FORCE_TEST_SIGNAL = False


def get_env_config() -> tuple[str, str]:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise ValueError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variables.")
    return token, chat_id


def fetch_gold_m15() -> tuple[str, pd.DataFrame]:
    for sym in GOLD_CANDIDATES:
        raw = yf.download(sym, period="10d", interval="15m", auto_adjust=False, progress=False)
        if raw is None or raw.empty:
            continue
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        df = raw[["Open", "High", "Low", "Close"]].dropna().copy()
        if len(df) >= 60:
            idx = pd.to_datetime(df.index, utc=True)
            df.index = idx
            df = df.sort_index()
            return sym, df
    raise RuntimeError("Could not fetch sufficient M15 data for Gold from yfinance.")


def compute_ema(close: np.ndarray, period: int) -> np.ndarray:
    return np.asarray(pd.Series(close, dtype=float).ewm(span=period, adjust=False).mean(), dtype=float)


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    h = pd.Series(high, dtype=float)
    l = pd.Series(low, dtype=float)
    c = pd.Series(close, dtype=float)
    prev_c = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return np.asarray(atr, dtype=float)


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Could not read state file: {exc}")
    return {"last_signal_key": None}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def send_telegram_message(token: str, chat_id: str, text: str) -> bool:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    response = requests.post(url, json=payload, timeout=20)
    if not response.ok:
        print(f"[ERROR] Telegram API failed ({response.status_code}): {response.text}")
        return False
    print("[OK] Telegram message sent successfully.")
    return True


def evaluate_rank_9142(sym: str, df: pd.DataFrame) -> dict:
    close = df["Close"].to_numpy(dtype=float)
    high = df["High"].to_numpy(dtype=float)
    low = df["Low"].to_numpy(dtype=float)

    fast_e = compute_ema(close, FAST_EMA)
    slow_e = compute_ema(close, SLOW_EMA)
    atr = compute_atr(high, low, close, ATR_PERIOD)

    diff = fast_e - slow_e
    idx = len(df) - 1
    prev_diff = diff[idx - 1]
    curr_diff = diff[idx]

    candle_dt = df.index[idx].to_pydatetime()
    if candle_dt.tzinfo is None:
        candle_dt = candle_dt.replace(tzinfo=timezone.utc)
    now_utc = datetime.now(timezone.utc)
    age_minutes = (now_utc - candle_dt).total_seconds() / 60.0

    candle_ts = candle_dt.strftime("%Y-%m-%d %H:%M UTC")
    entry = float(close[idx])
    curr_atr = float(atr[idx]) if not np.isnan(atr[idx]) else 0.0

    signal = None
    sl_price = None
    tp_price = None

    if prev_diff <= 0 and curr_diff > 0 and curr_atr > 0:
        signal = "BUY"
        sl_price = round(entry - SL_ATR * curr_atr, 2)
        tp_price = round(entry + TP_ATR * curr_atr, 2)
    elif prev_diff >= 0 and curr_diff < 0 and curr_atr > 0:
        signal = "SELL"
        sl_price = round(entry + SL_ATR * curr_atr, 2)
        tp_price = round(entry - TP_ATR * curr_atr, 2)

    return {
        "symbol": sym,
        "candle_time": candle_ts,
        "age_minutes": round(age_minutes, 1),
        "price": round(entry, 2),
        "atr": round(curr_atr, 2),
        "signal": signal,
        "sl": sl_price,
        "tp": tp_price,
        "diff": round(float(curr_diff), 4),
    }


def main() -> None:
    token, chat_id = get_env_config()
    state = load_state()
    sym, df = fetch_gold_m15()
    res = evaluate_rank_9142(sym, df)

    print(
        f"[CHECK] Sym={res['symbol']} | TF=M15 | Rank=9142 (EMA {FAST_EMA}/{SLOW_EMA}, ATR {ATR_PERIOD}) | "
        f"Candle={res['candle_time']} | Age={res['age_minutes']}m | Close={res['price']} | "
        f"ATR={res['atr']} | Diff={res['diff']} | Signal={res['signal']}"
    )

    if FORCE_TEST_SIGNAL:
        test_msg = (
            f"<b>Gold XAU/USD M15 — TEST SIGNAL</b>\n"
            f"<b>Source:</b> {res['symbol']}\n"
            f"<b>Candle:</b> {res['candle_time']} (age: {res['age_minutes']}m)\n"
            f"<b>Price:</b> {res['price']}\n"
            f"<b>ATR:</b> {res['atr']}\n"
            f"<b>Status:</b> Telegram delivery test OK"
        )
        send_telegram_message(token, chat_id, test_msg)
        return

    signal = res["signal"]
    if signal in ("BUY", "SELL"):
        if res["age_minutes"] > MAX_CANDLE_AGE_MINUTES or res["age_minutes"] < -5:
            print(
                f"[SKIP] Stale or invalid candle ({res['age_minutes']}m > {MAX_CANDLE_AGE_MINUTES}m). "
                f"Signal {signal} not sent."
            )
            return

        signal_key = f"{res['candle_time']}_{signal}"
        if state.get("last_signal_key") == signal_key:
            print(f"[SKIP] Signal already sent for {signal_key}.")
            return

        msg = (
            f"<b>Gold XAU/USD M15 — Rank 9142</b>\n"
            f"<b>Direction:</b> {signal}\n"
            f"<b>Source:</b> {res['symbol']} (approx. feed, verify broker price)\n"
            f"<b>Candle:</b> {res['candle_time']} (age: {res['age_minutes']}m)\n"
            f"<b>Entry (approx):</b> {res['price']}\n"
            f"<b>SL ({SL_ATR}x ATR):</b> {res['sl']}\n"
            f"<b>TP ({TP_ATR}x ATR):</b> {res['tp']}\n"
            f"<b>Max Hold:</b> {MAX_HOLD} candles"
        )
        if send_telegram_message(token, chat_id, msg):
            state["last_signal_key"] = signal_key
            save_state(state)
    else:
        print("[INFO] No new EMA crossover signal on latest candle.")


if __name__ == "__main__":
    main()
