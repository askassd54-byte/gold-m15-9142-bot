from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import requests
import yfinance as yf

GOLD_CANDIDATES = ["GC=F", "XAUUSD=X"]
STATE_FILE = Path("state_gold_m15_rank9142.json")

# إعدادات الاستراتيجية الفائزة: rank_idx = 9142 (FAST_EMA_CROSS) — ممنوع تعديلها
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


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
        return num if math.isfinite(num) else default
    except (TypeError, ValueError):
        return default


def _safe_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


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
        required_cols = ["Open", "High", "Low", "Close"]
        if not all(col in raw.columns for col in required_cols):
            continue
        df = raw[required_cols].dropna().copy()
        if len(df) >= 60:
            idx = pd.to_datetime(df.index, utc=True)
            df.index = idx
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if len(df) >= 60:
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


def load_state() -> dict[str, Any]:
    default_state: dict[str, Any] = {
        "last_signal_key": None,
        "active_trade": None,
    }
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                last_key = data.get("last_signal_key")
                default_state["last_signal_key"] = str(last_key) if isinstance(last_key, str) else None
                active = data.get("active_trade")
                default_state["active_trade"] = active if isinstance(active, dict) else None
                return default_state
        except Exception as exc:
            print(f"[WARN] Could not read state file: {exc}")
    return default_state


def save_state(state: dict[str, Any]) -> None:
    tmp_file = STATE_FILE.with_name(f"{STATE_FILE.name}.tmp")
    content = json.dumps(state, indent=2, ensure_ascii=False)
    try:
        tmp_file.write_text(content, encoding="utf-8")
        os.replace(tmp_file, STATE_FILE)
    except Exception:
        if tmp_file.exists():
            try:
                tmp_file.unlink()
            except OSError:
                pass
        raise


def send_telegram_message(
    token: str,
    chat_id: str,
    text: str,
    reply_to_message_id: int | None = None,
) -> tuple[bool, int | None]:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload: dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    if reply_to_message_id is not None:
        payload["reply_to_message_id"] = reply_to_message_id
        payload["allow_sending_without_reply"] = True

    try:
        response = requests.post(url, json=payload, timeout=20)
    except Exception as exc:
        print(f"[ERROR] Telegram request failed: {exc}")
        return False, None

    if not response.ok:
        print(f"[ERROR] Telegram API failed ({response.status_code}): {response.text}")
        return False, None

    message_id: int | None = None
    try:
        data = response.json()
        result = data.get("result") if isinstance(data, dict) else None
        if isinstance(result, dict):
            message_id = _safe_int(result.get("message_id"))
    except Exception as exc:
        print(f"[WARN] Could not parse Telegram message_id: {exc}")

    print(f"[OK] Telegram message sent successfully (message_id={message_id}).")
    return True, message_id


def format_signal_card(res: dict[str, Any]) -> str:
    signal = str(res["signal"])
    if signal == "BUY":
        header = "🟩 <b>إشارة شراء — ذهب M15</b>"
    else:
        header = "🟥 <b>إشارة بيع — ذهب M15</b>"

    age_str = f" (عمرها {res['age_minutes']} د)" if "age_minutes" in res else ""
    return (
        f"{header}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📍 <b>سعر الدخول:</b> <code>{res['price']}</code>\n"
        f"🔴 <b>وقف الخسارة (SL):</b> <code>{res['sl']}</code>\n"
        f"🟢 <b>الهدف (TP):</b> <code>{res['tp']}</code>\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📊 <b>المصدر:</b> {res['symbol']} | <b>الرتبة:</b> 9142\n"
        f"⏳ <b>الحد الزمني:</b> {MAX_HOLD} شمعات\n"
        f"🗓️ <code>{res['candle_time']}</code>{age_str}"
    )


def format_trade_update_reply(
    trade: dict[str, Any],
    outcome: str,
    exit_price: float,
    candle_ts: str,
    bars_held: int,
    max_hold: int,
) -> str:
    direction = str(trade.get("direction", "")).upper()
    entry = _safe_float(trade.get("entry"), 0.0)
    diff_points = (exit_price - entry) if direction == "BUY" else (entry - exit_price)
    sign = "+" if diff_points >= 0 else ""

    if outcome == "TP_HIT":
        badge = "🟢 <b>نتيجة الإشارة: ربح — تم ضرب الهدف (TP)</b>"
    elif outcome == "SL_HIT":
        badge = "🔴 <b>نتيجة الإشارة: خسارة — تم ضرب الستوب (SL)</b>"
    else:
        badge = "⚪ <b>نتيجة الإشارة: إغلاق زمني (انتهت المدة)</b>"

    return (
        f"{badge}\n"
        f"━━━━━━━━━━━━━━━\n"
        f"📌 <b>الاتجاه:</b> {direction}\n"
        f"📍 <b>الدخول:</b> <code>{entry}</code>\n"
        f"🏁 <b>سعر الإغلاق/اللمس:</b> <code>{round(exit_price, 2)}</code>\n"
        f"📈 <b>الفرق التقريبي:</b> <code>{sign}{round(diff_points, 2)}</code>\n"
        f"⏳ <b>الشموع المنقضية:</b> {bars_held}/{max_hold}\n"
        f"🗓️ <code>{candle_ts}</code>"
    )


def monitor_active_trade(
    token: str,
    chat_id: str,
    state: dict[str, Any],
    df: pd.DataFrame,
) -> None:
    trade = state.get("active_trade")
    if not isinstance(trade, dict):
        return

    entry_candle_ts = str(trade.get("candle_time", ""))
    direction = str(trade.get("direction", "")).upper()
    entry = _safe_float(trade.get("entry"), -1.0)
    sl_price = _safe_float(trade.get("sl"), -1.0)
    tp_price = _safe_float(trade.get("tp"), -1.0)
    max_hold = _safe_int(trade.get("max_hold"))
    if max_hold is None or max_hold <= 0:
        max_hold = MAX_HOLD
    reply_to_id = _safe_int(trade.get("message_id"))

    if direction not in ("BUY", "SELL") or entry <= 0 or sl_price <= 0 or tp_price <= 0:
        print("[WARN] Invalid active_trade data; clearing state.")
        state["active_trade"] = None
        save_state(state)
        return

    subsequent_rows: list[tuple[str, float, float, float]] = []
    found_entry = False
    for ts_idx, row in df.iterrows():
        ts_str = ts_idx.to_pydatetime().strftime("%Y-%m-%d %H:%M UTC")
        if not found_entry:
            if ts_str == entry_candle_ts:
                found_entry = True
            continue
        subsequent_rows.append(
            (
                ts_str,
                _safe_float(row["High"]),
                _safe_float(row["Low"]),
                _safe_float(row["Close"]),
            )
        )

    if not found_entry:
        print(f"[WARN] Entry candle {entry_candle_ts} not in current window; keeping trade open.")
        return

    if not subsequent_rows:
        print("[INFO] Active trade waiting for new closed candles.")
        return

    bars_held = 0
    for ts_str, high_val, low_val, close_val in subsequent_rows:
        bars_held += 1
        outcome: str | None = None
        exit_price = close_val

        if direction == "BUY":
            hit_sl = low_val <= sl_price
            hit_tp = high_val >= tp_price
            if hit_sl and hit_tp:
                if abs(entry - sl_price) <= abs(tp_price - entry):
                    outcome, exit_price = "SL_HIT", sl_price
                else:
                    outcome, exit_price = "TP_HIT", tp_price
            elif hit_sl:
                outcome, exit_price = "SL_HIT", sl_price
            elif hit_tp:
                outcome, exit_price = "TP_HIT", tp_price
        else:
            hit_sl = high_val >= sl_price
            hit_tp = low_val <= tp_price
            if hit_sl and hit_tp:
                if abs(sl_price - entry) <= abs(entry - tp_price):
                    outcome, exit_price = "SL_HIT", sl_price
                else:
                    outcome, exit_price = "TP_HIT", tp_price
            elif hit_sl:
                outcome, exit_price = "SL_HIT", sl_price
            elif hit_tp:
                outcome, exit_price = "TP_HIT", tp_price

        if outcome is None and bars_held >= max_hold:
            outcome, exit_price = "TIME_EXIT", close_val

        if outcome is not None:
            reply_text = format_trade_update_reply(
                trade=trade,
                outcome=outcome,
                exit_price=exit_price,
                candle_ts=ts_str,
                bars_held=bars_held,
                max_hold=max_hold,
            )
            sent, _ = send_telegram_message(
                token=token,
                chat_id=chat_id,
                text=reply_text,
                reply_to_message_id=reply_to_id,
            )
            if not sent and reply_to_id is not None:
                print("[WARN] Reply failed; retrying as standalone message.")
                sent, _ = send_telegram_message(
                    token=token,
                    chat_id=chat_id,
                    text=reply_text,
                    reply_to_message_id=None,
                )
            if sent:
                state["active_trade"] = None
                save_state(state)
                print(f"[TRADE_CLOSED] outcome={outcome} bars_held={bars_held} candle={ts_str}")
            return

    print(f"[INFO] Active trade still open ({direction}, bars_held={bars_held}/{max_hold}).")


def evaluate_rank_9142(sym: str, df: pd.DataFrame) -> dict[str, Any]:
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

    monitor_active_trade(token, chat_id, state, df)

    if state.get("active_trade") is not None:
        print("[SKIP] An active trade is currently being monitored; skipping new signal.")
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

        msg = format_signal_card(res)
        sent, message_id = send_telegram_message(token, chat_id, msg)
        if sent:
            state["last_signal_key"] = signal_key
            state["active_trade"] = {
                "message_id": message_id,
                "direction": signal,
                "symbol": res["symbol"],
                "candle_time": res["candle_time"],
                "entry": res["price"],
                "sl": res["sl"],
                "tp": res["tp"],
                "max_hold": MAX_HOLD,
            }
            save_state(state)
    else:
        print("[INFO] No new EMA crossover signal on latest candle.")


if __name__ == "__main__":
    main()
