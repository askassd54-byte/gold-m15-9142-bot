with open("gold_m15_rank9142_bot.py", "w", encoding="utf-8") as f:
    code = '''import os
import time
import json
import math
import logging
import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import requests
from requests.adapters import HTTPAdapter
import numpy as np
import pandas as pd

# ==============================================================================
# Gold M15 Telegram Signal Bot | Strategy rank_idx 9142 (EMA 5 / 15, ATR 7)
# SL: 1.0 * ATR(7) | TP: 2.2 * ATR(7) | Max Hold: 10 candles (15M = 150 min)
# ==============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("gold_m15_9142")

# ------------------------------------------------------------------------------
# 1. Configuration (يمكن وضع القيم في متغيرات البيئة أو تعديلها مباشرة هنا)
# ------------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() or "PUT_TELEGRAM_BOT_TOKEN_HERE"
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "").strip() or "PUT_TELEGRAM_CHAT_ID_HERE"

_DEFAULT_TD_KEYS = [
    "3db4b82facc84c5a84dd9abc262a5acb",
    "5d43d790ef114a7994876c0829e9fe4a",
    "5c929836e14d412182bbc5fce8f61b70",
]
_env_td_keys = [k.strip() for k in os.environ.get("TWELVE_DATA_KEYS", "").split(",") if k.strip()]
TWELVE_DATA_KEYS = _env_td_keys if _env_td_keys else _DEFAULT_TD_KEYS

SYMBOL = "XAU/USD"
INTERVAL = "15min"
TF_SECONDS = 900
OUTPUTSIZE = 120
POLL_INTERVAL_SECONDS = 15
PRICE_DECIMALS = 2

# Strategy rank_idx 9142 parameters
EMA_FAST = 5
EMA_SLOW = 15
ATR_PERIOD = 7
SL_ATR_MULT = 1.0
TP_ATR_MULT = 2.2
MAX_HOLD_CANDLES = 10

# Optional trading hours filter (10:00 AM - 10:00 PM Gaza time, Mon-Fri)
ENFORCE_TRADING_HOURS = True
TRADING_START_HOUR = 10
TRADING_END_HOUR = 22

STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold_9142_state.json")

try:
    DISPLAY_TZ = ZoneInfo("Asia/Gaza")
except ZoneInfoNotFoundError:
    DISPLAY_TZ = datetime.timezone(datetime.timedelta(hours=2))


def safe_float(val, default=None):
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError, OverflowError):
        return default


def fmt_price(val):
    f = safe_float(val, None)
    return f"{f:.{PRICE_DECIMALS}f}" if f is not None else "N/A"


def check_trading_hours(now_dt=None):
    if not ENFORCE_TRADING_HOURS:
        return True, ""
    if now_dt is None:
        local_now = datetime.datetime.now(DISPLAY_TZ)
    else:
        local_now = now_dt.astimezone(DISPLAY_TZ) if now_dt.tzinfo else now_dt.replace(tzinfo=DISPLAY_TZ)

    if local_now.weekday() >= 5:
        return False, "السوق مغلق (عطلة نهاية الأسبوع)."
    if not (TRADING_START_HOUR <= local_now.hour < TRADING_END_HOUR):
        return False, f"خارج ساعات العمل المعتمدة (10:00 ص – 10:00 م بتوقيت غزة | الوقت الآن {local_now.strftime('%H:%M')})."
    return True, ""


def load_state():
    default_state = {
        "last_signal_candle_ts": 0,
        "open_trade": None,
        "stats": {
            "total_signals": 0,
            "tp_hits": 0,
            "sl_hits": 0,
            "timeout_closes": 0,
        },
    }
    if not os.path.isfile(STATE_FILE):
        return default_state
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            default_state["last_signal_candle_ts"] = int(data.get("last_signal_candle_ts", 0) or 0)
            default_state["open_trade"] = data.get("open_trade")
            if isinstance(data.get("stats"), dict):
                default_state["stats"].update(data["stats"])
    except Exception as exc:
        logger.warning("تعذر قراءة ملف الحالة، سيتم البدء بحالة نظيفة: %s", exc)
    return default_state


def save_state(state):
    tmp_path = STATE_FILE + ".tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, STATE_FILE)
    except Exception as exc:
        logger.warning("تعذر حفظ ملف الحالة: %s", exc)


class TwelveDataRotator:
    def __init__(self, keys):
        self.keys = [k.strip() for k in keys if k and k.strip()]
        self.index = 0
        self.cooldowns = {i: 0.0 for i in range(len(self.keys))}
        self.session = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        self.session.mount("https://", adapter)

    def fetch_m15_candles(self, symbol=SYMBOL, outputsize=OUTPUTSIZE):
        if not self.keys:
            raise RuntimeError("لا توجد مفاتيح Twelve Data مضافة.")

        now_mono = time.monotonic()
        last_err = "تعذر جلب شموع الذهب من Twelve Data."

        for _ in range(len(self.keys)):
            idx = self.index
            self.index = (self.index + 1) % len(self.keys)
            if now_mono < self.cooldowns.get(idx, 0.0):
                continue

            key = self.keys[idx]
            try:
                resp = self.session.get(
                    "https://api.twelvedata.com/time_series",
                    params={
                        "symbol": symbol,
                        "interval": INTERVAL,
                        "outputsize": outputsize,
                        "timezone": "UTC",
                    },
                    headers={"Authorization": "apikey " + key},
                    timeout=(5, 10),
                )
            except requests.RequestException as exc:
                last_err = f"خطأ في الاتصال بالمزود (مفتاح #{idx + 1}): {exc}"
                logger.warning(last_err)
                continue

            if resp.status_code == 429:
                self.cooldowns[idx] = time.monotonic() + 65.0
                last_err = f"تم الوصول لحد الطلبات على المفتاح #{idx + 1} (HTTP 429)."
                logger.warning(last_err)
                continue

            if resp.status_code in (401, 403):
                self.cooldowns[idx] = time.monotonic() + 300.0
                last_err = f"رفض صلاحية المفتاح #{idx + 1} (HTTP {resp.status_code})."
                logger.warning(last_err)
                continue

            if resp.status_code != 200:
                last_err = f"استجابة غير متوقعة من المزود (HTTP {resp.status_code})."
                logger.warning(last_err)
                continue

            try:
                payload = resp.json()
            except ValueError:
                last_err = "رد المزود ليس بصيغة JSON صحيحة."
                continue

            if not isinstance(payload, dict) or str(payload.get("status", "")).lower() == "error":
                msg = payload.get("message", "خطأ من المزود") if isinstance(payload, dict) else "رد غير صالح"
                if "limit" in str(msg).lower() or "credit" in str(msg).lower():
                    self.cooldowns[idx] = time.monotonic() + 65.0
                last_err = f"تنبيه من المزود (مفتاح #{idx + 1}): {msg}"
                logger.warning(last_err)
                continue

            values = payload.get("values")
            if not isinstance(values, list) or len(values) < 30:
                last_err = "عدد الشموع المستلمة غير كافٍ."
                continue

            df = self._parse_df(values)
            if df is None or len(df) < 25:
                last_err = "تعذر تحليل بيانات الشموع بشكل سليم."
                continue

            return df

        raise RuntimeError(last_err)

    @staticmethod
    def _parse_df(values):
        rows = [r for r in values if isinstance(r, dict)]
        df = pd.DataFrame(rows)
        req_cols = {"datetime", "open", "high", "low", "close"}
        if not req_cols.issubset(df.columns):
            return None

        for c in ("open", "high", "low", "close"):
            df[c] = pd.to_numeric(df[c], errors="coerce")

        df["dt_utc"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
        df = df.dropna(subset=["open", "high", "low", "close", "dt_utc"]).copy()
        if df.empty:
            return None

        df["open_ts"] = (df["dt_utc"].astype("int64") // 10**9).astype(int)
        df = df.sort_values("open_ts").drop_duplicates(subset=["open_ts"], keep="last").reset_index(drop=True)

        # استبعاد الشمعة الحالية غير المغلقة
        now_ts = int(time.time())
        latest_closed_open_ts = ((now_ts // TF_SECONDS) - 1) * TF_SECONDS
        closed_df = df[df["open_ts"] <= latest_closed_open_ts].copy().reset_index(drop=True)
        return closed_df


def compute_indicators(df):
    out = df.copy()
    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)

    out["ema_fast"] = close.ewm(span=EMA_FAST, min_periods=EMA_FAST, adjust=False).mean()
    out["ema_slow"] = close.ewm(span=EMA_SLOW, min_periods=EMA_SLOW, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    out["atr"] = tr.ewm(alpha=1.0 / ATR_PERIOD, min_periods=ATR_PERIOD, adjust=False).mean()
    return out


def evaluate_rank_9142_signal(df):
    """
    تقييم استراتيجية rank_idx 9142 على آخر شمعة M15 مغلقة:
    - تقاطع EMA(5) فوق EMA(15) مع إغلاق الشمعة فوق EMA(15) => BUY (CALL)
    - تقاطع EMA(5) تحت EMA(15) مع إغلاق الشمعة تحت EMA(15) => SELL (PUT)
    - SL = 1.0 * ATR(7) | TP = 2.2 * ATR(7) | max_hold = 10 شموع
    """
    if len(df) < 3:
        return None

    prev = df.iloc[-2]
    curr = df.iloc[-1]

    ef_prev = safe_float(prev.get("ema_fast"))
    es_prev = safe_float(prev.get("ema_slow"))
    ef_curr = safe_float(curr.get("ema_fast"))
    es_curr = safe_float(curr.get("ema_slow"))
    atr_curr = safe_float(curr.get("atr"))
    close_curr = safe_float(curr.get("close"))

    if None in (ef_prev, es_prev, ef_curr, es_curr, atr_curr, close_curr) or atr_curr <= 0:
        return None

    sl_dist = SL_ATR_MULT * atr_curr
    tp_dist = TP_ATR_MULT * atr_curr

    # إشارة شراء عند اختراق/تقاطع EMA(5) صعوداً فوق EMA(15)
    bullish_cross = (ef_prev <= es_prev) and (ef_curr > es_curr) and (close_curr > es_curr)
    # إشارة بيع عند اختراق/تقاطع EMA(5) هبوطاً تحت EMA(15)
    bearish_cross = (ef_prev >= es_prev) and (ef_curr < es_curr) and (close_curr < es_curr)

    if bullish_cross:
        entry = close_curr
        sl = entry - sl_dist
        tp = entry + tp_dist
        return {
            "side": "BUY",
            "candle_ts": int(curr["open_ts"]),
            "candle_dt_utc": str(curr["dt_utc"]),
            "entry": round(entry, PRICE_DECIMALS),
            "sl": round(sl, PRICE_DECIMALS),
            "tp": round(tp, PRICE_DECIMALS),
            "atr": round(atr_curr, PRICE_DECIMALS),
            "ema_fast": round(ef_curr, PRICE_DECIMALS),
            "ema_slow": round(es_curr, PRICE_DECIMALS),
            "max_hold": MAX_HOLD_CANDLES,
            "held_candles": 0,
        }

    if bearish_cross:
        entry = close_curr
        sl = entry + sl_dist
        tp = entry - tp_dist
        return {
            "side": "SELL",
            "candle_ts": int(curr["open_ts"]),
            "candle_dt_utc": str(curr["dt_utc"]),
            "entry": round(entry, PRICE_DECIMALS),
            "sl": round(sl, PRICE_DECIMALS),
            "tp": round(tp, PRICE_DECIMALS),
            "atr": round(atr_curr, PRICE_DECIMALS),
            "ema_fast": round(ef_curr, PRICE_DECIMALS),
            "ema_slow": round(es_curr, PRICE_DECIMALS),
            "max_hold": MAX_HOLD_CANDLES,
            "held_candles": 0,
        }

    return None


def update_open_trade_tracking(state, df, telegram_sender):
    """متابعة الصفقة الافتراضية المفتوحة على الديمو (SL / TP / max_hold = 10)."""
    trade = state.get("open_trade")
    if not isinstance(trade, dict) or df.empty:
        return

    last_tracked_ts = int(trade.get("last_processed_candle_ts", trade.get("candle_ts", 0)))
    new_candles = df[df["open_ts"] > last_tracked_ts].sort_values("open_ts")

    for _, row in new_candles.iterrows():
        c_ts = int(row["open_ts"])
        high_p = safe_float(row["high"])
        low_p = safe_float(row["low"])
        close_p = safe_float(row["close"])
        if None in (high_p, low_p, close_p):
            continue

        side = trade["side"]
        sl = safe_float(trade["sl"])
        tp = safe_float(trade["tp"])
        entry = safe_float(trade["entry"])
        held = int(trade.get("held_candles", 0)) + 1
        trade["held_candles"] = held
        trade["last_processed_candle_ts"] = c_ts

        outcome = None
        exit_price = close_p

        if side == "BUY":
            if low_p <= sl:
                outcome = "SL"
                exit_price = sl
            elif high_p >= tp:
                outcome = "TP"
                exit_price = tp
        elif side == "SELL":
            if high_p >= sl:
                outcome = "SL"
                exit_price = sl
            elif low_p <= tp:
                outcome = "TP"
                exit_price = tp

        if outcome is None and held >= MAX_HOLD_CANDLES:
            outcome = "TIMEOUT (10 شموع)"
            exit_price = close_p

        if outcome is not None:
            pts = (exit_price - entry) if side == "BUY" else (entry - exit_price)
            if outcome == "TP":
                state["stats"]["tp_hits"] += 1
                icon = "✅"
            elif outcome == "SL":
                state["stats"]["sl_hits"] += 1
                icon = "❌"
            else:
                state["stats"]["timeout_closes"] += 1
                icon = "⏱️"

            msg = (
                f"{icon} <b>إغلاق صفقة تجريبية — {SYMBOL} (M15 | 9142)</b>\\n"
                f"• الاتجاه: <b>{side}</b>\\n"
                f"• النتيجة: <b>{outcome}</b>\\n"
                f"• الدخول: <code>{fmt_price(entry)}</code> | الخروج: <code>{fmt_price(exit_price)}</code>\\n"
                f"• فارق السعر: <code>{pts:+.{PRICE_DECIMALS}f}</code>\\n"
                f"• مدة الاحتفاظ: <b>{held}</b> / {MAX_HOLD_CANDLES} شموع"
            )
            telegram_sender(msg)
            state["open_trade"] = None
            save_state(state)
            return

    save_state(state)


class TelegramNotifier:
    def __init__(self, token, chat_id):
        self.token = (token or "").strip()
        self.chat_id = (chat_id or "").strip()
        self.enabled = (
            bool(self.token)
            and bool(self.chat_id)
            and "PUT_TELEGRAM_BOT_TOKEN_HERE" not in self.token
            and "PUT_TELEGRAM_CHAT_ID_HERE" not in self.chat_id
        )

    def send(self, text):
        logger.info("رسالة تنبيه:\\n%s", text.replace("<b>", "").replace("</b>", "").replace("<code>", "").replace("</code>", ""))
        if not self.enabled:
            logger.warning("تنبيه تيليغرام غير مفعّل بعد: ضع TELEGRAM_BOT_TOKEN و TELEGRAM_CHAT_ID.")
            return False
        try:
            url = f"https://api.telegram.org/bot{self.token}/sendMessage"
            resp = requests.post(
                url,
                json={
                    "chat_id": self.chat_id,
                    "text": text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
                timeout=10,
            )
            if resp.status_code == 200:
                return True
            logger.warning("فشل إرسال رسالة تيليغرام (HTTP %s): %s", resp.status_code, resp.text[:200])
            return False
        except requests.RequestException as exc:
            logger.warning("خطأ أثناء إرسال تنبيه تيليغرام: %s", exc)
            return False


def format_signal_message(sig):
    gaza_time = datetime.datetime.now(DISPLAY_TZ).strftime("%Y-%m-%d %H:%M")
    side_ar = "شراء (CALL)" if sig["side"] == "BUY" else "بيع (PUT)"
    arrow = "🟢" if sig["side"] == "BUY" else "🔴"
    return (
        f"{arrow} <b>إشارة ذهب M15 — استراتيجية rank_idx 9142</b>\\n"
        f"• الزوج: <b>{SYMBOL}</b> | الفريم: <b>15M</b>\\n"
        f"• الاتجاه: <b>{side_ar}</b>\\n"
        f"• سعر الدخول: <code>{fmt_price(sig['entry'])}</code>\\n"
        f"• وقف الخسارة (SL 1.0 ATR): <code>{fmt_price(sig['sl'])}</code>\\n"
        f"• الهدف (TP 2.2 ATR): <code>{fmt_price(sig['tp'])}</code>\\n"
        f"• المؤشرات: EMA(5)=<code>{fmt_price(sig['ema_fast'])}</code> | EMA(15)=<code>{fmt_price(sig['ema_slow'])}</code> | ATR(7)=<code>{fmt_price(sig['atr'])}</code>\\n"
        f"• حد الاحتفاظ الأقصى: <b>{sig['max_hold']} شموع</b> (150 دقيقة)\\n"
        f"• توقيت غزة: <code>{gaza_time}</code>"
    )


def run_bot():
    logger.info("تشغيل بوت الذهب M15 (rank_idx 9142 | EMA 5/15 | ATR 7 | SL 1.0 | TP 2.2 | Hold 10)...")
    state = load_state()
    rotator = TwelveDataRotator(TWELVE_DATA_KEYS)
    notifier = TelegramNotifier(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)

    while True:
        try:
            in_hours, reason = check_trading_hours()
            if not in_hours:
                logger.info("بانتظار ساعات العمل: %s", reason)
                time.sleep(POLL_INTERVAL_SECONDS)
                continue

            raw_df = rotator.fetch_m15_candles(symbol=SYMBOL, outputsize=OUTPUTSIZE)
            df = compute_indicators(raw_df)

            update_open_trade_tracking(state, df, notifier.send)

            sig = evaluate_rank_9142_signal(df)
            if sig is not None:
                c_ts = int(sig["candle_ts"])
                if c_ts > int(state.get("last_signal_candle_ts", 0)):
                    state["last_signal_candle_ts"] = c_ts
                    state["stats"]["total_signals"] = int(state["stats"].get("total_signals", 0)) + 1
                    if state.get("open_trade") is None:
                        state["open_trade"] = {
                            **sig,
                            "last_processed_candle_ts": c_ts,
                        }
                    save_state(state)
                    notifier.send(format_signal_message(sig))

        except Exception as exc:
            logger.error("خطأ غير متوقع في دورة المراقبة: %s", exc)

        time.sleep(POLL_INTERVAL_SECONDS)


if __name__ == "__main__":
    run_bot()
'''
    f.write(code)

