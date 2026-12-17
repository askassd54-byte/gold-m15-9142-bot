import json
import os
from datetime import datetime, timezone
from pathlib import Path
import requests

STATE_FILE = Path("state_gold_m15_rank9142.json")


def get_env_config() -> tuple[str, str]:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise ValueError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variables.")
    return token, chat_id


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Could not read state file: {exc}")
    return {"last_signal_candle": None, "last_signal_side": None}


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


def evaluate_strategy_rank_9142() -> dict:
    """
    ضع هنا منطق جلب بيانات XAU/USD على فريم 15 دقيقة وشروط rank_idx 9142.
    أعد قاموساً يحتوي على:
      - candle_time: نص يمثل وقت الشمعة المفحوصة
      - price: السعر الحالي أو سعر الإغلاق (إن توفر)
      - signal: "BUY" أو "SELL" أو None
      - reason: سبب النتيجة أو ملخص الشروط
    """
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return {
        "candle_time": now_utc,
        "price": None,
        "signal": None,
        "reason": "Strategy conditions not matched yet",
    }


def main() -> None:
    token, chat_id = get_env_config()
    state = load_state()
    result = evaluate_strategy_rank_9142()

    candle_time = result.get("candle_time")
    price = result.get("price")
    signal = result.get("signal")
    reason = result.get("reason", "")

    print(
        f"[CHECK] Asset=XAU/USD | TF=M15 | Strategy=rank_idx_9142 | "
        f"Candle={candle_time} | Price={price} | Signal={signal} | Note={reason}"
    )

    if signal in ("BUY", "SELL"):
        signal_key = f"{candle_time}_{signal}"
        if state.get("last_signal_candle") == signal_key:
            print(f"[SKIP] Duplicate signal already sent for {signal_key}.")
            return

        message = (
            f"<b>Gold XAU/USD M15 — Rank 9142</b>\n"
            f"<b>Signal:</b> {signal}\n"
            f"<b>Candle:</b> {candle_time}\n"
            f"<b>Price:</b> {price if price is not None else 'N/A'}"
        )
        if send_telegram_message(token, chat_id, message):
            state["last_signal_candle"] = signal_key
            state["last_signal_side"] = signal
            save_state(state)
    else:
        print("[INFO] No valid signal on this run; no Telegram message sent.")


if __name__ == "__main__":
    main()
