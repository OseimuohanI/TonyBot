"""Zero-dependency Telegram alert helper for Phase 4 Demo/Live monitoring."""

from __future__ import annotations

import json
import logging
import os
from urllib.request import Request, urlopen

log = logging.getLogger(__name__)


class TelegramNotifier:
    """Sends concise trade & safety alerts if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set."""

    def __init__(self) -> None:
        self.token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        self.chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        self.enabled = bool(self.token and self.chat_id)

    def send(self, text: str) -> bool:
        if not self.enabled:
            return False
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        payload = json.dumps({"chat_id": self.chat_id, "text": text, "parse_mode": "Markdown"}).encode("utf-8")
        req = Request(url, data=payload, method="POST", headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=10) as resp:
                return resp.status == 200
        except Exception as exc:
            log.warning("Telegram alert failed: %s", exc)
            return False
