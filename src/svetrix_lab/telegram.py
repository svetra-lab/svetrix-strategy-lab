"""Send one plain-text message to one Telegram chat. Send only: nothing is ever read.

The bot token and chat id are two files in a folder outside every repository
(``telegram-bot-token`` and ``telegram-chat-id``). The token is part of the request address, so no
error raised here ever includes the address or the underlying exception text.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from svetrix_core.common.errors import SvetrixError

MAX_LENGTH = 4096
_TOKEN = re.compile(r"\d+:[A-Za-z0-9_-]{30,}")
_CHAT = re.compile(r"-?\d+")


class TelegramError(SvetrixError):
    """The message could not be sent."""


@dataclass(frozen=True)
class Config:
    token: str = field(repr=False)
    chat_id: str = field(repr=False)


def load_config(folder: str | Path) -> Config:
    base = Path(folder).expanduser()
    values = []
    for name, pattern in (("telegram-bot-token", _TOKEN), ("telegram-chat-id", _CHAT)):
        try:
            value = (base / name).read_text(encoding="utf-8").strip()
        except OSError:
            raise TelegramError(f"cannot read {base / name}") from None
        if not pattern.fullmatch(value):
            raise TelegramError(f"{base / name} does not look right")
        values.append(value)
    return Config(*values)


Post = Callable[[str, bytes], bytes]


def _post(url: str, body: bytes) -> bytes:
    with urllib.request.urlopen(url, data=body, timeout=20) as reply:  # noqa: S310 - fixed https
        return reply.read()


def send(config: Config, text: str, post: Post = _post) -> None:
    url = f"https://api.telegram.org/bot{config.token}/sendMessage"
    body = urllib.parse.urlencode({"chat_id": config.chat_id, "text": text[:MAX_LENGTH]})
    try:
        ok = json.loads(post(url, body.encode("utf-8"))).get("ok")
    except urllib.error.HTTPError as exc:
        raise TelegramError(f"Telegram refused the message: HTTP {exc.code}") from None
    except Exception as exc:  # noqa: BLE001 - the text could contain the token
        raise TelegramError(f"could not reach Telegram: {type(exc).__name__}") from None
    if ok is not True:
        raise TelegramError("Telegram did not accept the message")
