from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d *= 2
            if d > 9:
                d -= 9
        total += d
        alt = not alt
    return total % 10 == 0


_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")

_WHOLE_SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "api_key": re.compile(
        r"\b(?:"
        r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}"
        r"|AIza[0-9A-Za-z_\-]{35}"
        r"|AKIA[0-9A-Z]{16}"
        r"|gh[pousr]_[A-Za-z0-9]{30,}"
        r")\b"
    ),
    "jwt": re.compile(
        r"\beyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b"
    ),
    "private_key": re.compile(
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
    ),
    "cvv": re.compile(r"(?i)\b(?:cvv|cvc)\s*[:\-]?\s*\d{3,4}\b"),
}

_CONTEXT_SECRET_PATTERNS: dict[str, re.Pattern[str]] = {
    "passport": re.compile(
        r"(?i)((?:hộ\s*chiếu|passport)[^\n]{0,40}?)(\b[A-Z]{1,2}\d{7,8}\b)"
    ),
    "national_id": re.compile(
        r"(?i)((?:cccd|căn\s*cước|cmnd|chứng\s*minh)[^\n]{0,40}?)((?<!\d)(?:\d{12}|\d{9})(?!\d))"
    ),
}

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")

_PHONE_VN = re.compile(
    r"(?<!\d)(?:\+84|84|0)[\s.\-]?(?:3|5|7|8|9)\d(?:[\s.\-]?\d){7}(?!\d)"
)

_GPS = re.compile(r"(-?\d{1,2}\.\d{4,})\s*,\s*(-?\d{1,3}\.\d{4,})")


@dataclass
class ScanResult:
    text: str
    secrets: Counter[str] = field(default_factory=Counter)
    personal: Counter[str] = field(default_factory=Counter)
    coarsened: int = 0

    @property
    def has_secret(self) -> bool:
        return bool(self.secrets)


def _sub(
        pattern: re.Pattern[str],
        repl: Callable[[re.Match[str]], str],
        text: str,
) -> tuple[str, int]:
    count = 0

    def _r(m: re.Match[str]) -> str:
        nonlocal count
        out = repl(m)
        if out != m.group(0):
            count += 1
        return out

    return pattern.sub(_r, text), count


def scan(text: str, *, redact_private: bool) -> ScanResult:
    result = ScanResult(text=text)
    t = text

    def card_repl(m: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", m.group(0))
        return "[REDACTED:card]" if 13 <= len(digits) <= 19 and _luhn(digits) else m.group(0)

    t, n = _sub(_CARD, card_repl, t)
    if n:
        result.secrets["card_number"] += n

    for kind, pattern in _WHOLE_SECRET_PATTERNS.items():
        t, n = _sub(pattern, lambda _m, k=kind: f"[REDACTED:{k}]", t)
        if n:
            result.secrets[kind] += n

    for kind, pattern in _CONTEXT_SECRET_PATTERNS.items():
        t, n = _sub(pattern, lambda m, k=kind: m.group(1) + f"[REDACTED:{k}]", t)
        if n:
            result.secrets[kind] += n

    def gps_repl(m: re.Match[str]) -> str:
        lat, lon = float(m.group(1)), float(m.group(2))
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return m.group(0)
        return f"{lat:.2f}, {lon:.2f}"

    t, result.coarsened = _sub(_GPS, gps_repl, t)

    if redact_private:
        t, n = _sub(_EMAIL, lambda _m: "[REDACTED:email]", t)
        if n:
            result.personal["email"] += n
        t, n = _sub(_PHONE_VN, lambda _m: "[REDACTED:phone]", t)
        if n:
            result.personal["phone"] += n

    result.text = t
    return result
