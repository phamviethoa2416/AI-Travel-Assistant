from __future__ import annotations

import hashlib
import secrets
from functools import lru_cache

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

MIN_PASSWORD_LENGTH = 12

_hasher = PasswordHasher()


@lru_cache(maxsize=1)
def _get_dummy_hash() -> str:
    return _hasher.hash("dummy-password-for-timing-protection")


def hash_password(password: str, *, enforce_min_length: bool = True) -> str:
    if enforce_min_length and len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters")
    return _hasher.hash(password)


def verify_password(hashed_password: str | None, password: str) -> bool:
    target_hash = hashed_password or _get_dummy_hash()
    try:
        matched = _hasher.verify(target_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False
    return bool(matched and hashed_password is not None)


def needs_rehash(hashed_password: str) -> bool:
    return _hasher.check_needs_rehash(hashed_password)


def new_session_token() -> str:
    return secrets.token_urlsafe(32)


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
