"""Password hashing with scrypt from the standard library (no extra dependency).

Stored format:  scrypt$N$r$p$salt_hex$hash_hex  (the cost settings travel with each hash, so
they can be raised later without breaking old hashes). A password is never logged, printed or
returned; every function here takes it as an argument and forgets it.
"""

from __future__ import annotations

import hashlib
import secrets

SCRYPT_N = 2**15  # CPU/memory cost (about 32 MiB, a few tenths of a second)
SCRYPT_R = 8
SCRYPT_P = 1
SALT_BYTES = 16
KEY_BYTES = 32
MAX_N = 2**20  # refuse absurd costs in a stored hash (a damaged or hostile value must not eat memory)
MAX_MEMORY = 1024 * 1024 * 1024
MIN_PASSWORD_CHARS = 12
MAX_PASSWORD_CHARS = 128


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=KEY_BYTES, maxmem=MAX_MEMORY
    )


def password_problem(password: str) -> str | None:
    """Why a NEW password is not acceptable, or None. The password itself is never in the text."""
    if len(password) < MIN_PASSWORD_CHARS:
        return f"The password must be at least {MIN_PASSWORD_CHARS} characters."
    if len(password) > MAX_PASSWORD_CHARS:
        return f"The password must be at most {MAX_PASSWORD_CHARS} characters."
    if len(set(password)) < 5:
        return "The password is too repetitive."
    return None


def hash_password(password: str, *, n: int = SCRYPT_N) -> str:
    """Hash a password with a fresh random salt."""
    salt = secrets.token_bytes(SALT_BYTES)
    digest = _scrypt(password, salt, n, SCRYPT_R, SCRYPT_P)
    return f"scrypt${n}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """True if the password matches the stored hash. A malformed hash gives False, never an error."""
    try:
        scheme, n_text, r_text, p_text, salt_hex, hash_hex = stored.split("$")
        n, r, p = int(n_text), int(r_text), int(p_text)
        salt, expected = bytes.fromhex(salt_hex), bytes.fromhex(hash_hex)
        if scheme != "scrypt" or not (2 <= n <= MAX_N) or n & (n - 1) or r < 1 or p < 1:
            return False
        actual = _scrypt(password, salt, n, r, p)
    except (ValueError, TypeError, MemoryError):
        return False
    return secrets.compare_digest(actual, expected)
