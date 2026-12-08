"""
Local secret storage helper for optional AI provider API keys.
Uses Windows DPAPI (CryptProtectData) on Windows and user-bound obfuscated
storage (0o600 permissions) on POSIX so API keys are never left as raw
plaintext inside .cache/gui_config.json.
"""

import base64
import ctypes
import ctypes.wintypes
import getpass
import hashlib
import os
import platform
from pathlib import Path


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _local_key_stream(length: int) -> bytes:
    try:
        user = getpass.getuser()
    except Exception:
        user = os.environ.get("USERNAME") or os.environ.get("USER") or "local"
    seed = f"HandwritingAutomator:v2.4:{platform.node()}:{user}".encode("utf-8", errors="replace")
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(hashlib.sha256(seed + f":{counter}".encode("ascii")).digest())
        counter += 1
    return bytes(out[:length])


def _obfuscate_fallback(raw: bytes) -> str:
    mask = _local_key_stream(len(raw))
    xored = bytes(a ^ b for a, b in zip(raw, mask))
    return "obf1:" + base64.urlsafe_b64encode(xored).decode("ascii")


def _deobfuscate_fallback(token: str) -> str:
    payload = base64.urlsafe_b64decode(token[5:].encode("ascii"))
    mask = _local_key_stream(len(payload))
    raw = bytes(a ^ b for a, b in zip(payload, mask))
    return raw.decode("utf-8", errors="replace")


def protect_secret(plaintext: str) -> str:
    """Protects a secret string for local at-rest storage."""
    if not plaintext:
        return ""
    raw = plaintext.encode("utf-8")
    if os.name == "nt":
        try:
            crypt32 = ctypes.windll.crypt32
            kernel32 = ctypes.windll.kernel32
            buf = ctypes.create_string_buffer(raw, len(raw))
            blob_in = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
            blob_out = _DATA_BLOB()
            # CRYPTPROTECT_UI_FORBIDDEN = 0x1
            if crypt32.CryptProtectData(
                ctypes.byref(blob_in),
                None,
                None,
                None,
                None,
                0x1,
                ctypes.byref(blob_out),
            ):
                try:
                    enc = ctypes.string_at(blob_out.pbData, blob_out.cbData)
                    return "dpapi:" + base64.b64encode(enc).decode("ascii")
                finally:
                    kernel32.LocalFree(blob_out.pbData)
        except Exception:
            pass
    return _obfuscate_fallback(raw)


def unprotect_secret(token: str) -> str:
    """Decodes a token produced by protect_secret() (with legacy plaintext fallback)."""
    if not token:
        return ""
    s = token.strip()
    if s.startswith("dpapi:") and os.name == "nt":
        try:
            enc = base64.b64decode(s[6:].encode("ascii"))
            crypt32 = ctypes.windll.crypt32
            kernel32 = ctypes.windll.kernel32
            buf = ctypes.create_string_buffer(enc, len(enc))
            blob_in = _DATA_BLOB(len(enc), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
            blob_out = _DATA_BLOB()
            if crypt32.CryptUnprotectData(
                ctypes.byref(blob_in),
                None,
                None,
                None,
                None,
                0x1,
                ctypes.byref(blob_out),
            ):
                try:
                    dec = ctypes.string_at(blob_out.pbData, blob_out.cbData)
                    return dec.decode("utf-8", errors="replace")
                finally:
                    kernel32.LocalFree(blob_out.pbData)
            return ""
        except Exception:
            return ""
    if s.startswith("obf1:"):
        try:
            return _deobfuscate_fallback(s)
        except Exception:
            return ""
    if s.startswith("dpapi:"):
        return ""
    return s


def secret_file_path(cache_dir: Path) -> Path:
    return Path(cache_dir) / ".api_secret"


def save_api_key(cache_dir: Path, api_key: str) -> None:
    """Stores or clears the protected API key in <cache_dir>/.api_secret."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    sec_p = secret_file_path(cache_dir)
    clean = (api_key or "").strip()
    if not clean:
        sec_p.unlink(missing_ok=True)
        return
    token = protect_secret(clean)
    sec_p.write_text(token, encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(sec_p, 0o600)
        except Exception:
            pass


def load_api_key(cache_dir: Path, fallback_plain: str = "") -> str:
    """Loads the protected API key, migrating any legacy plaintext key transparently."""
    cache_dir = Path(cache_dir)
    sec_p = secret_file_path(cache_dir)
    if sec_p.exists():
        try:
            val = unprotect_secret(sec_p.read_text(encoding="utf-8"))
            if val:
                return val
        except Exception:
            pass
    if fallback_plain and fallback_plain.strip():
        clean = unprotect_secret(fallback_plain.strip())
        if clean:
            try:
                save_api_key(cache_dir, clean)
            except Exception:
                pass
            return clean
    return ""
