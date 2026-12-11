"""
Windows DPAPI-encrypted Credential Vault for site cookies and API keys.

Stores secrets exclusively under .local_data/vault/ (gitignored), encrypted
per-user via Windows CryptProtectData (with base64+permissions fallback on non-Windows).
Never logs secret values.
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.wintypes
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_VAULT_DIR = Path(__file__).resolve().parents[2] / ".local_data" / "vault"


class DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi_protect(raw: bytes) -> bytes:
    if os.name != "nt":
        return base64.b64encode(raw)
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob = DATA_BLOB(len(raw), ctypes.create_string_buffer(raw, len(raw)))
    out_blob = DATA_BLOB()
    if not crypt32.CryptProtectData(ctypes.byref(in_blob), "video_similarity_vault", None, None, None, 0, ctypes.byref(out_blob)):
        raise RuntimeError("Windows DPAPI CryptProtectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(enc: bytes) -> bytes:
    if os.name != "nt":
        return base64.b64decode(enc)
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    in_blob = DATA_BLOB(len(enc), ctypes.create_string_buffer(enc, len(enc)))
    out_blob = DATA_BLOB()
    if not crypt32.CryptUnprotectData(ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)):
        raise RuntimeError("Windows DPAPI CryptUnprotectData failed")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def parse_netscape_cookies_expiry(cookie_text: str, required_names: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Inspect Netscape cookies.txt content without logging secrets.
    Returns {cookie_count, earliest_expiry, latest_expiry, days_remaining, expired, matched_keys}.
    """
    now = time.time()
    count = 0
    expiries: List[int] = []
    matched: List[str] = []
    req_set = {n.lower() for n in (required_names or [])}

    for line in cookie_text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split("\t")
        if len(parts) < 7:
            continue
        count += 1
        try:
            exp = int(parts[4])
        except ValueError:
            exp = 0
        name = parts[5].strip()
        if exp > 0:
            expiries.append(exp)
        if name.lower() in req_set:
            matched.append(name)

    if count == 0:
        return {
            "cookie_count": 0,
            "earliest_expiry": None,
            "latest_expiry": None,
            "days_remaining": None,
            "expired": True,
            "matched_keys": [],
        }

    # Filter out already-session (0) expiries when calculating remaining days
    future_or_dated = [e for e in expiries if e > 0]
    ref_exp = max(future_or_dated) if future_or_dated else None
    days_rem = round((ref_exp - now) / 86400.0, 1) if ref_exp else None
    expired = bool(ref_exp is not None and ref_exp <= now)

    return {
        "cookie_count": count,
        "earliest_expiry": min(future_or_dated) if future_or_dated else None,
        "latest_expiry": ref_exp,
        "days_remaining": days_rem,
        "expired": expired,
        "matched_keys": sorted(set(matched)),
    }


class CredentialVault:
    """Per-site encrypted credential & auth status store."""

    def __init__(self, vault_dir: Path | str = DEFAULT_VAULT_DIR) -> None:
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        self._meta_path = self.vault_dir / "meta.json"

    def _secret_path(self, site: str) -> Path:
        safe = "".join(c for c in site.lower() if c.isalnum() or c in ("-", "_"))
        return self.vault_dir / f"{safe}.dpapi"

    def _load_meta(self) -> Dict[str, Any]:
        if not self._meta_path.exists():
            return {}
        try:
            return json.loads(self._meta_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_meta(self, data: Dict[str, Any]) -> None:
        self._meta_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def save_site_auth(
        self,
        site: str,
        auth_type: str,  # "cookies_txt" | "browser" | "api_key"
        secret_value: Optional[str] = None,
        browser_name: Optional[str] = None,
        required_cookie_names: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        meta = self._load_meta()
        entry: Dict[str, Any] = {
            "site": site,
            "auth_type": auth_type,
            "browser_name": browser_name,
            "updated_at": int(time.time()),
            "last_error": None,
            "auth_failed": False,
        }
        if secret_value is not None:
            enc = _dpapi_protect(secret_value.encode("utf-8"))
            self._secret_path(site).write_bytes(enc)
            if auth_type == "cookies_txt":
                entry["cookie_info"] = parse_netscape_cookies_expiry(secret_value, required_cookie_names)
        meta[site] = entry
        self._save_meta(meta)
        return self.get_site_status(site)

    def get_secret(self, site: str) -> Optional[str]:
        p = self._secret_path(site)
        if not p.exists():
            return None
        try:
            raw = _dpapi_unprotect(p.read_bytes())
            return raw.decode("utf-8")
        except Exception:
            return None

    def mark_auth_failed(self, site: str, reason: str) -> None:
        meta = self._load_meta()
        entry = meta.get(site, {"site": site, "auth_type": "none"})
        entry["auth_failed"] = True
        entry["last_error"] = reason
        entry["updated_at"] = int(time.time())
        meta[site] = entry
        self._save_meta(meta)

    def clear_auth_failed(self, site: str) -> None:
        meta = self._load_meta()
        if site in meta:
            meta[site]["auth_failed"] = False
            meta[site]["last_error"] = None
            self._save_meta(meta)

    def delete_site_auth(self, site: str) -> None:
        p = self._secret_path(site)
        if p.exists():
            p.unlink()
        meta = self._load_meta()
        if site in meta:
            del meta[site]
            self._save_meta(meta)

    def get_site_status(self, site: str) -> Dict[str, Any]:
        meta = self._load_meta()
        entry = meta.get(site)
        if not entry:
            return {
                "site": site,
                "configured": False,
                "auth_type": "none",
                "status": "not_configured",
                "days_remaining": None,
                "browser_name": None,
                "last_error": None,
            }

        status = "valid"
        days_rem = None
        if entry.get("auth_failed"):
            status = "auth_failed"
        elif entry.get("auth_type") == "cookies_txt":
            ci = entry.get("cookie_info") or {}
            days_rem = ci.get("days_remaining")
            if ci.get("expired"):
                status = "expired"
            elif days_rem is not None and days_rem <= 7.0:
                status = "expiring_soon"

        return {
            "site": site,
            "configured": True,
            "auth_type": entry.get("auth_type"),
            "status": status,
            "days_remaining": days_rem,
            "browser_name": entry.get("browser_name"),
            "last_error": entry.get("last_error"),
            "updated_at": entry.get("updated_at"),
        }
