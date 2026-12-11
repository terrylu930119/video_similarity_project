"""Unit tests for Windows DPAPI CredentialVault and cookie expiry parsing."""

from __future__ import annotations

import time
from pathlib import Path

from backend.services.credential_vault import CredentialVault, parse_netscape_cookies_expiry


def _make_netscape_cookie(name: str, value: str, expiry_ts: int) -> str:
    return (
        "# Netscape HTTP Cookie File\n"
        f".youtube.com\tTRUE\t/\tTRUE\t{expiry_ts}\t{name}\t{value}\n"
    )


def test_parse_cookie_valid_and_expired():
    future = int(time.time()) + 86400 * 30
    res_valid = parse_netscape_cookies_expiry(_make_netscape_cookie("SID", "secret123", future), ["SID"])
    assert res_valid["cookie_count"] == 1
    assert res_valid["expired"] is False
    assert res_valid["days_remaining"] >= 29.0
    assert res_valid["matched_keys"] == ["SID"]

    past = int(time.time()) - 86400 * 2
    res_exp = parse_netscape_cookies_expiry(_make_netscape_cookie("SID", "secret123", past), ["SID"])
    assert res_exp["expired"] is True
    assert res_exp["days_remaining"] < 0


def test_vault_dpapi_roundtrip_and_status(tmp_path: Path):
    vault = CredentialVault(vault_dir=tmp_path)
    assert vault.get_site_status("youtube")["status"] == "not_configured"

    future = int(time.time()) + 86400 * 20
    cookie_txt = _make_netscape_cookie("SAPISID", "super_secret_token_value", future)
    st = vault.save_site_auth(
        "youtube",
        auth_type="cookies_txt",
        secret_value=cookie_txt,
        required_cookie_names=["SAPISID"],
    )
    assert st["configured"] is True
    assert st["status"] == "valid"
    assert vault.get_secret("youtube") == cookie_txt

    # Encrypted file on disk must NOT contain plaintext secret
    enc_bytes = (tmp_path / "youtube.dpapi").read_bytes()
    assert b"super_secret_token_value" not in enc_bytes

    # Expiring soon (< 7 days)
    soon = int(time.time()) + 86400 * 3
    vault.save_site_auth("bilibili", auth_type="cookies_txt", secret_value=_make_netscape_cookie("SESSDATA", "bili_tok", soon))
    assert vault.get_site_status("bilibili")["status"] == "expiring_soon"

    # Auth failure tracking & deletion
    vault.mark_auth_failed("youtube", "HTTP 401")
    assert vault.get_site_status("youtube")["status"] == "auth_failed"
    vault.clear_auth_failed("youtube")
    assert vault.get_site_status("youtube")["status"] == "valid"

    vault.delete_site_auth("youtube")
    assert vault.get_site_status("youtube")["status"] == "not_configured"
    assert vault.get_secret("youtube") is None
