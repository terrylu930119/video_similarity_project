"""
Settings, Hardware Telemetry, Cache, and Site Source Auth API routes.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.config import CACHE_DIR
from backend.deps import db, registry, vault
from backend.schemas import SettingsPatchReq, SiteAuthReq, SiteTestReq
from backend.services.model_registry import get_telemetry, unload_all_models
from core.cache import FeatureCache
from core.sources._ytdlp_helpers import check_chromium_app_bound_risk
from core.sources.base import SourceError


router = APIRouter(tags=["settings"])


@router.get("/settings")
def get_settings():
    return {"settings": db.get_settings()}


@router.patch("/settings")
def patch_settings(req: SettingsPatchReq):
    patch = {k: v for k, v in req.model_dump(exclude_unset=True).items() if v is not None or k == "sample_fps"}
    return {"settings": db.update_settings(patch)}


@router.get("/system/telemetry")
def system_telemetry():
    return get_telemetry()


@router.post("/system/cache/clear")
def clear_cache():
    removed = FeatureCache(CACHE_DIR).clear()
    return {"ok": True, "removed_files": removed}


@router.post("/system/models/unload")
def unload_models():
    return {"ok": True, "telemetry": unload_all_models()}


@router.get("/sources/status")
def sources_status():
    return {"sources": registry.all_auth_statuses()}


@router.post("/sources/{site}/auth")
def save_site_auth(site: str, req: SiteAuthReq):
    if site not in ("youtube", "bilibili"):
        raise HTTPException(status_code=400, detail="不支援的網站來源")
    if req.auth_type == "cookies_txt" and not (req.secret_value and req.secret_value.strip()):
        raise HTTPException(status_code=400, detail="請提供有效的 cookies.txt 內容")
    if req.auth_type == "browser" and not req.browser_name:
        raise HTTPException(status_code=400, detail="請選擇瀏覽器")

    warning = check_chromium_app_bound_risk(req.browser_name) if req.auth_type == "browser" and req.browser_name else None
    req_keys = ["SID", "SAPISID"] if site == "youtube" else ["SESSDATA"]
    status = vault.save_site_auth(
        site,
        auth_type=req.auth_type,
        secret_value=req.secret_value,
        browser_name=req.browser_name,
        required_cookie_names=req_keys,
    )
    return {"status": status, "warning": warning}


@router.delete("/sources/{site}/auth")
def delete_site_auth(site: str):
    vault.delete_site_auth(site)
    return {"ok": True}


@router.post("/sources/{site}/test")
def test_site_source(site: str, req: SiteTestReq):
    try:
        meta = registry.test_access(req.url)
        return {"ok": True, "metadata": meta.__dict__}
    except SourceError as se:
        return {"ok": False, "error_code": se.code, "error": str(se)}
    except Exception as e:
        return {"ok": False, "error_code": "source_error", "error": str(e)}
