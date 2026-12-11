"""
Pydantic v2 request and response schemas for the V2 REST API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ImportLocalReq(BaseModel):
    paths: List[str] = Field(default_factory=list)
    directory: Optional[str] = None
    recursive: bool = False


class ImportUrlsReq(BaseModel):
    urls: List[str]
    probe_metadata: bool = True


class CreateJobReq(BaseModel):
    mode: Literal["one_to_many", "all_pairs"] = "one_to_many"
    pipeline_mode: Optional[str] = "multimodal"  # deprecated; unified always-full multimodal
    ref_source: Optional[str] = None        # media_id OR URL OR local path
    target_sources: List[str] = Field(default_factory=list)  # list of media_ids, URLs, or local paths
    resolution: str = "480p"
    sample_fps: Optional[float] = None
    match_threshold: float = 60.0
    weights: Optional[Dict[str, float]] = None


class ReviewUpdateReq(BaseModel):
    review_status: Literal["unreviewed", "confirmed", "false_positive", "flagged"]
    review_note: str = ""


class BatchReviewReq(BaseModel):
    result_ids: List[str]
    review_status: Literal["unreviewed", "confirmed", "false_positive", "flagged"]
    review_note: str = ""


class SettingsPatchReq(BaseModel):
    pipeline_mode: Optional[str] = None
    resolution: Optional[str] = None
    match_threshold: Optional[float] = None
    weights: Optional[Dict[str, float]] = None
    whisper_model: Optional[str] = None
    sample_fps: Optional[float] = None


class SiteAuthReq(BaseModel):
    auth_type: Literal["cookies_txt", "browser", "api_key"]
    secret_value: Optional[str] = None
    browser_name: Optional[str] = None


class SiteTestReq(BaseModel):
    url: str
