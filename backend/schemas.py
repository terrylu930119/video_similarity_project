"""
Pydantic v2 request and response schemas for the V2 REST API.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class ImportLocalReq(BaseModel):
    paths: List[str] = Field(default_factory=list)
    directory: Optional[str] = None
    recursive: bool = False


class ImportUrlsReq(BaseModel):
    urls: List[str]
    probe_metadata: bool = True


class ComparisonOptions(BaseModel):
    resolution: Optional[Literal["360p", "480p", "720p", "1080p"]] = None
    sample_fps: Optional[float] = Field(None, gt=0, le=10)
    match_threshold: Optional[float] = Field(None, ge=0, le=100)
    weights: Optional[Dict[str, float]] = None

    @field_validator("weights")
    @classmethod
    def check_weights(cls, values):
        if values is not None and (set(values) != {"visual", "audio", "text"}
                                   or not all(0 < w <= 1 for w in values.values())):
            raise ValueError("視覺、音訊與文本權重皆須大於 0 且不超過 1")
        return values


class CreateJobReq(ComparisonOptions):
    mode: Literal["one_to_many", "all_pairs"] = "one_to_many"
    pipeline_mode: Optional[str] = "multimodal"  # deprecated; unified always-full multimodal
    ref_source: Optional[str] = None        # media_id OR URL OR local path
    target_sources: List[str] = Field(default_factory=list)  # list of media_ids, URLs, or local paths


class ReviewUpdateReq(BaseModel):
    review_status: Literal["unreviewed", "confirmed", "false_positive", "flagged"]
    review_note: str = ""


class BatchReviewReq(BaseModel):
    result_ids: List[str]
    review_status: Literal["unreviewed", "confirmed", "false_positive", "flagged"]
    review_note: str = ""


class SettingsPatchReq(ComparisonOptions):
    whisper_model: Optional[Literal["small", "medium"]] = None


class SiteAuthReq(BaseModel):
    auth_type: Literal["cookies_txt", "browser", "api_key"]
    secret_value: Optional[str] = None
    browser_name: Optional[str] = None


class SiteTestReq(BaseModel):
    url: str
