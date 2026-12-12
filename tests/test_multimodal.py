"""Regression coverage for the production defaults, including timing and I/O."""
import asyncio
import os
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from pydantic import ValidationError

from backend.db import Database
from backend.schemas import CreateJobReq
from backend.services.job_events import JobEvents
from core.cache import FeatureCache, feature_digest
from core.decode import _decode_audio_ffmpeg, choose_sample_fps, JobCanceledError
from core.fusion import fuse_modalities
from core.pairs import pair_ids
from core.pipeline import VideoSimilarityEngine
from core.sources.local import find_sidecar
from core.text.v2_extractor import parse_subtitle_cues, _align_text_segments, _is_cross_lingual
from core.visual.v2_alignment import _alignment_tables, compute_spatial_chamfer_matrix


def test_digest_includes_middle_and_tail(tmp_path):
    path = tmp_path / 'revision'
    path.write_bytes(bytes(1500000))
    before = feature_digest(str(path))
    with path.open('r+b') as fp:
        fp.seek(-1, 2)
        fp.write(b'1')
    os.utime(path, (1234567, 1234567))
    assert feature_digest(str(path)) != before


def test_corrupt_cache_repaired(tmp_path):
    cache = FeatureCache(tmp_path)
    (tmp_path / 'x.npz').write_bytes(b'broken')
    assert cache.load('x') is None
    cache.save('x', dict(meta={'valid': True}, **{k:np.ones((1,1)) for k in
                        ('visual_embs','visual_ts','video_desc','fp','fp_ts')}))
    assert cache.load('x')['meta']['valid']
    assert cache.clear() == 1


def test_only_unique_pairs_no_visual_prefilter(tmp_path, monkeypatch):
    assert list(pair_ids(['a','a','b','c','b'],'a')) == [('a','b'),('a','c')]
    assert list(pair_ids(['a','b'],'missing')) == []
    engine = VideoSimilarityEngine(tmp_path)
    monkeypatch.setattr(engine, 'compare_features', lambda *args, **kwargs: {})
    assert len(engine.compare_all_pairs([{} for _ in range(41)])) == 820


@pytest.mark.parametrize('invalid', [
    {'weights':{'visual':1}}, {'weights':{'visual':.5,'audio':.5,'text':0}},
    {'sample_fps':0}, {'match_threshold':101}, {'match_threshold':float('nan')},
])
def test_invalid_options(invalid):
    with pytest.raises(ValidationError):
        CreateJobReq(**invalid)


def test_classification_and_clock():
    visual = dict(visual_score=.8, coverage_ref=.95, coverage_target=.92,
                  matched_segments=[dict(ref_start=0,ref_end=23,target_start=0,target_end=19)])
    audio = dict(audio_score=.95,audio_available=True,audio_coverage_target=.91,
                 audio_segments=[dict(ref_start=.1,ref_end=22.1,target_start=.1,target_end=17.7,
                                      speed_ratio=1.25,duration=22,confidence=.9)])
    result = fuse_modalities(visual, audio, {})
    assert result['match_type'] != 'different'
    assert fuse_modalities(visual, audio, {}, match_threshold=.99)['match_type'] == 'different'
    assert result['speed_ratio'] == 1.25
    assert result['modalities']['visual']['matched_segments'] == visual['matched_segments']
    assert result['matched_segments'] == audio['audio_segments']


def test_short_cues_and_repeated_lines(tmp_path):
    video = tmp_path / 'movie[1].mp4'
    video.with_suffix('.en.vtt').write_text(
        'WEBVTT\n\n00:00.000 --> 00:08.000\none two three four\n\n'
        '00:10.000 --> 00:18.000\none two three four\n', encoding='utf-8')
    raw, lang = find_sidecar(video)
    cues = parse_subtitle_cues(raw)
    assert len(cues) == 2 and lang == 'en'
    segs, cr, ct = _align_text_segments(cues,cues[:1],False)
    assert len(segs)==1 and cr < .5 and ct == 1
    assert not _is_cross_lingual(dict(lang='latin', transcript='one'), dict(lang='en',transcript='two'))[0]


def test_dp_and_chamfer_reference():
    rng = np.random.default_rng(418)
    reward = rng.uniform(-.4,.3,(68,54)).astype('f')
    compiled = _alignment_tables(reward, .14)
    original = _alignment_tables.py_func(reward, .14)
    for a,b in zip(compiled, original):
        np.testing.assert_array_equal(a,b)
    x,y = [rng.uniform(-.5,.5,(n,16,32)).astype('f') for n in (39,35)]
    sim = np.einsum('ipc,jqc->ijpq', x, y)
    for symmetric in (True,False):
        a,b = [np.sort(sim.max(axis=axis),axis=-1)[:,:,-8:].mean(-1) for axis in (2,3)]
        expected = (a+b)/2 if symmetric else np.maximum(a,b)
        actual = compute_spatial_chamfer_matrix(x,y,8,symmetric,chunk_size=17)
        np.testing.assert_allclose(actual,expected,atol=1e-5)


def test_ffmpeg_pipe_and_long_coverage():
    path = Path('benchmarks/corpus/base/base_00.mp4')
    assert choose_sample_fps(12000)*12000 <= 600
    if not path.exists():
        pytest.skip("corpus required")
    assert len(_decode_audio_ffmpeg(str(path), timeout_sec=8)) > 600000
    canceled = Event()
    canceled.set()
    with pytest.raises(JobCanceledError):
        _decode_audio_ffmpeg(str(path),cancel_ev=canceled)


def test_backpressure_and_cancellation(tmp_path):
    db = Database(tmp_path / 'test.db')
    db.create_job(dict(id='x',mode='all_pairs',pipeline_mode='multimodal'),
                  [dict(id='i',media_id='m',role='target')])
    assert db.cancel_pending('x')
    assert not db.cancel_pending('x')
    assert db.get_job('x')['items'][0]['status'] == 'canceled'
    bus = JobEvents(db)
    q = asyncio.Queue(maxsize=2)
    bus.queues[q] = 'x'
    for job_id in ('x','x','y','x'):
        bus._deliver({'job_id':job_id, 'type':'result'})
    assert q.get_nowait()['type']=='resync'
    assert q.get_nowait()['job_id']=='x'


def test_legacy_media_requires_full_match(tmp_path):
    from core.cache import legacy_local_id
    from backend.services.media_service import MediaService

    db = Database(tmp_path / "legacy.db")
    first, second = tmp_path / "a.mp4", tmp_path / "b.mp4"
    first.write_bytes(bytes(1500000))
    second.write_bytes(bytes(1499999) + b"1")
    hint = legacy_local_id(first)
    assert hint == legacy_local_id(second)
    db.upsert_media(dict(id="old", canonical_id=hint, title="A", file_path=str(first),
                         source_uri=str(first), source_type="local"))
    service = MediaService(db)
    assert service._reuse_legacy(second, feature_digest(str(second))) is None
    assert db.get_media("old")["canonical_id"] == hint
    digest = feature_digest(str(first))
    assert service._reuse_legacy(first, digest) == first
    updated = db.upsert_media(dict(id="new", canonical_id="local:" + digest, title="A",
                                   source_uri=str(first), source_type="local"))
    assert updated["id"] == "old" and updated["sha256"] == digest
