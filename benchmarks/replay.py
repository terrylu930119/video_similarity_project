"""Compare the same 30 cached clips plus real and perturbed timed subtitles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

from paired import CORPUS, GROUPS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('--engine', type=Path, default=Path('.'))
    args = parser.parse_args()
    sys.path.insert(0, str(args.engine.resolve()))
    from core.pipeline import VideoSimilarityEngine
    from core.text.v2_extractor import (compare_text_features, extract_text_embeddings,
                                        transcribe_in_memory)

    engine = VideoSimilarityEngine(args.cache)
    lookup = {}
    for f in args.cache.glob('*.npz'):
        feature = engine.cache.load(f.stem)
        lookup[Path(feature['meta']['path']).name] = feature
    clips = [lookup[f'{key}-{kind}.mp4'] for group in GROUPS for key in group.split()
             for kind in ('reference', 'speed', 'sound_only')]
    from core.text.v2_extractor import text_model_manager
    text_model_manager.get_embedder()
    start = perf_counter()
    rows = engine.compare_all_pairs(clips)
    elapsed = perf_counter() - start
    assert len(rows) == 435
    print('30-video all-pairs seconds', elapsed, flush=True)
    print('matches', sum(r['match_type'] != 'different' for r in rows))
    print('text available', sum(r['text_meaningful'] for r in rows))

    def subtitle(raw, lang):
        info = transcribe_in_memory(None, subtitle_text=raw, subtitle_lang=lang)
        info['embs'] = extract_text_embeddings(info['transcript'])
        assert info['meaningful']
        return info

    # Distinguish two languages of one song from different works.
    root = CORPUS / 'youtube_real' / 'raw'
    sheets = [next(root.glob('*.'+lang+'.vtt')) for lang in ('en', 'zh-Hant')]
    downloads = Path('.local_data/downloads')
    sheets += [downloads / name for name in ('youtube_KRg4KB4DBQk.zh-Hant.vtt','youtube_RWSUBQyXlaE.vi.vtt')]
    full = [subtitle(p.read_text(encoding='utf-8'), p.stem.split('.')[-1]) for p in sheets]
    for i, a in enumerate(full):
        for j, b in enumerate(full[:i]):
            r = compare_text_features(a,b)
            print('full tracks', i,j, r['text_relation'],r['text_score'],len(r['text_segments']))
    # Short-form WEBVTT timestamps (mm:ss.sss) with a known translation in time.
    def stamp(seconds):
        return f'{int(seconds//60):02d}:{seconds%60:06.3f}'

    tests = []
    for i, source in enumerate(full):
        # Ground truth comes from the fixture itself, independent of the parser under test.
        import re
        def seconds(ts):
            h, m, s = ts.split(':')
            return int(h)*3600+int(m)*60+float(s)
        cues = [dict(start=seconds(a),end=seconds(b),text=txt) for a,b,txt in re.findall(
            r"([\d:.]+) --> ([\d:.]+)[^\n]*\n(.+?)(?=\n\n|\Z)",
            sheets[i].read_text(encoding='utf-8').strip(), flags=re.S)]
        for start_index in range(0, len(cues)-3, 4):
            part = cues[start_index:start_index+4]
            offset = part[0]['start']
            vtt = 'WEBVTT\n\n' + '\n\n'.join(
                f"{stamp(c['start']-offset)} --> {stamp(c['end']-offset)}\n{c['text']}" for c in part)
            excerpt = subtitle(vtt, source['lang'])
            r = compare_text_features(source, excerpt)
            correct_time = any(abs(s['ref_start'] - offset) < 4 and s['target_start'] < 4
                               for s in r['text_segments'])
            tests.append((r['text_relation']=='verbatim_overlap',correct_time))
    print(json.dumps({'excerpts':len(tests),'relation':sum(a for a,b in tests),
                      'start_within_4s':sum(b for a,b in tests)}))


if __name__ == '__main__':
    main()
