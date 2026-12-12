"""Run from repo root. Use --engine PATH to compare a frozen source tree."""
import argparse
import itertools
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import psutil

CORPUS = Path('benchmarks/corpus')
# Editorial groups: three versions of one song, two dubs, two versions of another song.
GROUPS = ['8iHbVUDQCcU', 'AXjwLvbWzf0 BMdUjAycNqI Yr1RlcoqXTg', 'D8Ja9TCzD2o',
          'H4udTujjpk4', 'KRg4KB4DBQk _JIBEvFV3Yg', 'qg6elZRf1d8 RWSUBQyXlaE']


def build(root, downloads):
    pairs = []
    for p in json.loads((CORPUS / 'manifest.json').read_text())['pairs']:
        pairs.append((p['scenario'], Path(p['ref']), Path(p['target']), p['expected_match'],
                      p.get('gt_ref_start'), p.get('gt_ref_end')))
    clips = {}
    for group in GROUPS:
        for key in group.split():
            source = downloads / f'youtube_{key}.mp4'
            if not source.exists():
                raise FileNotFoundError(source)
            def render(name, start, length, extra):
                dest = root / f'{key}-{name}.mp4'
                if not dest.exists():
                    subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', str(start), '-i', str(source),
                                    *extra, '-t', str(length), '-c:v', 'libx264', '-preset', 'veryfast',
                                    '-crf', '25', '-c:a', 'aac', str(dest)], check=True)
                return dest
            ref = render('reference', 30, 40, ['-vf', 'scale=640:-2'])
            clips[ref] = group
            for name, extra in [
                ('crop', ['-vf', 'crop=iw*0.86:ih*0.86,scale=426:-2']),
                ('mirror_silent', ['-vf', 'hflip,scale=426:-2', '-an']),
                ('sound_only', ['-i', str(CORPUS / 'base/base_04.mp4'), '-map', '1:v', '-map', '0:a']),
                ('speed', ['-vf', 'setpts=PTS/1.25,scale=426:-2', '-af', 'atempo=1.25']),
            ]:
                target = render(name, 42.37, 14, extra)
                pairs.append((name, ref, target, True, 12.37, 12.37 + (17.5 if name == 'speed' else 14)))
    for a, b in itertools.combinations(clips, 2):
        if clips[a] != clips[b]:
            pairs.append(('different_source', a, b, False, None, None))
    return pairs


def validation(root):
    """Held-out source IDs. No dependency on the private downloads directory."""
    raw = CORPUS / 'youtube_real' / 'raw'
    pairs = []
    sources = [raw / f'youtube_{key}.mp4' for key in ('RuXa_yxZMGI', 'WIqEWB2eLnI', 'YGU9vC7QTDE')]
    for src in sources:
        for start in (5, 27, 59):
            for label, vf, af in [('low_bitrate', 'scale=320:-2', 'volume=0.45'),
                                  ('flip', 'hflip,scale=384:-2', None),
                                  ('retime', 'setpts=PTS/1.25,scale=426:-2', 'atempo=1.25')]:
                dest = root / f'{src.stem}_{label}_{start}.mp4'
                if not dest.exists():
                    subprocess.run(['ffmpeg', '-loglevel', 'error', '-ss', str(start), '-i', str(src),
                                    '-t', '12', '-vf', vf, *(['-af', af] if af else ['-an']),
                                    '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '32', str(dest)], check=True)
                pairs.append((label, src, dest, True, start, start + (15 if label == 'retime' else 12)))
                # The synthetic corpus is independent of all three real sources.
                other = CORPUS / 'base' / ('base_01.mp4' if start == 27 else 'base_03.mp4')
                pairs.append(('unrelated', other, dest, False, None, None))
    return pairs


def run(args):
    sys.path.insert(0, str(args.engine.resolve()))
    from core.pipeline import VideoSimilarityEngine
    import torch
    root = args.work
    root.mkdir(exist_ok=True, parents=True)
    pairs = validation(root) if args.validation else build(root, args.downloads)
    cache = root / args.name
    cache.mkdir()
    engine = VideoSimilarityEngine(cache)
    paths = list(dict.fromkeys(f for _, a, b, *_ in pairs for f in (a, b)))
    proc = psutil.Process()
    cpu = proc.cpu_times()
    start = time.perf_counter()
    features = {}
    for i, path in enumerate(paths):
        print(i, path.name, flush=True)
        f = engine.extract_features(str(path))
        for m in ('audio', 'text'):
            if f['meta'][m + '_state'] == 'error':
                raise RuntimeError(f['meta'][m + '_status'])
        features[path] = f
    cold = time.perf_counter() - start
    times = []
    for _ in range(args.repeats):
        rows = []
        begin = time.perf_counter()
        for label, a, b, truth, lo, hi in pairs:
            r = engine.compare_features(features[a], features[b])
            iou = None
            if lo is not None and hi is not None:
                iou = max((max(0, min(hi, s['ref_end']) - max(lo, s['ref_start'])) /
                           (max(hi, s['ref_end']) - min(lo, s['ref_start'])) for s in r['matched_segments']), default=0)
            rows.append(dict(label=label, ref=a.name, target=b.name, truth=truth, iou=iou,
                             score=r['overall_score'], predicted=r['match_type'] != 'different',
                             modalities=r['modalities']))
        times.append(time.perf_counter() - begin)
        print('compare', times[-1], flush=True)
    begin = time.perf_counter()
    for path in paths:
        engine.extract_features(str(path))
    warm = time.perf_counter() - begin
    end_cpu = proc.cpu_times()
    summary = dict(files=len(paths), pairs=len(rows), cold_s=cold, compare_s=times, warm_s=warm,
                   cpu_s=end_cpu.user + end_cpu.system - cpu.user - cpu.system,
                   peak_rss_mb=getattr(proc.memory_info(), "peak_wset", proc.memory_info().rss) / 2**20,
                   torch_mb=torch.cuda.max_memory_allocated() / 2**20,
                   cache_mb=engine.cache.total_size_mb(),
                   iou=statistics.mean(r['iou'] for r in rows if r['iou'] is not None),
                   fp=sum(r['predicted'] and not r['truth'] for r in rows),
                   fn=sum(r['truth'] and not r['predicted'] for r in rows),
                   text_available=sum(r['modalities']['text']['available'] for r in rows))
    print(summary)
    (root / (args.name + '.json')).write_text(json.dumps(dict(summary=summary, rows=rows)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--validation', action='store_true')
    parser.add_argument('--engine', type=Path, default=Path('.'))
    parser.add_argument('--downloads', type=Path, default=Path('.local_data/downloads'))
    parser.add_argument('--work', type=Path, default=Path('benchmarks/tmp/run42'))
    parser.add_argument('--repeats', type=int, default=3)
    run(parser.parse_args())
