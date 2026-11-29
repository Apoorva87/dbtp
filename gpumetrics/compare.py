# SPDX-License-Identifier: MIT
"""Compare w7 replay with a shared live capture after verifying launch coverage."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('replay', type=Path)
parser.add_argument('capture', type=Path)
args = parser.parse_args()
replay = json.loads(args.replay.read_text())
capture = json.loads(args.capture.read_text())

def shape_key(name, grid, group):
    return name, tuple(grid), tuple(group)

counts = Counter()
for kernel in capture['kernels']:
    for shape in kernel['shapes']:
        if shape['kind'] != 'threads':
            parser.error(f"Unsupported dispatch kind: {shape['kind']}")
        counts[shape_key(kernel['function'], shape['grid'], shape['group'])] += shape['count']

replayed = defaultdict(list)
for case, result in zip(replay['cases'], replay['results']):
    if case['phase'] == 'peak':
        continue
    if 'error' in result:
        parser.error(f"Replay failed for {case['name']}")
    key = shape_key(case['name'], case['grid'], case['group'])
    replayed[key].append((case['count'], result['stage_median_s']))

intervals = [cb for cb in capture['command_buffers'] if cb['launches']]
if not intervals or any(not 0 < cb['gpu_start_s'] < cb['gpu_end_s'] for cb in intervals):
    parser.error('Capture lacks valid live GPU timestamps for all launch-bearing buffers')
if sum(cb['launches'] for cb in intervals) != sum(counts.values()):
    parser.error('Command-buffer launch counts disagree with kernel shape counts')
missing = counts.keys() - replayed.keys()
if missing:
    parser.error(f"{len(missing)} live shapes lack an isolated replay")
replay_seconds = sum(
    count * sum(n * s for n, s in replayed[key]) / sum(n for n, _ in replayed[key])
    for key, count in counts.items()
)
gpu_seconds = sum(cb['gpu_end_s'] - cb['gpu_start_s'] for cb in intervals)
print(json.dumps(dict(launches=sum(counts.values()), command_buffers=len(intervals),
                      replay_stage_seconds=replay_seconds, live_summed_gpu_seconds=gpu_seconds,
                      replay_to_live_ratio=replay_seconds / gpu_seconds), indent=2))
