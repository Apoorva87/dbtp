# SPDX-License-Identifier: MIT
"""Build one ordered w7 decode round from the Frida v1 dispatch log."""
from collections import Counter
import json
import re
import sys
from pathlib import Path

cases = json.loads(Path(sys.argv[1]).read_text())['cases']
indices = {(c['name'], tuple(c['grid']), tuple(c['group'])): i
           for i, c in enumerate(cases) if c['phase'] == 'decode'}
sequence = []
with Path(sys.argv[2]).open() as log:
    for line in log:
        if '.verifyFn' not in line:
            continue
        match = re.match(r'dispatch#\d+ dispatchThreads kernel=(\S+) threads=\(([^)]*)\) threadsPerThreadgroup=\(([^)]*)\)', line)
        if match:
            sequence.append(indices[match[1], tuple(map(int, match[2].split(','))),
                                    tuple(map(int, match[3].split(',')))])
assert len(sequence) == 357 * 235
first = sequence[:357]
assert all(sequence[i:i+357] == first for i in range(0, len(sequence), 357))
counts = Counter(cases[i]['key'] for i in first)
assert counts['qmm_16_2048'] == 36 and counts['norm'] == 48
Path(sys.argv[3]).write_text(json.dumps({'cases': cases, 'sequence': first}, indent=2) + '\n')
