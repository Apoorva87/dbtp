# SPDX-License-Identifier: MIT
"""Import paired Time Profiler tables from one recording into canonical block space."""
from collections import Counter, defaultdict
import re
import xml.etree.ElementTree as ET


def table(path, schema):
    root = ET.parse(path)
    nodes = root.findall('node')
    if len(nodes) != 1 or nodes[0].find('schema').get('name') != schema:
        raise ValueError(f'{path}: expected one {schema} table')
    node = nodes[0]
    run = re.search(r'/run\[(\d+)\]', node.get('xpath', ''))
    if not run:
        raise ValueError(f'{path}: missing run identity')
    names = [col.text for col in node.findall('schema/col/mnemonic')]
    if len(names) != len(set(names)):
        raise ValueError(f'{path}: duplicate columns')
    definitions = {}
    for elem in node.iter():
        key = elem.get('id')
        if key in definitions:
            raise ValueError(f'{path}: repeated XML id {key}')
        if key:
            definitions[key] = elem

    def resolve(elem):
        if elem is None:
            raise ValueError(f'{path}: missing required field')
        if 'ref' in elem.attrib:
            target = definitions.get(elem.get('ref'))
            if target is None or target.tag != elem.tag:
                raise ValueError(f'{path}: invalid {elem.tag} reference')
            return target
        return elem

    for index, row in enumerate(node.findall('row'), 1):
        try:
            if len(row) != len(names):
                raise ValueError('column count mismatch')
            fields = dict(zip(names, map(resolve, row)))
            thread = fields['thread']
            process = resolve(thread.find('process'))
            pid = int(resolve(process.find('pid')).text)
            tid = int(resolve(thread.find('tid')).text)
            time = int(fields['time'].text)
            if 'process' in fields and int(resolve(fields['process'].find('pid')).text) != pid:
                raise ValueError('process mismatch')
            yield (run[1], pid, tid, time), fields, resolve
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f'{path} row {index}: {exc}') from exc


def import_run(folder, counts):
    modules = {m['id']: m['uuid'].lower() for m in counts['modules']}
    members = defaultdict(set)
    for b in counts['hot_blocks']:
        key = f"{b['module']}+{b['offset']:x}+{b['instructions'][0]['encoding']}"
        for ins in b['instructions']:
            members[modules[b['module']], ins['offset']].add(key)
    raw = {}
    excluded = Counter()
    for key, fields, resolve in table(folder/'samples.xml', 'time-sample'):
        state = fields['thread-state'].text
        kind = fields['sample-type'].get('fmt')
        if (state, kind) != ('Running', 'Timer Fired'):
            excluded[f'{state} / {kind}'] += 1
            continue
        if key in raw:
            raise ValueError(f'{folder}: duplicate raw sample {key}')
        raw[key] = int(resolve(fields['cp-user-callstack'].find('text-address')).text)

    rows = []
    for key, fields, resolve in table(folder/'profile.xml', 'time-profile'):
        if fields['thread-state'].text != 'Running' or key not in raw:
            raise ValueError(f'{folder}: unexpected or duplicate weighted sample {key}')
        pc = raw.pop(key)
        weight = int(fields['weight'].text)
        if weight <= 0:
            raise ValueError(f'{folder}: invalid weight at {key}')
        frame = resolve(fields['stack'].find('frame'))
        image = frame.find('binary')
        binary = resolve(image) if image is not None else None
        uuid = binary.get('UUID', '').lower() if binary is not None else ''
        load = int(binary.attrib['load-addr'], 16) if binary is not None else None
        offset = pc - load if load is not None else None
        candidates = sorted(members[uuid, offset])
        reason = None
        if uuid not in modules.values():
            reason = 'unknown image UUID'
        elif not candidates:
            reason = 'no canonical instruction at offset'
        elif len(candidates) > 1:
            reason = 'overlapping blocks'
        rows.append(dict(run=key[0], pid=key[1], tid=key[2], time_ns=key[3],
                         pc=pc, load=load, offset=offset, uuid=uuid, weight_ns=weight,
                         candidates=candidates, block=None if reason else candidates[0], reason=reason))
    if raw:
        raise ValueError(f'{folder}: {len(raw)} eligible raw samples missing weights')
    return dict(rows=rows, excluded=dict(excluded))
