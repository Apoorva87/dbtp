# SPDX-License-Identifier: MIT
"""python -m dbtp.cpu_runtime_report COUNTS_JSON OUTPUT_HTML RUN_DIR [RUN_DIR ...]"""
from collections import Counter
from hashlib import sha256
from html import escape
import argparse
import json
import os
from pathlib import Path
import re
from urllib.parse import quote
from .cpu_samples import import_run
from .theme import header, page_start


def build(count_path, output, folders):
    counts = json.loads(count_path.read_text())
    run = counts['run']
    report = count_path.parent/'report/index.html'
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>',
                                report.read_text(), re.S)[1])
    if data['run']['binary_sha256'] != run['binary_sha256'] or data['run']['id'] != run['id']:
        raise ValueError('count report identity mismatch')
    blocks = {b['id']: b for b in data['blocks']}
    rel = lambda path: escape(quote(os.path.relpath(path, output.parent), safe='/'))
    sections = []
    evidence = []
    seen = set()
    for folder in folders:
        hashes = {f: sha256((folder/f).read_bytes()).hexdigest()
                  for f in ('stdout.txt','samples.xml','profile.xml','identity.json')}
        if hashes['stdout.txt'] != run['stdout_sha256'] or hashes['samples.xml'] in seen:
            raise ValueError(f'{folder}: stdout mismatch or duplicate recording')
        identity = json.loads((folder/'identity.json').read_text())
        for field in ('binary_sha256', 'argv', 'stdout_sha256'):
            if identity[field] != run[field]:
                raise ValueError(f'{folder}: capture {field} mismatch')
        seen.add(hashes['samples.xml'])
        imported = import_run(folder, counts)
        rows = imported['rows']
        evidence.append(dict(folder=str(folder), hashes=hashes, identity=identity, **imported))
        weights = Counter()
        for row in rows:
            weights[row['block']] += row['weight_ns']
        total = sum(weights.values())
        unresolved = weights.pop(None, 0)
        coverage_note = 'Observed 50% set unavailable: mapped weight is below half of all sampled weight.' if not total or 2*sum(weights.values()) < total else ''
        body = []
        cumulative = 0
        for block, weight in sorted(weights.items(), key=lambda item:(-item[1],item[0])):
            b = blocks[block]
            cutoff = 'Yes' if 2*cumulative < total and 2*sum(weights.values()) >= total else '—'
            cumulative += weight
            asm = rel(report)+'#block='+quote(block,safe='')
            links = f'<a href="{asm}">Assembly</a>'
            if b['source']:
                src = b['source']
                links += f' · <a href="{rel(report.parent)}/{escape(src["html"])}">{escape(src["text"])}</a> · <a href="{escape(src["editor"])}">VS Code</a>'
            body.append(f'<tr data-weight="{weight}"><td>{escape(b["name"])} +0x{b["offset"]:x}</td><td class="num">{weight:,}</td><td class="num">{weight/total:.1%}</td><td>{cutoff}</td><td>{links}</td></tr>')
        sections.append(f'<section><h2>{escape(folder.name)}</h2><p>{len(rows)} on-CPU samples · {total:,} ns sampled weight · {unresolved:,} ns unresolved · {sum(imported["excluded"].values())} excluded raw observations</p>'
                        f'<p><a href="{rel(folder/"identity.json")}">Capture identity</a> · Binary SHA-256 <code>{escape(identity["binary_sha256"])}</code> · argv <code>{escape(json.dumps(identity["argv"]))}</code></p>'
                        f'<p>{coverage_note}</p><p><a href="{rel(folder/"samples.xml")}">Raw samples</a> · <a href="{rel(folder/"profile.xml")}">Weights</a></p>'
                        '<div class="table-wrap"><table><thead><tr><th>Block</th><th class="num"><button>Weight (ns) ↓</button></th><th class="num">Share</th><th>Observed 50% set</th><th>Inspect</th></tr></thead><tbody>'+''.join(body)+'</tbody></table></div></section>')
    mapping = output.with_suffix('.json')
    mapping.write_text(json.dumps(dict(count_run=run, runs=evidence),indent=2))
    tool = {'dynamorio': 'DynamoRIO', 'frida': 'Frida', 'qemu': 'QEMU'}.get(run.get('tool'), run.get('tool', ''))
    pages = [(os.path.relpath(report, output.parent), 'Instruction profile'), (output.name, 'Sampled CPU blocks')]
    output.write_text(page_start('Sampled CPU blocks', 'section{border-top:1px solid var(--grid);padding-bottom:2em}p{overflow-wrap:anywhere}'
                                 'table{width:100%}th button{padding:0 .3rem;font-weight:600}')
        + header(f'{run["workload"]} · Sampled CPU blocks', (run['workload'], tool, run['id']), pages, 'Sampled CPU blocks')
        + f'<p>Each short recording has few samples. Adjacent timer samples may be correlated. Shares describe the observed sample weights and can vary substantially between runs.</p>'
        f'<p>Assembly links open the exact instruction counts from DynamoRIO run {escape(run["id"])}. <a href="{rel(mapping)}">Sample mapping and input hashes</a></p>'
        +''.join(sections)+"""<script>
for (const button of document.querySelectorAll('th button')) {
  let descending = true;
  button.onclick = () => {
    descending = !descending;
    const body = button.closest('table').tBodies[0];
    const rows = Array.from(body.rows);
    rows.sort((a,b) => (descending ? -1 : 1)*(Number(a.dataset.weight)-Number(b.dataset.weight)));
    body.append(...rows);
    button.textContent = descending ? 'Weight (ns) ↓' : 'Weight (ns) ↑';
  };
}
</script></body></html>""")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('counts',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('runs',type=Path,nargs='+')
    args = parser.parse_args()
    build(args.counts,args.output,args.runs)
