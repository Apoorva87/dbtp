# SPDX-License-Identifier: MIT
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from dbtp.cpu_runtime_report import build


class CaptureIdentityTests(unittest.TestCase):
    def test_matching_stdout_cannot_substitute_for_binary_or_argv(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = dict(id='counts', binary_sha256='a'*64, argv=['/bin/test'],
                       stdout_sha256=hashlib.sha256(b'ok').hexdigest())
            counts = root/'counts.json'
            counts.write_text(json.dumps({'run': run}))
            (root/'report').mkdir()
            data = json.dumps({'run': run, 'blocks': []})
            (root/'report/index.html').write_text(
                f'<script type="application/json" id="data">{data}</script>')
            (root/'stdout.txt').write_bytes(b'ok')
            for name in ('profile.xml', 'samples.xml'):
                (root/name).touch()
            for field, value in [('binary_sha256', 'b'*64), ('argv', ['/bin/test', 'extra'])]:
                with self.subTest(field=field):
                    (root/'identity.json').write_text(json.dumps({**run, field: value}))
                    with self.assertRaisesRegex(ValueError, f'capture {field} mismatch'):
                        build(counts, root/'out.html', [root])
