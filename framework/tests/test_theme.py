# SPDX-License-Identifier: MIT
"""The shared theme: every page dbtp writes inlines viewer/theme.css once, and the theme carries the
visualization guide's §1 tokens unchanged."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

from dbtp import cpu_runtime_report, theme
from dbtp.count_report import source_link
from dbtp.flame import write_flame_pages
from dbtp.insight_view import shader_links
from dbtp.report import report
sys.path.insert(0, str(Path(__file__).parent))
from test_graph_ui import capture, render as render_graph  # noqa: E402

FRAMEWORK = Path(__file__).resolve().parents[1]
VIEWER = FRAMEWORK / "dbtp" / "viewer"
MARK = f'<style id="{theme.STYLE_ID}">'


def tokens(block):
    return dict(re.findall(r"--([a-z0-9-]+):\s*(#[0-9a-f]{6}|rgba\([^)]*\))", block))


class Theme(unittest.TestCase):
    def assertThemed(self, html):
        self.assertEqual(html.count(MARK), 1, "the theme is inlined exactly once")
        self.assertIn(theme.theme_css(), html)

    def test_tokens_are_the_visualization_guide_tokens(self):
        guide = next((p for p in (FRAMEWORK.parent / "explainer/viz-guide.html", FRAMEWORK.parent / "docs/visualization.html")
                      if p.is_file()), None)
        if guide is None:
            self.skipTest("no visualization guide in this tree")
        block = re.search(r"<h2>1\. Tokens.*?<pre>(.*?)</pre>", guide.read_text(), re.S)[1]
        light_guide, dark_guide = (tokens(part) for part in block.split("@media", 1))
        css = theme.theme_css()
        light = tokens(css.split("@media (prefers-color-scheme: dark)", 1)[0])
        media = tokens(re.search(r"@media \(prefers-color-scheme: dark\) \{(.*?)\} \}", css, re.S)[1])
        toggle = tokens(re.search(r':root\[data-theme="dark"\] \{(.*?)\}', css, re.S)[1])
        self.assertEqual({k: light[k] for k in light_guide}, light_guide)
        self.assertEqual({k: media[k] for k in dark_guide}, dark_guide)
        self.assertEqual(media, toggle, "the data-theme toggle repeats the dark values")

    def test_every_page_template_has_the_theme_placeholder_and_no_token_copy(self):
        templates = [p for p in VIEWER.glob("*.html") if p.read_text().lstrip().lower().startswith("<!doctype")]
        self.assertGreaterEqual(len(templates), 5)
        for path in templates:
            with self.subTest(template=path.name):
                text = path.read_text()
                self.assertEqual(text.count(theme.MARK), 1)
                self.assertNotRegex(text, r"--(surface|page|ink2?|grid|axis|d[1-5])\s*:\s*#")
                self.assertNotRegex(text, r"\b(Canvas|CanvasText|GrayText|LinkText|Highlight)\b")
        self.assertNotRegex((VIEWER / "flame.css").read_text(), r"--(surface|page|ink2?|d[1-5])\s*:\s*#")

    def test_no_generator_writes_its_own_document_head(self):
        sources = [*sorted((FRAMEWORK / "dbtp").rglob("*.py")), FRAMEWORK / "tools/publish_pages.py"]
        for path in sources:
            if path.name == "theme.py" or not path.is_file():
                continue
            with self.subTest(module=path.name):
                text = path.read_text()
                self.assertFalse("<!doctype" in text.lower(), "start pages with dbtp.theme.page_start")
                self.assertNotRegex(text, r"\b(Canvas|CanvasText|GrayText|LinkText|Highlight)\b")
                for template in re.findall(r'viewer"?\s*/\s*"?([\w-]+\.html)', text):
                    if (VIEWER / template).read_text().lstrip().lower().startswith("<!doctype"):
                        self.assertTrue("inline_theme(" in text, f"{template} is read without the theme")

    def test_header_marks_the_current_page_and_escapes(self):
        html = theme.header("A & B", ("w1", "Frida", "run"), theme.report_pages(flame=True), "Timeline")
        self.assertIn("<h1>A &amp; B</h1>", html)
        self.assertIn('<p class="dbtp-sub">w1 · Frida · run</p>', html)
        self.assertIn('<span aria-current="page">Timeline</span>', html)
        self.assertIn('<a href="flame-graph.html">Merged flame graph</a>', html)
        self.assertNotIn("<nav", theme.header("Alone", links=[("index.html", "Alone")], current="Alone"))

    def test_run_report_pages_are_themed(self):
        trace = {"run": {"workload": "fixture", "tool": "frida"}, "peaks": {},
                 "tracks": [{"id": "queue", "kind": "gpu_queue"}],
                 "slices": [{"id": 0, "kind": "gpu_kernel", "track": "queue", "name": "kernel", "start_ns": 0,
                             "dur_ns": 320, "time_source": "estimated_placement", "counter_source": {},
                             "counters": {}, "args": {"round": 0}}], "flows": []}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run-1"
            path.mkdir()
            report(path, trace, {})
            for name in ("index.html", "timeline.html"):
                with self.subTest(page=name):
                    html = (path / "report" / name).read_text()
                    self.assertThemed(html)
                    self.assertIn('<p class="dbtp-sub">fixture · Frida · run-1</p>', html)
            self.assertNotIn("@HEADER@", (path / "report/timeline.html").read_text())

    def test_flame_graph_and_listing_pages_are_themed(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            write_flame_pages(out, {}, "T", identity=("w", "Frida", "r"))
            for name in ("flame.html", "flame-graph.html"):
                html = (out / name).read_text()
                self.assertThemed(html)
                self.assertNotIn("@HEADER@", html)
            self.assertThemed(render_graph(capture(3)))
            source = out / "k.c"
            source.write_text("int main(void) {\n  return 0;\n}\n")
            link = source_link(source, 2, out, {})
            self.assertThemed((out / link["html"].split("#")[0]).read_text())
            shaders = out / "shaders"
            shaders.mkdir()
            (shaders / "k.metal").write_text("kernel void k() {}\n")
            pipeline = {"source_file": "k.metal", "source_line": 1,
                        "source_sha256": sha256((shaders / "k.metal").read_bytes()).hexdigest()}
            page = shader_links(out, shaders, pipeline, set())
            self.assertThemed((out / page["html"].split("#")[0]).read_text())

    def test_sampled_runtime_page_is_themed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = dict(id="counts", workload="w1", tool="dynamorio", binary_sha256="a" * 64, argv=["/bin/test"],
                       stdout_sha256=sha256(b"ok").hexdigest())
            (root / "counts.json").write_text(json.dumps({"run": run}))
            (root / "report").mkdir()
            block = {"id": "b", "name": "f", "offset": 4, "source": None}
            (root / "report/index.html").write_text(
                '<script type="application/json" id="data">' + json.dumps({"run": run, "blocks": [block]}) + "</script>")
            (root / "stdout.txt").write_bytes(b"ok")
            for name in ("profile.xml", "samples.xml"):
                (root / name).write_text(name)
            (root / "identity.json").write_text(json.dumps(run))
            rows = {"rows": [{"block": "b", "weight_ns": 5}], "excluded": {}}
            with mock.patch.object(cpu_runtime_report, "import_run", lambda folder, counts: rows):
                cpu_runtime_report.build(root / "counts.json", root / "out.html", [root])
            self.assertThemed((root / "out.html").read_text())


if __name__ == "__main__":
    unittest.main()
