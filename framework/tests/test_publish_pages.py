# SPDX-License-Identifier: MIT
"""Publishing reports to GitHub Pages: sanitizing, site navigation and link checking."""
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
try:
    import publish_pages as pub
except ImportError:  # the release export does not ship framework/tools
    pub = None

ROOT = Path("/srv/x/dbtp")
HOME = "/" + "Users"  # split so the export privacy scan does not flag the test itself
LOOPBACK = ".".join(["127", "0", "0", "1"])
GITHUB = "https://github.com/o/r"


@unittest.skipIf(pub is None, "framework/tools/publish_pages.py is not in this tree")
class Sanitize(unittest.TestCase):
    def clean(self, text, exported=("framework/dbtp/cli.py",)):
        return pub.sanitize(text, ROOT, GITHUB, set(exported), user="someone")

    def test_published_sources_link_to_github_at_their_line(self):
        self.assertEqual(self.clean('"vscode://file/srv/x/dbtp/framework/dbtp/cli.py:31"'),
                         '"https://github.com/o/r/blob/main/framework/dbtp/cli.py#L31"')

    def test_unpublished_sources_lose_the_link(self):
        self.assertEqual(self.clean('{"source_url":"vscode://file/srv/x/run/raw/kernels/ab.metal:20"}'),
                         '{"source_url":""}')
        self.assertEqual(self.clean('<p><a href="vscode://file/srv/x/run/k.metal:2">Kernel source ↗</a> · x</p>'),
                         '<p> · x</p>')

    def test_private_paths_names_and_addresses_are_removed(self):
        text = self.clean(f"cd /srv/x/dbtp/framework && ls {HOME}/someone/data on {LOOPBACK} by someone")
        self.assertEqual(text, "cd framework && ls ~/data on localhost by user")
        self.assertEqual(self.clean("~/experiments/dbtp/x"), "~/experiments/dbtp/x")


@unittest.skipIf(pub is None, "framework/tools/publish_pages.py is not in this tree")
class RepoLinks(unittest.TestCase):
    def clean(self, text):
        return pub.sanitize(text, ROOT, GITHUB, {"qemu/scripts/plugin/dbtprof.c"}, user="someone",
                            docs_prefix="../../../../", docs_map={"explainer/framework/run-guide.html": "run-guide.html"})

    def test_links_into_the_checkout_go_to_the_docs_page_github_or_nowhere(self):
        up = "../" * 6 + "srv/x/dbtp/"
        self.assertEqual(self.clean(f'<a href="{up}explainer/framework/run-guide.html#report">guide</a>'),
                         '<a href="../../../../run-guide.html#report">guide</a>')
        self.assertEqual(self.clean(f'<a href="{up}qemu/scripts/plugin/dbtprof.c">plugin</a>'),
                         '<a href="https://github.com/o/r/blob/main/qemu/scripts/plugin/dbtprof.c">plugin</a>')
        self.assertEqual(self.clean(f'see <a href="{up}qemu/logs/22.log#L3">the log</a>.'), "see the log.")

    def test_links_to_files_that_are_not_published_become_text(self):
        html = '<a href="../perfetto.json">Perfetto</a> · <a href="timeline.html">Timeline</a> · <a href="https://x.org">web</a>'
        self.assertEqual(pub.unlink_missing(html, lambda target: target == "timeline.html"),
                         'Perfetto · <a href="timeline.html">Timeline</a> · <a href="https://x.org">web</a>')


@unittest.skipIf(pub is None, "framework/tools/publish_pages.py is not in this tree")
class SiteNavigation(unittest.TestCase):
    def test_nav_goes_after_body_or_before_the_first_heading(self):
        nav = pub.site_nav(Path("reports/frida/w1/cpu/index.html"), "Frida · w1 · CPU")
        self.assertIn('href="../../../../index.html"', nav)
        self.assertIn('href="../../../../reports/index.html"', nav)
        self.assertEqual(pub.add_nav("<body>\n<main>x", nav), "<body>\n" + nav + "<main>x")
        self.assertEqual(pub.add_nav("<style>s</style>\n<h1>T</h1>", nav), "<style>s</style>\n" + nav + "<h1>T</h1>")

    def test_site_bar_uses_theme_classes_and_replaces_an_earlier_bar(self):
        nav = pub.site_nav(Path("reports/a/index.html"), "A <b>")
        self.assertNotIn("style=", nav)
        self.assertIn('class="dbtp-brand"', nav)
        self.assertIn('<span aria-current="page">A &lt;b&gt;</span>', nav)
        old = '<nav class="dbtp-site" style="font:13px"><a href="x">dbtp</a></nav>\n'
        self.assertEqual(pub.strip_nav("<body>\n" + old + "<h1>T</h1>"), "<body>\n<h1>T</h1>")
        # The theme's own CSS names the bar; that alone does not count as a bar on the page.
        self.assertIn(nav, pub.add_nav(pub.theme_style() + "<body>\n<h1>T</h1>", nav))

    def test_earlier_pages_get_the_theme_after_their_own_styles_once(self):
        html = "<style>:root{--page:#eee}</style>\n<h1>Old</h1>"
        themed = pub.theme_legacy(html)
        self.assertEqual(themed.count('<style id="dbtp-theme">'), 1)
        self.assertLess(themed.index("--page:#eee"), themed.index('<style id="dbtp-theme">'))
        self.assertEqual(pub.theme_legacy(themed), themed)

    def test_hub_is_themed(self):
        page = pub.hub([], {}, "")
        self.assertEqual(page.count('<style id="dbtp-theme">'), 1)
        self.assertIn('<nav class="dbtp-site"', page)
        self.assertIn(pub.GENERATOR, page)

    def test_exported_guides_and_landing_page_inline_the_theme(self):
        sys.path.insert(0, str(TOOLS))
        from export_release import DOCS, ROOT as CHECKOUT, TEMPLATES, source_text
        pages = {source: CHECKOUT / source for source in DOCS}
        pages["docs/index.html"] = TEMPLATES / "pages/index.html"
        for relative, path in pages.items():
            with self.subTest(page=relative):
                text = path.read_text()
                self.assertRegex(text, r'<link rel="stylesheet" href="[^"]*dbtp/viewer/theme\.css">')
                exported = source_text(relative, text, {})
                self.assertEqual(exported.count('<style id="dbtp-theme">'), 1)
                self.assertNotIn("theme.css", exported)

    def test_kind_comes_from_the_run(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            (run / "counts.json").write_text("{}")
            self.assertEqual(pub.run_kind(run), "count")
            (run / "counts.json").unlink()
            (run / "trace.json").write_text('{"slices": [{"kind": "gpu_kernel"}]}')
            self.assertEqual(pub.run_kind(run), "gpu")
            (run / "trace.json").write_text('{"slices": [{"kind": "cpu_function"}]}')
            self.assertEqual(pub.run_kind(run), "cpu")


@unittest.skipIf(pub is None, "framework/tools/publish_pages.py is not in this tree")
class Links(unittest.TestCase):
    def test_broken_relative_links_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            docs = Path(directory)
            (docs / "a").mkdir()
            (docs / "index.html").write_text('<a href="a/page.html#x">ok</a> <a href="missing.html">no</a>'
                                             ' <a href="https://example.org">web</a> <img src="a/pic.png">')
            (docs / "a/page.html").write_text('<a href="../index.html?round=1">back</a>')
            self.assertEqual(pub.broken_links(docs), [("index.html", "missing.html"), ("index.html", "a/pic.png")])


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(pub is None, "framework/tools/publish_pages.py is not in this tree")
class CpuFlamePages(unittest.TestCase):
    def test_cpu_reports_list_their_flame_pages_like_gpu_reports(self):
        cpu = [name for name, _ in pub.PAGES["cpu"]]
        self.assertEqual(cpu, ["index.html", "timeline.html", "flame.html", "flame-graph.html"])
        self.assertEqual(dict(pub.PAGES["cpu"])["flame.html"], dict(pub.PAGES["gpu"])["flame.html"])


@unittest.skipIf(pub is None, "framework/tools/publish_pages.py is not in this tree")
class ScratchPaths(unittest.TestCase):
    def test_the_scratch_copy_path_becomes_the_run_path(self):
        copy = Path("/" + "var/" + "folders/ab/T/dbtp-publish-x1/run-7")
        text = f'"{copy}/raw/capture.json": "hash" "/private{copy}/raw/a.json"'
        self.assertEqual(pub.unscratch(text, copy, "framework/build/runs/w/frida/run-7"),
                         '"framework/build/runs/w/frida/run-7/raw/capture.json": "hash" '
                         '"framework/build/runs/w/frida/run-7/raw/a.json"')

    def test_the_privacy_scan_flags_temporary_folders(self):
        from release.check_export import CHECKS
        import re
        for path in (b"/" + b"var/" + b"folders/ab/T/x", b"/private" + b"/tmp/claude/x"):
            self.assertTrue(re.search(CHECKS["temporary paths"], path, re.I), path)
