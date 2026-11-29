# SPDX-License-Identifier: MIT
"""The shared look of every dbtp page.

viewer/theme.css holds the tokens of explainer/viz-guide.html §1 and the base styles (page, type, tables,
controls, tags, the page header and the published site bar). Every page inlines it once as
<style id="dbtp-theme">, so pages that are single files stay single files. Generators build their pages
with page_start() and header(); HTML templates carry the @THEME@ placeholder, filled by inline_theme().
"""
from html import escape
from pathlib import Path

THEME = Path(__file__).parent / "viewer" / "theme.css"
MARK = "@THEME@"
STYLE_ID = "dbtp-theme"
DOCUMENT, WIDE = "1100px", "1400px"


def theme_css():
    return THEME.read_text()


def theme_style():
    return f'<style id="{STYLE_ID}">\n{theme_css()}</style>'


def inline_theme(html):
    """Fill a template's @THEME@ placeholder. Call it before inserting data, which could contain the mark."""
    if MARK not in html:
        raise ValueError("Page template has no @THEME@ placeholder")
    return html.replace(MARK, theme_style(), 1)


def page_start(title, style="", *, width=DOCUMENT, head=""):
    """<!doctype html> through <body>: charset, viewport, the escaped title, the theme, then the page's own CSS.

    The page CSS comes after the theme, so it wins wherever both style the same thing."""
    own = f":root{{--page-width:{width}}}\n" + style if width != DOCUMENT else style
    return ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
            f'<title>{escape(title)}</title>\n{theme_style()}\n'
            + (f"<style>\n{own}\n</style>\n" if own else "") + head + "</head>\n<body>\n")


def header(title, subtitle=(), links=(), current=None, *, title_html=None, label="Pages of this run"):
    """The page header every dbtp page shares.

    subtitle: the parts of the one-line identity (workload · tool · run), joined with " · ".
    links: (href, label) for the sibling pages in their usual order; the entry whose label is current is
    marked as this page instead of linked. Labels and parts are escaped here."""
    parts = [p for p in subtitle if p]
    sub = f'<p class="dbtp-sub">{" · ".join(escape(str(p)) for p in parts)}</p>' if parts else ""
    items = []
    for href, name in links:
        if name == current:
            items.append(f'<span aria-current="page">{escape(name)}</span>')
        else:
            items.append(f'<a href="{escape(href)}">{escape(name)}</a>')
    nav = f'<nav class="dbtp-links" aria-label="{escape(label)}">{"".join(items)}</nav>' if len(items) > 1 else ""
    return f'<header class="dbtp-head"><h1>{title_html or escape(title)}</h1>{sub}{nav}</header>\n'


def report_pages(*, flame=False, dependencies=""):
    """(href, label) of the pages a run report has, in the order every page lists them."""
    pages = [("index.html", "Report"), ("timeline.html", "Timeline")]
    if flame:
        pages += [("flame.html", "Code flame chart"), ("flame-graph.html", "Merged flame graph")]
    if dependencies:
        pages.append((dependencies, "Compute graph"))
    return pages
