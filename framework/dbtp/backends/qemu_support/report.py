# SPDX-License-Identifier: MIT
"""Report fragments for the QEMU collector."""
from html import escape
from math import prod
from ...report import relative_href


def reproduction(manifest, page):
    detail = manifest["qemu"]
    source = relative_href(detail["plugin_source"], page)
    options = "".join(f"<dt><code>{escape(option)}</code></dt><dd>{escape(description)}</dd>"
                      for option, description in sorted(detail["plugin_options"].items()))
    output = escape(manifest["identity"]["baseline"][0])
    helpers = ""
    if memory := detail.get("memory_helpers"):
        helpers = (f'<p>{escape(memory["note"])} '
                   f'<a href="{relative_href(memory["evidence"], page)}">Method and evidence</a></p>')
    return (f"<h3>Plugin arguments</h3><dl>{options}</dl>{helpers}"
            f'<p><a href="{source}">Full libdbtprof source</a></p>'
            f"<h3>Expected stdout</h3><pre>{output}</pre>"
            "<p>Stdout checks numerical identity. The expected-work lines describe the source algorithm. "
            "The plugin log records the instructions the compiled binary executed.</p>")


def findings(trace, manifest, page):
    detail = manifest["qemu"]
    timing = trace["run"]["timing"]
    wall_ms = timing["wall_ns"] / 1e6
    result = f'<p><strong>{wall_ms:g} ms</strong> · {escape(timing["label"])} [{timing["source"]}]</p>'
    if hoist := detail.get("hoisting"):
        evidence = relative_href(hoist["evidence"], page)
        result += (
            f'<h2>Compiler hoisting</h2><p>Linux Clang moved <code>{escape(hoist["function"])}</code> '
            f'outside the repeat loop. The default build counted {hoist["default_calls"]:,} call. '
            f'The weak build counted {hoist["comparison_calls"]:,} calls and supplies the comparison totals. '
            f'<a href="{evidence}">Disassembly and loop evidence</a></p>'
        )
    if shape := detail.get("gemm_shape"):
        result += '<section aria-labelledby="exact-sme"><h2 id="exact-sme">Exact SME FLOPs</h2>'
        bits = trace["run"]["observed_streaming_bits"]
        expected = 2 * prod(shape)
        m, n, k = shape
        result += (f"<p>{bits // 8} B streaming vector length. "
                   f"Expected 2 × {m} × {n} × {k} = <strong>{expected:,} FP32 FLOPs</strong>.</p>")
        for row in trace["slices"]:
            mix = row["args"]["mnemonic_mix"]
            if not (fmopa := mix.get("fmopa")):
                continue
            flops = row["counters"].get("sve_sme_runtime_fp32", 0)
            lanes = bits // 32
            name = row["name"].removeprefix("(anonymous namespace)::").split("(", 1)[0]
            result += f"<h3>{escape(name)}</h3>"
            if lanes and 2 * fmopa * lanes ** 2 == flops:
                result += (f"<p>{fmopa:,} FMOPA × {lanes} active FP32 rows × {lanes} active FP32 columns × "
                           f"2 FLOPs per FMA = <strong>{flops:,} FLOPs</strong> [counted]. "
                           "Both predicates use the full streaming width in this capture.</p>")
            else:
                result += (f"<p>{fmopa:,} FMOPA · <strong>{flops:,} FLOPs</strong> [counted]. "
                           "The plugin sums active predicate lane products at each instruction.</p>")
            result += "<table><thead><tr><th>Mnemonic</th><th>Executions [counted]</th></tr></thead><tbody>"
            result += "".join(f'<tr><th scope="row">{escape(name)}</th><td>{count:,}</td></tr>'
                              for name, count in sorted(mix.items(), key=lambda item: (-item[1], item[0])))
            result += "</tbody></table>"
        result += "</section>"
    return result
