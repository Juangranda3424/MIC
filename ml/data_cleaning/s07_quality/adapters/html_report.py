"""Adapter: render the metrics mapping as one self-contained HTML page.

Inline CSS and inline SVG only (no script, no external URL), light and dark
themes through ``prefers-color-scheme``, tables scroll inside their own box so
the page never scrolls sideways on a phone. Every value is HTML-escaped.
"""

from __future__ import annotations

from html import escape

SPLITS = ("train", "val", "test")
STATUS_LABEL = {"pass": "✓ PASS", "warn": "! WARN", "fail": "✕ FAIL"}

CSS = """
:root{--page:#f9f9f7;--surface:#fcfcfb;--surface-2:#f0efec;--ink:#0b0b0b;--ink-2:#52514e;
--line:#dedcd6;--series:#2a78d6;--good:#0ca30c;--warn:#b07800;--crit:#d03b3b;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--page:#0d0d0d;--surface:#1a1a19;--surface-2:#383835;
--ink:#f0efec;--ink-2:#c3c2b7;--line:#383835;--series:#3987e5;--good:#2fbf2f;--warn:#fab219;
--crit:#e66767;color-scheme:dark}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.5 system-ui,-apple-system,
"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:16px}
h1{font-size:1.5rem;margin:.2rem 0 1rem}h2{font-size:1.15rem;margin:0 0 .6rem}
h3{font-size:1rem;margin:1rem 0 .4rem;color:var(--ink-2)}
section{background:var(--surface);border:1px solid var(--line);border-radius:10px;
padding:16px;margin:0 0 16px}
.wrap{overflow-x:auto;max-width:100%}
table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums}
th,td{padding:4px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
td.text{text-align:left;white-space:normal}
th{color:var(--ink-2);font-weight:600}
.verdict{font-size:1.25rem;font-weight:700;margin:0 0 .5rem}
.fail{color:var(--crit)}.warn{color:var(--warn)}.pass{color:var(--good)}
.badge{font-weight:700}
.alert{border-left:4px solid var(--crit);padding:8px 12px;background:var(--surface-2);
margin:.5rem 0}
.muted{color:var(--ink-2)}
.charts{display:flex;flex-wrap:wrap;gap:16px}
.charts figure{margin:0;flex:1 1 220px;max-width:320px}
figcaption{font-size:.85rem;color:var(--ink-2)}
svg{display:block;width:100%;height:auto}
svg text{fill:var(--ink-2);font-size:11px}
.bar{fill:var(--series)}.band{fill:var(--good);opacity:.15}.cell-empty{fill:var(--surface-2)}
"""


def _e(value) -> str:
    return escape("—" if value is None else str(value))


def _table(headers: list[str], rows: list[list], text_cols: tuple[int, ...] = ()) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td class=\"text\">{_e(c)}</td>" if i in text_cols else
                         f"<td>{_e(c)}</td>" for i, c in enumerate(row)) + "</tr>"
        for row in rows)
    return f"<div class=\"wrap\"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def bar_chart(items: list[tuple[str, float, str]], band: tuple[float, float] | None = None,
              max_value: float | None = None) -> str:
    """Horizontal bars: ``(label, value, tooltip)``; optional target band on the value axis."""
    if not items:
        return "<p class=\"muted\">no data</p>"
    top = max_value or max((v for _, v, _ in items), default=0) or 1.0
    width, left, row = 320, 90, 22
    plot = width - left - 40
    parts = []
    if band:
        x0 = left + plot * min(band[0], top) / top
        x1 = left + plot * min(band[1], top) / top
        parts.append(f"<rect class=\"band\" x=\"{x0:.1f}\" y=\"0\" width=\"{max(x1 - x0, 1):.1f}\" "
                     f"height=\"{row * len(items)}\"><title>target range</title></rect>")
    for i, (label, value, tip) in enumerate(items):
        y = i * row
        w = plot * max(value, 0) / top
        parts.append(f"<text x=\"{left - 6}\" y=\"{y + 15}\" text-anchor=\"end\">{_e(label)}</text>"
                     f"<rect class=\"bar\" x=\"{left}\" y=\"{y + 5}\" width=\"{max(w, 1):.1f}\" "
                     f"height=\"12\" rx=\"2\"><title>{_e(tip)}</title></rect>"
                     f"<text x=\"{left + w + 4:.1f}\" y=\"{y + 15}\">{_e(_short(value))}</text>")
    return (f"<svg viewBox=\"0 0 {width} {row * len(items)}\" role=\"img\">"
            + "".join(parts) + "</svg>")


def heatmap(grid: list[list[int]], label: str) -> str:
    """Square grid of counts, one blue scaled by count per cell (empty cells neutral)."""
    n = len(grid)
    if not n:
        return ""
    top = max(max(r) for r in grid) or 1
    size = 200 / n
    cells = []
    for r, row in enumerate(grid):
        for c, count in enumerate(row):
            x, y = c * size, r * size
            tip = f"{label}: row {r + 1}, col {c + 1}: {count} box centres"
            if count:
                opacity = 0.15 + 0.85 * count / top
                cells.append(f"<rect class=\"bar\" x=\"{x:.1f}\" y=\"{y:.1f}\" width=\"{size - 1:.1f}\" "
                             f"height=\"{size - 1:.1f}\" fill-opacity=\"{opacity:.2f}\">"
                             f"<title>{_e(tip)}</title></rect>")
            else:
                cells.append(f"<rect class=\"cell-empty\" x=\"{x:.1f}\" y=\"{y:.1f}\" "
                             f"width=\"{size - 1:.1f}\" height=\"{size - 1:.1f}\">"
                             f"<title>{_e(tip)}</title></rect>")
    return f"<svg viewBox=\"0 0 200 200\" role=\"img\">{''.join(cells)}</svg>"


def _short(value) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _gates(metrics: dict) -> str:
    summary = metrics.get("gate_summary", {})
    blocked = summary.get("blocking_failed", 0)
    if blocked:
        verdict = f"<p class=\"verdict fail\">✕ BLOCKED: {blocked} blocking gate(s) failed</p>"
    elif summary.get("warnings"):
        verdict = (f"<p class=\"verdict warn\">! READY WITH WARNINGS: "
                   f"{summary['warnings']} warning(s)</p>")
    else:
        verdict = "<p class=\"verdict pass\">✓ READY: every gate passed</p>"
    rows = "".join(
        f"<tr><td><span class=\"badge {g['status']}\">{STATUS_LABEL.get(g['status'], g['status'])}"
        f"</span></td><td>{_e(g['id'])}</td><td>{_e(g['severity'])}</td>"
        f"<td class=\"text\">{_e(g['description'])}</td><td class=\"text\">{_e(g['detail'])}</td></tr>"
        for g in metrics.get("gates", []))
    table = ("<div class=\"wrap\"><table><thead><tr><th>Status</th><th>Gate</th><th>Severity</th>"
             f"<th>Rule</th><th>Detail</th></tr></thead><tbody>{rows}</tbody></table></div>")
    return f"<section><h2>Gates</h2>{verdict}{table}</section>"


def _process(metrics: dict) -> str:
    process = metrics.get("process")
    if not process:
        return ""
    flags = process["flags"]
    calibrated = {True: "yes", False: "no: thresholds null, flags not calibrated",
                  None: "unknown (extract config not given)"}[flags["calibrated"]]
    red = process["redundancy"]
    if red["given"]:
        red_text = (f"given: {red['redundant']} redundant frames; applied: "
                    f"{'yes' if red['applied'] else 'no (report-only, every frame selected)'}")
    else:
        red_text = "not given"
    anon = process["anonymization"]
    rows = [["Flag thresholds calibrated", calibrated], ["Redundancy (stage 2)", red_text],
            ["Anonymization (stage 3)", anon["note"] if not anon["done"] else "done"],
            ["Annotation quality (stage 4/6)", metrics["annotation_quality"]["status"]]]
    alert = "" if anon["done"] else f"<p class=\"alert\"><strong>{_e(anon['note'])}</strong></p>"
    return f"<section><h2>Process status</h2>{alert}{_table(['Check', 'State'], rows, (1,))}</section>"


def _counts(metrics: dict) -> str:
    counts = metrics["counts"]
    rows = [["Frames", counts["frames"]], ["Videos", counts["videos"]],
            ["Boxes", counts["boxes"]], ["Selected frames (after redundancy)",
                                         counts["selected_frames"]]]
    rows += [[f"Label state: {k}", v] for k, v in counts["label_states"].items()]
    rows += [[f"Excluded frames: {k}", v]
             for k, v in counts.get("excluded", {}).get("by_reason", {}).items()]
    return f"<section><h2>Counts</h2>{_table(['Item', 'Value'], rows)}</section>"


def _sufficiency(metrics: dict) -> str:
    rows = []
    for name, d in metrics["sufficiency"].items():
        ps = d["per_split"]
        rows.append([name, ps["train"]["images"], d["target_images"], d["gap_images"],
                     ps["train"]["instances"], d["target_instances"], d["gap_instances"],
                     ps["train"]["selected_images"], ps["val"]["instances"],
                     ps["test"]["instances"]])
    table = _table(["Class", "Train images", "Target", "Gap", "Train instances", "Target",
                    "Gap", "Train images selected", "Val instances", "Test instances"], rows)
    bars = bar_chart([(name, 100.0 * min(1.0, d["per_split"]["train"]["images"]
                                         / (d["target_images"] or 1)),
                       f"{name}: {d['per_split']['train']['images']} of {d['target_images']} "
                       f"train images")
                      for name, d in metrics["sufficiency"].items()], max_value=100.0)
    return (f"<section><h2>Class balance and sufficiency</h2><p class=\"muted\">Targets follow "
            f"Ultralytics guidance (images and instances per class in train).</p>{table}"
            f"<div class=\"charts\"><figure>{bars}<figcaption>% of the train image target"
            f"</figcaption></figure></div></section>")


def _background(metrics: dict) -> str:
    shares = metrics["background_share"]
    low, high = metrics.get("background_target_pct", [0.0, 10.0])
    rows = [[s, d["frames"], d["background"], d["pct"], d["selected_pct"],
             {True: "yes", False: "no", None: "—"}[d["in_range"]]] for s, d in shares.items()]
    chart = bar_chart([(s, d["pct"] or 0.0, f"{s}: {d['pct']}% background")
                       for s, d in shares.items()], band=(low, high), max_value=100.0)
    return (f"<section><h2>Background images (empty + negative)</h2><p class=\"muted\">Target "
            f"{low}–{high} % per split (green band).</p>"
            f"{_table(['Split', 'Frames', 'Background', '%', '% selected', 'In range'], rows)}"
            f"<div class=\"charts\"><figure>{chart}<figcaption>background % per split"
            f"</figcaption></figure></div></section>")


def _coverage(metrics: dict) -> str:
    parts = []
    for dim, values in metrics["coverage"].items():
        rows = []
        for value, cells in values.items():
            row = [value]
            for split in (*SPLITS, "all"):
                c = cells.get(split, {"frames": 0, "videos": 0, "boxes": 0})
                row += [c["frames"], c["videos"], c["boxes"]]
            rows.append(row)
        headers = [dim] + [f"{s} {k}" for s in (*SPLITS, "all")
                           for k in ("frames", "videos", "boxes")]
        parts.append(f"<h3>{_e(dim)}</h3>{_table(headers, rows)}")
    return f"<section><h2>Coverage per split</h2>{''.join(parts)}</section>"


def _boxes(metrics: dict) -> str:
    geo = metrics["boxes"]
    rule = geo["tiny_rule"]
    size = f"letterboxed to {rule['imgsz']} px" if rule["imgsz"] else "in frame pixels"
    area = geo["relative_area"]
    stats = _table(["Split", "Boxes", "Tiny", "Tiny %", "Area p5", "Area p50", "Area p95"],
                   [["all", geo["count"], geo["tiny"]["count"], geo["tiny"]["pct"], area["p5"],
                     area["p50"], area["p95"]]]
                   + [[s, d["count"], d["tiny"], d["tiny_pct"], d["relative_area"]["p5"],
                       d["relative_area"]["p50"], d["relative_area"]["p95"]]
                      for s, d in geo["per_split"].items()])
    hist = bar_chart([(f"{b['lo'] * 100:g}–{b['hi'] * 100:g}%", float(b["count"]),
                       f"{b['count']} boxes with area {b['lo'] * 100:g}–{b['hi'] * 100:g} % "
                       f"of the frame") for b in geo["histogram"]])
    heats = "".join(f"<figure>{heatmap(d['heatmap'], s)}<figcaption>box centres, {s} "
                    f"({d['count']} boxes)</figcaption></figure>"
                    for s, d in geo["per_split"].items())
    return (f"<section><h2>Effective object area</h2><p class=\"muted\">Tiny: shortest side "
            f"under {rule['min_side_px']} px {size}"
            + (f", or area under {rule['max_relative_area']} of the frame"
               if rule["max_relative_area"] is not None else "")
            + f". Area is the fraction of the frame.</p>{stats}"
            f"<div class=\"charts\"><figure>{hist}<figcaption>box area distribution"
            f"</figcaption></figure></div><h3>Spatial distribution</h3>"
            f"<div class=\"charts\">{heats}</div></section>")


def _dist_rows(groups: dict) -> list[list]:
    return [[k, d["count"], d["mean"], d["std"], d["p5"], d["p50"], d["p95"]]
            for k, d in groups.items()]


DIST_HEADERS = ["Group", "Count", "Mean", "Std", "p5", "p50", "p95"]


def _lighting(metrics: dict) -> str:
    light = metrics["lighting"]
    frames = _table(DIST_HEADERS, _dist_rows({"all": light["overall"], **light["per_split"]}))
    cams = _table(DIST_HEADERS, _dist_rows(light["per_camera"]))
    videos = _table(DIST_HEADERS, _dist_rows(light["between_videos"]))
    chart = bar_chart([(c, d["mean"] or 0.0, f"{c}: mean luma {d['mean']}, std {d['std']}")
                       for c, d in light["per_camera"].items()], max_value=255.0)
    return (f"<section><h2>Lighting stability (luma 0–255)</h2><h3>Between frames</h3>{frames}"
            f"<h3>Per camera</h3>{cams}<div class=\"charts\"><figure>{chart}<figcaption>mean "
            f"luma per camera</figcaption></figure></div><h3>Between videos (per-video means)"
            f"</h3>{videos}<p class=\"muted\">Mean within-video std: "
            f"{_e(light['within_video_std_mean'])}</p></section>")


def _complexity(metrics: dict) -> str:
    comp = metrics["background_complexity"]
    if not comp["measured"]:
        return (f"<section><h2>Background complexity</h2><p class=\"muted\">Not measured: "
                f"{_e(comp['note'])}.</p></section>")
    table = _table(DIST_HEADERS, _dist_rows({"all": comp["overall"], **comp["per_split"],
                                             **{f"camera {k}": v
                                                for k, v in comp["per_camera"].items()}}))
    return (f"<section><h2>Background complexity</h2><p class=\"muted\">{_e(comp['metric'])}."
            f"</p>{table}</section>")


def _integrity(metrics: dict) -> str:
    integ = metrics["integrity"]
    rows = [[name, count, ", ".join(integ["examples"].get(name, []))]
            for name, count in integ["errors"].items()]
    discarded = integ["discarded_by_reason"]
    disc = ", ".join(f"{k}: {v}" for k, v in discarded.items()) or "none"
    return (f"<section><h2>Integrity</h2><p>Total errors: <strong>{integ['total_errors']}"
            f"</strong></p>{_table(['Check', 'Errors', 'Examples'], rows, (2,))}"
            f"<p class=\"muted\">Discarded frames by reason (stage 1, not errors): {_e(disc)}"
            f"</p></section>")


def _onp_overlap(metrics: dict) -> str:
    overlap = metrics["onp_weapon_overlap"]
    rule = (f"IoU &gt;= {_e(overlap['iou_threshold'])} between an objeto_no_peligroso box "
            f"and a weapon box of the same frame: the same object labelled as weapon and as "
            f"non-dangerous; fix it in review.")
    if not overlap["applicable"]:
        return (f"<section><h2>ONP / weapon overlap</h2><p class=\"muted\">{rule}</p>"
                f"<p class=\"muted\">Not applicable: no objeto_no_peligroso boxes.</p></section>")
    splits = _table(["Split", "Pairs"], [[s, n] for s, n in overlap["per_split"].items()]
                    + [["all", overlap["pairs"]]])
    examples = (_table(["Frame", "Split", "ONP object", "Weapon class", "IoU"],
                       [[e["frame_id"], e["split"], e["onp_object"], e["weapon_class"],
                         e["iou"]] for e in overlap["examples"]])
                if overlap["examples"] else "")
    return (f"<section><h2>ONP / weapon overlap</h2><p class=\"muted\">{rule}</p>"
            f"<p>{overlap['pairs']} pair(s) in {overlap['frames']} frame(s); "
            f"{overlap['onp_boxes']} objeto_no_peligroso boxes.</p>{splits}{examples}</section>")


def render_report(metrics: dict) -> str:
    """Return the whole HTML page for ``metrics`` (missing sections are skipped)."""
    sections = [_gates(metrics)]
    for key, render in (("process", _process), ("counts", _counts),
                        ("sufficiency", _sufficiency), ("background_share", _background),
                        ("coverage", _coverage), ("boxes", _boxes), ("lighting", _lighting),
                        ("background_complexity", _complexity), ("integrity", _integrity),
                        ("onp_weapon_overlap", _onp_overlap)):
        if key in metrics:
            sections.append(render(metrics))
    inputs = metrics.get("inputs", {})
    meta = "".join(f"<li>{_e(k)}: {_e(v)}</li>" for k, v in inputs.items())
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>Dataset quality</title><style>{CSS}</style></head><body><main>"
            f"<h1>Dataset quality report</h1>{''.join(sections)}"
            f"<section><h2>Inputs</h2><ul class=\"muted\">{meta}</ul></section>"
            "</main></body></html>\n")
