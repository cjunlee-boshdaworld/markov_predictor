# src/forecaster/viz/report.py
from __future__ import annotations

from pathlib import Path
from typing import Dict, Any
import json
import html

def _table_csv_like(matrix, header=None) -> str:
    rows = []
    if header:
        rows.append("<tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in header) + "</tr>")
    for r in matrix:
        rows.append("<tr>" + "".join(f"<td>{html.escape(f'{c:.6g}')}</td>" for c in r) + "</tr>")
    return "<table border='1' cellspacing='0' cellpadding='4'>" + "\n".join(rows) + "</table>"

def write_html_report(
    out_path: Path,
    title: str,
    meta: Dict[str, Any],
    tables_paths: Dict[str, Path],
    plots_paths: Dict[str, Path],
) -> None:
    head = f"<h1>{html.escape(title)}</h1>"
    meta_html = "<pre>" + html.escape(json.dumps(meta, indent=2)) + "</pre>"

    imgs = ""
    for name, p in plots_paths.items():
        imgs += f"<h2>{html.escape(name)}</h2><img src='{p.name}' style='max-width:900px;' />"

    html_doc = f"""<!doctype html>
<html>
<head><meta charset="utf-8"><title>{html.escape(title)}</title></head>
<body>
{head}
{meta_html}
{imgs}
</body>
</html>
"""
    out_path.write_text(html_doc, encoding="utf-8")
