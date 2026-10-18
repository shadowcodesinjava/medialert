"""Self-contained HTML patient report."""
from __future__ import annotations

import html
from datetime import datetime

import pandas as pd

from .config import DISEASE_KEYS, DISEASES, FEATURE_LABELS, FEATURE_NAMES, STATUS_COLORS
from .charts import fmt_value


def _e(s) -> str:
    return html.escape(str(s))


def build_report(patient: pd.Series, probs: pd.Series, tiers: dict, contrib: dict[str, pd.Series],
                 bases: dict[str, float], flags: list, recs: list[tuple[str, str]], models: dict[str, str]) -> str:
    risk_rows = "".join(
        f"<tr><td>{DISEASES[k]['icon']} {_e(DISEASES[k]['label'])}<br><small>{_e(DISEASES[k]['horizon'])}</small></td>"
        f"<td class='num'><b>{probs[k]:.1%}</b></td>"
        f"<td><span class='dot' style='background:{STATUS_COLORS[tiers[k].role]}'></span>{tiers[k].icon} "
        f"{_e(tiers[k].name)}</td><td class='num'>{bases[k]:.1%}</td><td>{_e(models[k])}</td></tr>"
        for k in DISEASE_KEYS)

    driver_blocks = []
    for k in DISEASE_KEYS:
        c = contrib[k]
        top = c.reindex(c.abs().sort_values(ascending=False).index)[:5]
        items = "".join(
            f"<li>{_e(FEATURE_LABELS[f])} = {_e(fmt_value(f, patient[f]))}: "
            f"<b>{'raises' if v > 0 else 'lowers'}</b> risk by {abs(v) * 100:.1f} pts</li>"
            for f, v in top.items())
        driver_blocks.append(f"<h3>{DISEASES[k]['icon']} {_e(DISEASES[k]['label'])}</h3><ul>{items}</ul>")

    vitals = "".join(f"<tr><td>{_e(FEATURE_LABELS[f])}</td><td class='num'>{_e(fmt_value(f, patient[f]))}</td></tr>"
                     for f in FEATURE_NAMES)
    flag_items = "".join(f"<li><b>{_e(fl.title)}</b> — {_e(fl.detail)}</li>" for fl in flags) or \
        "<li>No values outside guideline ranges.</li>"
    rec_items = "".join(f"<li><b>{_e(lbl)}</b> — {_e(txt)}</li>" for lbl, txt in recs) or \
        "<li>No modifiable factor is materially raising risk.</li>"

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>MediAlert patient report</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body {{font-family: system-ui, -apple-system, "Segoe UI", sans-serif; color:#0b0b0b; background:#fcfcfb;
       max-width: 860px; margin: 24px auto; padding: 0 16px; line-height: 1.45;}}
 h1 {{margin-bottom: 0;}} h2 {{border-bottom: 1px solid #e1e0d9; padding-bottom: 4px; margin-top: 28px;}}
 h3 {{margin-bottom: 4px;}} small, .muted {{color:#52514e;}}
 table {{border-collapse: collapse; width: 100%;}} td, th {{padding: 6px 8px; border-bottom: 1px solid #e1e0d9;
       text-align: left; vertical-align: top;}}
 th {{color:#52514e; font-weight: 600;}} .num {{text-align: right; font-variant-numeric: tabular-nums;}}
 .dot {{display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px;}}
 .grid {{display:grid; grid-template-columns: 1fr 1fr; gap: 24px;}}
 @media (max-width: 640px) {{ .grid {{grid-template-columns: 1fr;}} }}
 .disclaimer {{margin-top: 32px; font-size: .85rem; color:#52514e; border-top:1px solid #e1e0d9; padding-top:12px;}}
</style></head><body>
<h1>🩺 MediAlert — Patient Risk Report</h1>
<p class="muted">Generated {datetime.now():%d %b %Y, %H:%M}</p>
<h2>Risk scores</h2>
<table><tr><th>Condition</th><th class="num">Predicted risk</th><th>Alert tier</th>
<th class="num">Cohort average</th><th>Model</th></tr>{risk_rows}</table>
<h2>Clinical flags</h2><ul>{flag_items}</ul>
<div class="grid"><div><h2>Key drivers (SHAP)</h2>{''.join(driver_blocks)}</div>
<div><h2>Patient profile</h2><table>{vitals}</table></div></div>
<h2>Recommendations</h2><ol>{rec_items}</ol>
<p class="disclaimer">MediAlert is a research and educational prototype trained on a synthetic cohort. It is not a
medical device; this report is not a diagnosis and must not replace professional clinical judgement.</p>
</body></html>"""
