"""Plotly figures. Colours come from the validated palette in config.PALETTE.

Conventions: thin marks with 4px rounded data-ends, 2px lines, >=8px markers,
hairline solid grid, text in ink tokens (never series colour), hover on every mark.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .config import FEATURE_LABELS, FEATURES, MODEL_COLOR_INDEX, PALETTE, RISK_TIERS, STATUS_COLORS

FONT = "Source Sans, Source Sans Pro, system-ui, -apple-system, Segoe UI, sans-serif"


def pal() -> dict:
    mode = "light"
    try:
        mode = st.context.theme.type or "light"
    except Exception:
        pass
    return PALETTE.get(mode, PALETTE["light"])


def _layout(fig: go.Figure, height: int = 380, *, legend: bool = True, x_title: str = "", y_title: str = "",
            margin_l: int = 10) -> go.Figure:
    p = pal()
    axis = dict(gridcolor=p["grid"], gridwidth=1, zeroline=False, linecolor=p["axis"], linewidth=1,
                tickfont=dict(color=p["muted"], size=12), title_font=dict(color=p["ink2"], size=13),
                showline=True, ticks="", automargin=True)
    fig.update_layout(
        height=height, margin=dict(l=margin_l, r=16, t=36 if legend else 16, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=p["ink"], size=13),
        hoverlabel=dict(font_family=FONT, font_size=13),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=p["ink2"]),
                    bgcolor="rgba(0,0,0,0)"),
        bargap=0.25,
    )
    fig.update_xaxes(**axis, title_text=x_title)
    fig.update_yaxes(**axis, title_text=y_title)
    return fig


def fmt_value(feature: str, value) -> str:
    spec = FEATURES[feature]
    if "choices" in spec:
        return spec["choices"].get(int(value), str(value))
    if isinstance(value, (float, np.floating)) and not float(value).is_integer():
        return f"{value:.1f} {spec['unit']}".strip()
    return f"{value:.0f} {spec['unit']}".strip()


# ---------------------------------------------------------------------------
# Local explanation
# ---------------------------------------------------------------------------
def shap_waterfall(values: np.ndarray, row: pd.Series, base: float, top_n: int = 10) -> go.Figure:
    """SHAP waterfall from the cohort baseline risk to this patient's predicted risk."""
    p = pal()
    contrib = pd.Series(values, index=row.index)
    order = contrib.abs().sort_values(ascending=False).index
    shown, rest = list(order[:top_n]), list(order[top_n:])
    labels = [f"{FEATURE_LABELS[f]} = {fmt_value(f, row[f])}" for f in shown]
    deltas = [contrib[f] for f in shown]
    if rest:
        labels.append(f"{len(rest)} other features")
        deltas.append(contrib[rest].sum())
    final = base + contrib.sum()
    fig = go.Figure(go.Waterfall(
        orientation="h",
        y=["Baseline (average prediction)"] + labels + ["This patient"],
        x=[base] + deltas + [final],
        measure=["absolute"] + ["relative"] * len(deltas) + ["total"],
        base=0,
        text=[f"{base:.1%}"] + [f"{d * 100:+.1f} pts" for d in deltas] + [f"{final:.1%}"],
        textposition="outside", textfont=dict(color=p["ink2"], size=12),
        increasing=dict(marker=dict(color=p["increase"])),
        decreasing=dict(marker=dict(color=p["decrease"])),
        totals=dict(marker=dict(color=p["neutral"])),
        connector=dict(line=dict(color=p["axis"], width=1)),
        hovertemplate="%{y}<br>%{text}<extra></extra>",
    ))
    # Reverse the category axis so the baseline sits at the top and the largest driver right below it.
    fig.update_yaxes(autorange="reversed")
    running = np.cumsum([base] + deltas)
    fig.update_xaxes(tickformat=".0%", range=[min(0, running.min()), max(running.max(), final) * 1.2])
    return _layout(fig, height=110 + 30 * len(labels), legend=False, x_title="Predicted probability")


def contribution_bars(contrib: pd.Series, top_n: int = 8) -> go.Figure:
    """Signed horizontal bars (compact alternative to the waterfall)."""
    p = pal()
    c = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:top_n][::-1]
    fig = go.Figure(go.Bar(
        x=c.values, y=[FEATURE_LABELS[f] for f in c.index], orientation="h",
        marker=dict(color=[p["increase"] if v > 0 else p["decrease"] for v in c.values], cornerradius=4),
        hovertemplate="%{y}: %{x:+.1%}<extra></extra>",
    ))
    fig.update_xaxes(tickformat="+.0%", zeroline=True, zerolinecolor=p["axis"], zerolinewidth=1)
    return _layout(fig, height=60 + 30 * len(c), legend=False, x_title="Change in predicted risk")


# ---------------------------------------------------------------------------
# Global explanation
# ---------------------------------------------------------------------------
def importance_bar(importance: pd.Series, top_n: int = 15) -> go.Figure:
    p = pal()
    s = importance[:top_n][::-1]
    fig = go.Figure(go.Bar(
        x=s.values, y=[FEATURE_LABELS[f] for f in s.index], orientation="h",
        marker=dict(color=p["series"][0], cornerradius=4),
        hovertemplate="%{y}<br>mean |SHAP| = %{x:.2%}<extra></extra>",
    ))
    fig.update_xaxes(tickformat=".1%")
    return _layout(fig, height=60 + 28 * len(s), legend=False, x_title="Mean |SHAP value| (avg. impact on risk)")


def beeswarm(values: np.ndarray, X: pd.DataFrame, order: list[str], top_n: int = 10) -> go.Figure:
    """SHAP summary: one row per feature, dots coloured by normalised feature value (sequential)."""
    p = pal()
    rng = np.random.default_rng(0)
    feats = order[:top_n][::-1]
    xs, ys, cs, hover = [], [], [], []
    for i, f in enumerate(feats):
        j = X.columns.get_loc(f)
        v = values[:, j]
        raw = X[f].to_numpy(dtype=float)
        lo, hi = np.nanpercentile(raw, 5), np.nanpercentile(raw, 95)
        norm = np.clip((raw - lo) / (hi - lo if hi > lo else 1), 0, 1)
        # Density-aware jitter: spread points more where SHAP values are crowded.
        hist, edges = np.histogram(v, bins=40)
        dens = hist[np.clip(np.digitize(v, edges) - 1, 0, len(hist) - 1)] / max(hist.max(), 1)
        ys.extend(i + rng.uniform(-0.38, 0.38, len(v)) * (0.25 + 0.75 * dens))
        xs.extend(v)
        cs.extend(norm)
        hover.extend([f"{FEATURE_LABELS[f]} = {fmt_value(f, r)}<br>impact {s:+.1%}" for r, s in zip(raw, v)])
    seq = p["seq"]
    scale = [[k / (len(seq) - 1), c] for k, c in enumerate(seq)]
    fig = go.Figure(go.Scattergl(
        x=xs, y=ys, mode="markers", text=hover, hovertemplate="%{text}<extra></extra>",
        marker=dict(size=6, color=cs, colorscale=scale, opacity=0.85, line=dict(width=0),
                    colorbar=dict(title=dict(text="Feature value", side="right", font=dict(color=p["ink2"])),
                                  tickvals=[0, 1], ticktext=["Low", "High"], thickness=10, len=0.7,
                                  tickfont=dict(color=p["muted"]), outlinewidth=0)),
    ))
    fig.update_yaxes(tickvals=list(range(len(feats))), ticktext=[FEATURE_LABELS[f] for f in feats],
                     showgrid=False)
    fig.update_xaxes(tickformat="+.0%", zeroline=True, zerolinecolor=p["axis"])
    return _layout(fig, height=80 + 40 * len(feats), legend=False, x_title="SHAP value (impact on predicted risk)")


def dependence(values: np.ndarray, X: pd.DataFrame, feature: str) -> go.Figure:
    p = pal()
    j = X.columns.get_loc(feature)
    raw = X[feature].to_numpy(dtype=float)
    spec = FEATURES[feature]
    jitter = np.random.default_rng(1).uniform(-0.15, 0.15, len(raw)) if "choices" in spec else 0
    fig = go.Figure(go.Scattergl(
        x=raw + jitter, y=values[:, j], mode="markers",
        marker=dict(size=8, color=p["series"][0], opacity=0.55, line=dict(width=0)),
        hovertemplate=f"{spec['label']} = %{{x:.1f}}<br>impact %{{y:+.1%}}<extra></extra>",
    ))
    if "choices" in spec:
        fig.update_xaxes(tickvals=list(spec["choices"]), ticktext=list(spec["choices"].values()))
    fig.update_yaxes(tickformat="+.0%", zeroline=True, zerolinecolor=p["axis"])
    unit = f" ({spec['unit']})" if spec["unit"] else ""
    return _layout(fig, height=360, legend=False, x_title=f"{spec['label']}{unit}", y_title="SHAP value")


# ---------------------------------------------------------------------------
# Model performance
# ---------------------------------------------------------------------------
def _model_color(name: str) -> str:
    return pal()["series"][MODEL_COLOR_INDEX[name]]


def roc_curves(model_metrics: dict) -> go.Figure:
    p = pal()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance",
                             line=dict(color=p["axis"], width=1), hoverinfo="skip"))
    for name, m in model_metrics.items():
        fig.add_trace(go.Scatter(
            x=m["roc"]["fpr"], y=m["roc"]["tpr"], mode="lines", name=f"{name} (AUC {m['roc_auc']:.3f})",
            line=dict(color=_model_color(name), width=2),
            hovertemplate=f"{name}<br>FPR %{{x:.2f}} · TPR %{{y:.2f}}<extra></extra>"))
    fig.update_xaxes(range=[0, 1], tickformat=".1f")
    fig.update_yaxes(range=[0, 1.02], tickformat=".1f")
    return _layout(fig, height=400, x_title="False-positive rate (1 − specificity)",
                   y_title="True-positive rate (sensitivity)")


def pr_curves(model_metrics: dict, prevalence: float) -> go.Figure:
    p = pal()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[prevalence, prevalence], mode="lines", name="Prevalence baseline",
                             line=dict(color=p["axis"], width=1), hoverinfo="skip"))
    for name, m in model_metrics.items():
        fig.add_trace(go.Scatter(
            x=m["pr"]["recall"], y=m["pr"]["precision"], mode="lines", name=f"{name} (AP {m['pr_auc']:.3f})",
            line=dict(color=_model_color(name), width=2),
            hovertemplate=f"{name}<br>Recall %{{x:.2f}} · Precision %{{y:.2f}}<extra></extra>"))
    fig.update_xaxes(range=[0, 1], tickformat=".1f")
    fig.update_yaxes(range=[0, 1.02], tickformat=".1f")
    return _layout(fig, height=400, x_title="Recall (sensitivity)", y_title="Precision (PPV)")


def calibration_plot(model_metrics: dict) -> go.Figure:
    p = pal()
    fig = go.Figure()
    top = max(max(m["calibration"]["predicted"] + m["calibration"]["observed"]) for m in model_metrics.values())
    top = min(1.0, top * 1.08)
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="Perfect calibration",
                             line=dict(color=p["axis"], width=1), hoverinfo="skip"))
    for name, m in model_metrics.items():
        fig.add_trace(go.Scatter(
            x=m["calibration"]["predicted"], y=m["calibration"]["observed"], mode="lines+markers",
            name=f"{name} (Brier {m['brier']:.3f})", line=dict(color=_model_color(name), width=2),
            marker=dict(size=8, line=dict(color="rgba(0,0,0,0)", width=0)),
            hovertemplate=f"{name}<br>Predicted %{{x:.1%}} · Observed %{{y:.1%}}<extra></extra>"))
    fig.update_xaxes(range=[0, top], tickformat=".0%")
    fig.update_yaxes(range=[0, top], tickformat=".0%")
    return _layout(fig, height=400, x_title="Mean predicted risk (decile)", y_title="Observed event rate")


def confusion_heatmap(cm: list[list[int]]) -> go.Figure:
    p = pal()
    z = np.array(cm)
    total = z.sum()
    scale = [[k / (len(p["seq"]) - 1), c] for k, c in enumerate(p["seq"])]
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    text = [[f"{labels[i][j]}<br><b>{z[i, j]:,}</b> ({z[i, j] / total:.1%})" for j in range(2)] for i in range(2)]
    frac = z / z.max()
    light_mode = p is PALETTE["light"]
    font_colors = [["#ffffff" if (frac[i, j] > 0.45) == light_mode else "#0b0b0b" for j in range(2)]
                   for i in range(2)]
    fig = go.Figure(go.Heatmap(
        z=z, x=["Predicted: no", "Predicted: yes"], y=["Actual: no", "Actual: yes"],
        colorscale=scale, showscale=False, xgap=2, ygap=2,
        hovertemplate="%{y} · %{x}<br>%{z:,} patients<extra></extra>",
    ))
    for i in range(2):
        for j in range(2):
            fig.add_annotation(x=j, y=i, text=text[i][j], showarrow=False,
                               font=dict(color=font_colors[i][j], size=13))
    fig.update_yaxes(autorange="reversed", showgrid=False, showline=False)
    fig.update_xaxes(showgrid=False, showline=False, side="bottom")
    return _layout(fig, height=300, legend=False)


# ---------------------------------------------------------------------------
# Cohort / batch views
# ---------------------------------------------------------------------------
def outcome_histogram(df: pd.DataFrame, feature: str, disease: str, disease_label: str) -> go.Figure:
    p = pal()
    spec = FEATURES[feature]
    fig = go.Figure()
    groups = [(0, f"No {disease_label.lower()}"), (1, disease_label)]
    if "choices" in spec:
        for k, (val, name) in enumerate(groups):
            share = df.loc[df[disease] == val, feature].value_counts(normalize=True).reindex(list(spec["choices"]),
                                                                                            fill_value=0)
            fig.add_trace(go.Bar(
                x=list(spec["choices"].values()), y=share.values * 100, name=name,
                marker=dict(color=p["series"][k], cornerradius=4),
                hovertemplate=f"{name}<br>%{{x}}: %{{y:.1f}}% of group<extra></extra>"))
        fig.update_layout(barmode="group", bargroupgap=0.08)
        return _layout(fig, height=360, x_title=spec["label"], y_title="% of group")
    for k, (val, name) in enumerate(groups):
        sub = df.loc[df[disease] == val, feature]
        fig.add_trace(go.Histogram(
            x=sub, name=name, histnorm="percent", nbinsx=40, opacity=0.75,
            marker=dict(color=p["series"][k], line=dict(width=0)),
            hovertemplate=f"{name}<br>{spec['label']} %{{x}}<br>%{{y:.1f}}% of group<extra></extra>"))
    fig.update_layout(barmode="overlay", bargap=0.06)
    unit = f" ({spec['unit']})" if spec["unit"] else ""
    return _layout(fig, height=360, x_title=f"{spec['label']}{unit}", y_title="% of group")


def prevalence_by_band(df: pd.DataFrame, feature: str, disease: str, bins: int = 8) -> go.Figure:
    p = pal()
    spec = FEATURES[feature]
    if "choices" in spec:
        grp = df.groupby(feature)[disease].agg(["mean", "size"])
        labels = [spec["choices"][int(i)] for i in grp.index]
    else:
        cut = pd.qcut(df[feature], q=bins, duplicates="drop")
        grp = df.groupby(cut, observed=True)[disease].agg(["mean", "size"])
        labels = [f"{iv.left:.0f}–{iv.right:.0f}" if spec["step"] >= 1 else f"{iv.left:.1f}–{iv.right:.1f}"
                  for iv in grp.index]
    fig = go.Figure(go.Bar(
        x=labels, y=grp["mean"], marker=dict(color=p["series"][0], cornerradius=4),
        customdata=grp["size"], hovertemplate="%{x}<br>prevalence %{y:.1%}<br>n = %{customdata:,}<extra></extra>"))
    fig.update_yaxes(tickformat=".0%")
    unit = f" ({spec['unit']})" if spec["unit"] else ""
    return _layout(fig, height=360, legend=False, x_title=f"{spec['label']}{unit}", y_title="Observed prevalence")


def correlation_heatmap(df: pd.DataFrame, cols: list[str]) -> go.Figure:
    p = pal()
    corr = df[cols].corr().round(2)
    mid = "#f0efec" if p is PALETTE["light"] else "#383835"
    scale = [[0, "#184f95"], [0.25, "#6da7ec"], [0.5, mid], [0.75, "#e66767"], [1, "#a32b2b"]]
    names = [FEATURE_LABELS.get(c, c.replace("_", " ").title()) for c in cols]
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=names, y=names, zmin=-1, zmax=1, colorscale=scale, xgap=2, ygap=2,
        colorbar=dict(thickness=10, tickfont=dict(color=p["muted"]), outlinewidth=0),
        hovertemplate="%{y} × %{x}<br>r = %{z:.2f}<extra></extra>"))
    fig.update_xaxes(showgrid=False, showline=False, tickangle=-40)
    fig.update_yaxes(showgrid=False, showline=False, autorange="reversed")
    return _layout(fig, height=560, legend=False)


def tier_distribution(tiers: pd.DataFrame, disease_labels: dict[str, str]) -> go.Figure:
    """Stacked bars: patients per alert tier for each condition (status colours + labels)."""
    p = pal()
    fig = go.Figure()
    cats = [disease_labels[c] for c in tiers.columns]
    for upper, name, role, icon in RISK_TIERS:
        counts = [(tiers[c] == name).sum() for c in tiers.columns]
        fig.add_trace(go.Bar(
            y=cats, x=counts, name=f"{icon} {name}", orientation="h",
            marker=dict(color=STATUS_COLORS[role], line=dict(color=_surface(), width=2)),
            hovertemplate=f"%{{y}}<br>{name}: %{{x}} patients<extra></extra>"))
    fig.update_layout(barmode="stack", bargap=0.35)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _layout(fig, height=80 + 55 * len(cats), x_title="Patients")


def _surface() -> str:
    return "#fcfcfb" if pal() is PALETTE["light"] else "#1a1a19"


def scenario_compare(current: dict[str, float], scenario: dict[str, float]) -> go.Figure:
    """Current risk (gray) vs what-if scenario (emphasised) per condition."""
    p = pal()
    names = list(current)
    fig = go.Figure()
    fig.add_trace(go.Bar(y=names, x=[current[n] for n in names], name="Current", orientation="h",
                         marker=dict(color=p["neutral"], cornerradius=4),
                         text=[f"{current[n]:.1%}" for n in names], textposition="outside",
                         textfont=dict(color=p["ink2"]), hovertemplate="%{y}<br>Current %{x:.1%}<extra></extra>"))
    fig.add_trace(go.Bar(y=names, x=[scenario[n] for n in names], name="What-if scenario", orientation="h",
                         marker=dict(color=p["series"][0], cornerradius=4),
                         text=[f"{scenario[n]:.1%}" for n in names], textposition="outside",
                         textfont=dict(color=p["ink2"]), hovertemplate="%{y}<br>Scenario %{x:.1%}<extra></extra>"))
    top = max(list(current.values()) + list(scenario.values()))
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_xaxes(tickformat=".0%", range=[0, max(0.1, top * 1.25)])
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _layout(fig, height=260, x_title="Predicted risk")
