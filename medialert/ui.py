"""Small presentation helpers shared by the pages."""
from __future__ import annotations

import html

import streamlit as st

from .config import DISEASES, STATUS_COLORS
from .risk import Tier

DISCLAIMER = ("MediAlert is a research and educational prototype trained on a **synthetic** cohort. "
              "It is not a medical device and must not be used for diagnosis or treatment decisions.")

_CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1280px;}
.ma-hero h1 {font-size: 2.3rem; margin-bottom: .1rem; letter-spacing: -0.01em;}
.ma-hero p {font-size: 1.08rem; opacity: .78; margin-top: 0;}
.ma-card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 16px 18px 14px;
          height: 100%; background: rgba(128,128,128,.04);}
.ma-card .ma-title {font-weight: 600; font-size: 1.02rem;}
.ma-card .ma-sub {font-size: .82rem; opacity: .65; margin-bottom: 6px;}
.ma-card .ma-value {font-size: 2.4rem; font-weight: 650; line-height: 1.1; margin: 4px 0 8px;}
.ma-card .ma-foot {font-size: .82rem; opacity: .7; margin-top: 8px;}
.ma-chip {display: inline-flex; align-items: center; gap: 6px; border-radius: 999px; padding: 2px 10px 2px 8px;
          font-size: .85rem; font-weight: 600;}
.ma-dot {width: 9px; height: 9px; border-radius: 50%; display: inline-block;}
.ma-flag {border-left: 4px solid; padding: 6px 12px; margin: 6px 0; border-radius: 4px;
          background: rgba(128,128,128,.05);}
.ma-flag b {font-weight: 600;}
.ma-step {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 14px 16px; height: 100%;}
.ma-step .n {font-size: .78rem; font-weight: 700; letter-spacing: .06em; opacity: .55; text-transform: uppercase;}
.ma-step .t {font-weight: 600; margin: 2px 0 4px;}
.ma-step .d {font-size: .88rem; opacity: .75;}
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def _tint(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def tier_chip(tier: Tier) -> str:
    color = STATUS_COLORS[tier.role]
    return (f'<span class="ma-chip" style="background:{_tint(color, .16)}">'
            f'<span class="ma-dot" style="background:{color}"></span>{tier.icon} {tier.name} risk</span>')


def risk_card(disease: str, prob: float, tier: Tier, baseline: float, model_name: str) -> str:
    d = DISEASES[disease]
    ratio = prob / baseline if baseline else 0
    compare = f"{ratio:.1f}× the cohort average ({baseline:.0%})"
    return (f'<div class="ma-card" style="border-top: 4px solid {STATUS_COLORS[tier.role]}">'
            f'<div class="ma-title">{d["icon"]} {html.escape(d["label"])}</div>'
            f'<div class="ma-sub">{d["horizon"]}</div>'
            f'<div class="ma-value">{prob:.1%}</div>{tier_chip(tier)}'
            f'<div class="ma-foot">{compare}<br>Model: {html.escape(model_name)}</div></div>')


def flag_html(severity: str, title: str, detail: str) -> str:
    icon = {"critical": "🚨", "serious": "🔶", "warning": "⚠️"}[severity]
    return (f'<div class="ma-flag" style="border-color:{STATUS_COLORS[severity]}">{icon} <b>{html.escape(title)}</b>'
            f' — {html.escape(detail)}</div>')


def step_card(n: int, title: str, desc: str) -> str:
    return (f'<div class="ma-step"><div class="n">Step {n}</div><div class="t">{html.escape(title)}</div>'
            f'<div class="d">{html.escape(desc)}</div></div>')


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.caption(subtitle)


def plot(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, theme=None, key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})
