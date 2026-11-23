"""Design system for the presentation app.

Principles (Apple HIG, translated to Streamlit):
- Restraint: no emoji; hierarchy from type weight, size and spacing rather than boxes and colour.
- System font with size-specific tracking: display text tightened (-0.025em), body at 0.
- Hairlines instead of heavy borders; one accent colour; status colours (fraud/legit) reserved
  and always paired with a text label.
- Translucent top bar (material) with content scrolling beneath it.
- Feedback on press; every transition disabled under prefers-reduced-motion, translucency
  removed under prefers-reduced-transparency, borders strengthened under prefers-contrast.
"""
from __future__ import annotations

import html
from pathlib import Path

import altair as alt
import streamlit as st

FONT = ("-apple-system, BlinkMacSystemFont, system-ui, 'SF Pro Text', 'Segoe UI Variable Text', 'Segoe UI', "
        "'Ubuntu Sans', Roboto, 'Helvetica Neue', Arial, sans-serif")

LIGHT = dict(bg="#ffffff", surface="#f5f5f7", raised="#ffffff", text="#1d1d1f", muted="#6e6e73",
             faint="#86868b", hairline="#e5e5ea", hairline_strong="#d2d2d7", accent="#0071e3",
             fraud="#d70015", fraud_bg="#fff1f0", legit="#248a3d", legit_bg="#effaf1",
             header_bg="rgba(255,255,255,0.72)", track="#e8e8ed", grid="#efeff2")
DARK = dict(bg="#000000", surface="#1c1c1e", raised="#161617", text="#f5f5f7", muted="#a1a1a6",
            faint="#86868b", hairline="#2c2c2e", hairline_strong="#3a3a3c", accent="#2997ff",
            fraud="#ff6961", fraud_bg="#2a1414", legit="#30d158", legit_bg="#0f2416",
            header_bg="rgba(0,0,0,0.62)", track="#2c2c2e", grid="#1f1f22")


def tokens() -> dict:
    try:
        mode = st.context.theme.type
    except Exception:
        mode = "light"
    return DARK if mode == "dark" else LIGHT


def inject_css() -> None:
    t = tokens()
    st.html(f"""<style>
:root {{
  --zg-text:{t['text']}; --zg-muted:{t['muted']}; --zg-faint:{t['faint']};
  --zg-surface:{t['surface']}; --zg-raised:{t['raised']}; --zg-bg:{t['bg']};
  --zg-hair:{t['hairline']}; --zg-hair-strong:{t['hairline_strong']}; --zg-accent:{t['accent']};
  --zg-fraud:{t['fraud']}; --zg-fraud-bg:{t['fraud_bg']}; --zg-legit:{t['legit']}; --zg-legit-bg:{t['legit_bg']};
  --zg-track:{t['track']}; --zg-ease:cubic-bezier(0.25, 0.1, 0.25, 1);
}}

/* ---------- Layout & typography ---------- */
[data-testid="stMainBlockContainer"] {{ max-width: 1180px; padding-top: 4.25rem; padding-bottom: 5rem; }}
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ line-height: 1.55; }}
[data-testid="stMarkdownContainer"] li {{ margin-bottom: 0.3rem; }}
h1, h2, h3 {{ color: var(--zg-text); }}
h2 {{ letter-spacing: -0.015em; line-height: 1.2; }}
h3 {{ letter-spacing: -0.01em; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: var(--zg-muted) !important; }}
code {{ font-size: 0.86em; }}

/* Page header: eyebrow, display headline, lede */
.zg-eyebrow {{ font-size: 0.8125rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--zg-accent); margin: 0 0 0.6rem 0; }}
.zg-title {{ font-size: clamp(2.1rem, 3.6vw, 3rem); font-weight: 650; line-height: 1.07; letter-spacing: -0.028em;
  color: var(--zg-text); margin: 0 0 0.9rem 0; max-width: 22ch; text-wrap: balance; }}
.zg-lede {{ font-size: 1.1875rem; line-height: 1.5; letter-spacing: -0.005em; color: var(--zg-muted);
  margin: 0 0 2.25rem 0; max-width: 62ch; }}
.zg-lede b {{ color: var(--zg-text); font-weight: 600; }}

/* Section heading with optional muted lede */
.zg-section {{ margin: 3rem 0 1rem 0; padding-top: 2.25rem; border-top: 1px solid var(--zg-hair); }}
.zg-section h2 {{ font-size: 1.5rem; font-weight: 600; letter-spacing: -0.018em; margin: 0; padding: 0; }}
.zg-section p {{ color: var(--zg-muted); margin: 0.45rem 0 0 0; max-width: 70ch; line-height: 1.5; }}
.zg-section.first {{ border-top: none; padding-top: 0; margin-top: 0.5rem; }}

/* ---------- Stat cells (replace st.metric) ---------- */
.zg-stats {{ display: grid; grid-template-columns: repeat(var(--zg-cols, 4), minmax(0, 1fr));
  border-top: 1px solid var(--zg-hair); border-bottom: 1px solid var(--zg-hair); margin: 0.25rem 0 0.5rem 0; }}
.zg-stat {{ padding: 1.15rem 1.25rem 1.2rem 0; }}
.zg-stat + .zg-stat {{ padding-left: 1.25rem; border-left: 1px solid var(--zg-hair); }}
.zg-stat .k {{ font-size: 0.8125rem; color: var(--zg-muted); margin-bottom: 0.35rem; letter-spacing: 0.005em; }}
.zg-stat .v {{ font-size: 2.125rem; font-weight: 600; letter-spacing: -0.025em; line-height: 1.1;
  color: var(--zg-text); font-variant-numeric: tabular-nums; }}
.zg-stat .v small {{ font-size: 1.25rem; color: var(--zg-faint); font-weight: 500; letter-spacing: -0.01em; }}
.zg-stat .n {{ font-size: 0.8125rem; color: var(--zg-faint); margin-top: 0.35rem; }}
.zg-stat.fraud .v {{ color: var(--zg-fraud); }}
.zg-stat.legit .v {{ color: var(--zg-legit); }}
@media (max-width: 760px) {{
  .zg-stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .zg-stat:nth-child(odd) {{ padding-left: 0; border-left: none; }}
}}

/* ---------- Numbered process steps (replaces an unreadable 7-box diagram) ---------- */
.zg-steps {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.75rem; margin: 0.5rem 0 0.25rem 0; }}
.zg-step {{ background: var(--zg-surface); border-radius: 14px; padding: 0.95rem 1rem 1.05rem 1rem; }}
.zg-step .i {{ font-size: 0.75rem; font-weight: 600; color: var(--zg-faint); font-variant-numeric: tabular-nums;
  letter-spacing: 0.04em; margin-bottom: 0.45rem; }}
.zg-step .t {{ font-size: 0.9375rem; font-weight: 600; letter-spacing: -0.01em; color: var(--zg-text); margin-bottom: 0.3rem; }}
.zg-step .d {{ font-size: 0.8125rem; line-height: 1.45; color: var(--zg-muted); }}
.zg-step.accent {{ box-shadow: inset 0 0 0 1.5px var(--zg-accent); }}
.zg-step.accent .t, .zg-step.accent .i {{ color: var(--zg-accent); }}
.zg-step.optional {{ background: transparent; box-shadow: inset 0 0 0 1px var(--zg-hair-strong); }}

/* ---------- Definition list (facts) ---------- */
.zg-facts {{ margin: 0; padding: 0; }}
.zg-facts > div {{ display: grid; grid-template-columns: 8.5rem 1fr; gap: 1rem; padding: 0.7rem 0;
  border-bottom: 1px solid var(--zg-hair); }}
.zg-facts > div:first-child {{ border-top: 1px solid var(--zg-hair); }}
.zg-facts .dt {{ color: var(--zg-muted); font-size: 0.9375rem; }}
.zg-facts .dd {{ margin: 0; color: var(--zg-text); font-size: 0.9375rem; line-height: 1.45; }}

/* ---------- Quiet note (replaces coloured st.info boxes) ---------- */
.zg-note {{ background: var(--zg-surface); border-radius: 14px; padding: 1rem 1.15rem; color: var(--zg-text);
  font-size: 0.9375rem; line-height: 1.5; }}
.zg-note .t {{ font-weight: 600; margin-bottom: 0.2rem; }}
.zg-note .b {{ color: var(--zg-muted); }}

/* ---------- Status pill: colour + text, never colour alone ---------- */
.zg-pill {{ display: inline-flex; align-items: center; gap: 0.45rem; padding: 0.3rem 0.75rem 0.3rem 0.6rem;
  border-radius: 999px; font-size: 0.875rem; font-weight: 600; letter-spacing: 0.005em; }}
.zg-pill::before {{ content: ""; width: 0.5rem; height: 0.5rem; border-radius: 50%; background: currentColor; }}
.zg-pill.fraud {{ color: var(--zg-fraud); background: var(--zg-fraud-bg); }}
.zg-pill.legit {{ color: var(--zg-legit); background: var(--zg-legit-bg); }}
.zg-pill.neutral {{ color: var(--zg-muted); background: var(--zg-surface); }}

/* ---------- Score bar with threshold tick ---------- */
.zg-score {{ margin: 0.25rem 0 0.25rem 0; }}
.zg-score .num {{ font-size: 3.25rem; font-weight: 600; letter-spacing: -0.035em; line-height: 1;
  font-variant-numeric: tabular-nums; color: var(--zg-text); }}
.zg-score .lbl {{ font-size: 0.8125rem; color: var(--zg-muted); margin-bottom: 0.5rem; }}
.zg-track {{ position: relative; height: 8px; border-radius: 999px; background: var(--zg-track); margin: 1.1rem 0 0.5rem 0; }}
.zg-fill {{ position: absolute; inset: 0 auto 0 0; border-radius: 999px; background: var(--zg-text); }}
.zg-fill.fraud {{ background: var(--zg-fraud); }} .zg-fill.legit {{ background: var(--zg-legit); }}
.zg-tick {{ position: absolute; top: -5px; width: 2px; height: 18px; border-radius: 1px; background: var(--zg-text);
  transform: translateX(-1px); }}
.zg-scale {{ display: flex; justify-content: space-between; font-size: 0.75rem; color: var(--zg-faint);
  font-variant-numeric: tabular-nums; position: relative; height: 1.1rem; }}
.zg-scale .thr {{ position: absolute; white-space: nowrap; color: var(--zg-muted); }}

/* ---------- Verdict rows ---------- */
.zg-verdict {{ display: grid; grid-template-columns: 7.5rem 1fr; row-gap: 0.65rem; align-items: center; margin-top: 1.5rem; }}
.zg-verdict .k {{ color: var(--zg-muted); font-size: 0.9375rem; }}
.zg-outcome {{ margin-top: 1.25rem; font-size: 0.9375rem; line-height: 1.5; color: var(--zg-muted); }}
.zg-outcome b {{ color: var(--zg-text); font-weight: 600; }}

/* ---------- Markdown tables: hairline rows, no grid ---------- */
[data-testid="stMarkdownContainer"] table {{ border-collapse: collapse; width: 100%; font-size: 0.9375rem; }}
[data-testid="stMarkdownContainer"] th {{ text-align: left; font-weight: 600; color: var(--zg-muted);
  font-size: 0.8125rem; letter-spacing: 0.01em; background: transparent; border: none;
  border-bottom: 1px solid var(--zg-hair-strong); padding: 0.55rem 0.9rem 0.55rem 0; }}
[data-testid="stMarkdownContainer"] td {{ border: none; border-bottom: 1px solid var(--zg-hair);
  padding: 0.6rem 0.9rem 0.6rem 0; vertical-align: top; }}
[data-testid="stMarkdownContainer"] tr {{ background: transparent !important; }}

/* ---------- Figures ---------- */
.zg-figcap {{ font-size: 0.875rem; color: var(--zg-muted); line-height: 1.5; margin: 0.4rem 0 1.75rem 0; max-width: 78ch; }}
[data-testid="stImage"] img {{ border-radius: 10px; }}

/* ---------- Translucent top bar (material) with scroll-edge fade, no hard divider ---------- */
[data-testid="stHeader"] {{ background: {t['header_bg']}; backdrop-filter: saturate(180%) blur(20px);
  -webkit-backdrop-filter: saturate(180%) blur(20px); box-shadow: none; }}
[data-testid="stDecoration"] {{ display: none; }}

/* ---------- Sidebar ---------- */
[data-testid="stSidebarHeader"] {{ padding-bottom: 0.5rem; }}
[data-testid="stSidebarNavLink"] {{ border-radius: 8px; transition: background-color 150ms var(--zg-ease); }}
[data-testid="stSidebarNavLink"] span {{ font-size: 0.9375rem; letter-spacing: -0.005em; }}
.zg-team {{ font-size: 0.8125rem; line-height: 1.5; color: var(--zg-muted); }}
.zg-team .h {{ font-size: 0.75rem; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--zg-faint); margin-bottom: 0.5rem; }}
.zg-team .r {{ display: flex; justify-content: space-between; gap: 0.75rem; padding: 0.3rem 0; }}
.zg-team .r span:first-child {{ color: var(--zg-text); }}
.zg-team .r span:last-child {{ font-variant-numeric: tabular-nums; }}

/* ---------- Controls: feedback on press ---------- */
.stButton button {{ font-weight: 500; letter-spacing: -0.005em; padding-left: 1.1rem; padding-right: 1.1rem;
  transition: transform 100ms var(--zg-ease), background-color 150ms var(--zg-ease), border-color 150ms var(--zg-ease); }}
.stButton button:active {{ transform: scale(0.97); }}
[data-baseweb="tab-list"] {{ gap: 1.5rem; }}
[data-baseweb="tab"] {{ font-size: 0.9375rem; padding-left: 0; padding-right: 0; }}
[data-testid="stExpander"] details {{ border-color: var(--zg-hair); }}
[data-testid="stExpander"] summary {{ font-size: 0.9375rem; }}

/* ---------- Accessibility preferences ---------- */
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ transition: none !important; animation: none !important; }}
  .stButton button:active {{ transform: none; }}
}}
@media (prefers-reduced-transparency: reduce) {{
  [data-testid="stHeader"] {{ background: var(--zg-bg); backdrop-filter: none; -webkit-backdrop-filter: none; }}
}}
@media (prefers-contrast: more) {{
  :root {{ --zg-hair: var(--zg-hair-strong); --zg-muted: var(--zg-text); }}
}}
</style>""")


# ----------------------------------------------------------------------------- components
def _h(s) -> str:
    return html.escape(str(s))


def header(eyebrow: str, title: str, lede: str | None = None) -> None:
    """Page header. ``lede`` may contain trusted inline <b> markup."""
    st.html(f'<div class="zg-eyebrow">{_h(eyebrow)}</div><h1 class="zg-title">{_h(title)}</h1>'
            + (f'<p class="zg-lede">{lede}</p>' if lede else ""))


def section(title: str, lede: str | None = None, first: bool = False) -> None:
    st.html(f'<div class="zg-section{" first" if first else ""}"><h2>{_h(title)}</h2>'
            + (f"<p>{lede}</p>" if lede else "") + "</div>")


def stats(items: list[tuple], cols: int | None = None) -> None:
    """items: (label, value, note=None, tone=None). Value may contain a trusted <small> suffix."""
    cells = []
    for it in items:
        label, value, note, tone = (list(it) + [None, None])[:4]
        cells.append(f'<div class="zg-stat {tone or ""}"><div class="k">{_h(label)}</div>'
                     f'<div class="v">{value}</div>' + (f'<div class="n">{_h(note)}</div>' if note else "") + "</div>")
    st.html(f'<div class="zg-stats" style="--zg-cols:{cols or len(items)}">{"".join(cells)}</div>')


def facts(rows: list[tuple[str, str]]) -> None:
    """Definition list; values may contain trusted inline markup."""
    st.html('<div class="zg-facts">'
            + "".join(f'<div><span class="dt">{_h(k)}</span><span class="dd">{v}</span></div>' for k, v in rows)
            + "</div>")


def steps(items: list[tuple]) -> None:
    """items: (title, detail, kind=None) with kind in {None, "accent", "optional"}; detail may hold trusted markup."""
    cells = []
    for n, it in enumerate(items, 1):
        title, detail, kind = (list(it) + [None])[:3]
        cells.append(f'<div class="zg-step {kind or ""}"><div class="i">{n:02d}</div>'
                     f'<div class="t">{_h(title)}</div><div class="d">{detail}</div></div>')
    st.html(f'<div class="zg-steps">{"".join(cells)}</div>')


def note(title: str, body: str) -> None:
    st.html(f'<div class="zg-note"><div class="t">{_h(title)}</div><div class="b">{body}</div></div>')


def pill(text: str, tone: str = "neutral") -> str:
    return f'<span class="zg-pill {tone}">{_h(text)}</span>'


def score_bar(p: float, thr: float, label: str = "Fraud score") -> None:
    tone = "fraud" if p >= thr else "legit"
    st.html(f'<div class="zg-score"><div class="lbl">{_h(label)}</div><div class="num">{p:.4f}</div>'
            f'<div class="zg-track"><div class="zg-fill {tone}" style="width:{max(min(p, 1), 0) * 100:.2f}%"></div>'
            f'<div class="zg-tick" style="left:{thr * 100:.2f}%" title="Alert threshold {thr:.4f}"></div></div>'
            # Threshold label anchored at its tick, opening towards the side with more room
            f'<div class="zg-scale"><span class="thr" style="left:{thr * 100:.2f}%;'
            f'transform:translateX({"-6px" if thr < 0.5 else "calc(-100% + 6px)"})">'
            f'Alert threshold {thr:.3f}</span></div></div>')


def figure(path: Path, caption: str | None = None, missing_hint: str = "Run `notebooks/phase2/06_evaluation.ipynb`.") -> None:
    if path.exists():
        st.image(str(path), width="stretch")
        if caption:
            st.html(f'<p class="zg-figcap">{caption}</p>')
    else:
        st.caption(f"Figure `{path.name}` not found. {missing_hint}")


ASSETS = Path(__file__).parent / "assets"


def logo() -> None:
    """Wordmark at the top of the sidebar (shield mark alone when the sidebar is collapsed)."""
    mode = "dark" if tokens() is DARK else "light"
    st.logo(str(ASSETS / f"wordmark-{mode}.svg"), size="large", icon_image=str(ASSETS / f"mark-{mode}.svg"))


def sidebar_team(members: list[tuple[str, str]]) -> None:
    rows = "".join(f'<div class="r"><span>{_h(n)}</span><span>{_h(r)}</span></div>' for n, r in members)
    st.html(f'<div class="zg-team"><div class="h">Team</div>{rows}</div>')


# ----------------------------------------------------------------------------- charts
def style_chart(chart: alt.TopLevelMixin, height: int | None = None):
    """Quiet chart chrome: system font, no axis domain lines, faint grid, transparent background."""
    t = tokens()
    if height is not None:
        chart = chart.properties(height=height)
    return (chart.configure(background="transparent", font=FONT)
            .configure_view(stroke=None)
            .configure_axis(labelColor=t["muted"], titleColor=t["muted"], gridColor=t["grid"], domain=False,
                            tickColor=t["hairline"], labelFontSize=12, titleFontSize=12, titleFontWeight=500,
                            labelPadding=6, titlePadding=10)
            .configure_legend(labelColor=t["muted"], titleColor=t["muted"], labelFontSize=12, symbolType="circle",
                              symbolSize=70, orient="top", title=None)
            .configure_title(color=t["text"], fontSize=14, fontWeight=600, anchor="start", offset=12)
            .configure_text(color=t["text"]))


def show_chart(chart, height: int | None = None) -> None:
    st.altair_chart(style_chart(chart, height), theme=None, width="stretch")
