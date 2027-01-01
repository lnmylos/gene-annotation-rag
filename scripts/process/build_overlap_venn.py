"""Script to make the venn diagram plot"""

from math import acos, pi, sqrt

import plotly.graph_objects as go

from chart_style import CHART_WIDTH, FONT_BASE, SITE_LAYOUT

# relevant papers (yes + partial) in the top 10, summed over the 10 questions
MINILM, MEDCPT, BOTH = 86, 90, 16
GREEN, PURPLE = "#58C99B", "#A069F5"

# circle areas are proportional to the counts
r1, r2 = sqrt(MINILM / pi), sqrt(MEDCPT / pi)


def overlap(d):
    a = r1**2 * acos((d**2 + r1**2 - r2**2) / (2 * d * r1))
    b = r2**2 * acos((d**2 + r2**2 - r1**2) / (2 * d * r2))
    c = sqrt((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)) / 2
    return a + b - c


# find the distance between centres that gives the right overlap area
lo, hi = abs(r1 - r2) + 1e-9, r1 + r2 - 1e-9
for _ in range(100):
    d = (lo + hi) / 2
    lo, hi = (d, hi) if overlap(d) > BOTH else (lo, d)

fig = go.Figure()
for x, r, color in [(0, r1, GREEN), (d, r2, PURPLE)]:
    fig.add_shape(
        type="circle",
        x0=x - r,
        x1=x + r,
        y0=-r,
        y1=r,
        fillcolor=color,
        opacity=0.5,
        line=dict(color=color, width=3),
    )

left, right = -r1, d + r2
mid_l, mid_r = d - r2, r1  # edges of the overlap
labels = [
    ((left + mid_l) / 2, MINILM - BOTH, "only MiniLM"),
    ((mid_l + mid_r) / 2, BOTH, "both"),
    ((mid_r + right) / 2, MEDCPT - BOTH, "only MedCPT"),
]
for x, n, text in labels:
    fig.add_annotation(
        x=x,
        y=0,
        showarrow=False,
        text=f"<b style='font-size:28px'>{n}</b><br>{text}",
    )
for x, name, n in [(0, "MiniLM", MINILM), (d, "MedCPT", MEDCPT)]:
    fig.add_annotation(
        x=x,
        y=max(r1, r2) + 0.7,
        showarrow=False,
        text=f"<b>{name}</b> ({n})",
        font=dict(size=15),
    )

fig.update_xaxes(visible=False, range=[left - 0.5, right + 0.5])
fig.update_yaxes(visible=False, range=[-r2 - 0.5, r2 + 1.5], scaleanchor="x")
fig.update_layout(**SITE_LAYOUT)
fig.update_layout(
    title_text="How many papers are shared by the two models?",
    font_size=FONT_BASE,
    width=CHART_WIDTH,
    height=500,
    margin=dict(l=20, r=24, t=60, b=20),
)
fig.write_image("overlap_venn.png", scale=2)
fig.write_image("overlap_venn.svg")
