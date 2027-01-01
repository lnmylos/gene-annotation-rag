"""Script to create the dumbbell plot"""

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from chart_style import (
    CHART_WIDTH,
    FONT_BASE,
    FONT_PANEL,
    FONT_TICK,
    SITE_GRID,
    SITE_LAYOUT,
)

# question: (MiniLM yes, MedCPT yes, MiniLM yes+partial, MedCPT yes+partial)
data = {
    "JAK2 in polycythemia vera": (10, 10, 10, 10),
    "IDH1 in glioma": (10, 10, 10, 10),
    "RUNX1 in familial platelet disorder": (10, 10, 10, 10),
    "IDH2 in AML metabolism": (9, 7, 10, 10),
    "TET2 in MDS": (9, 6, 10, 9),
    "DNMT3A in AML": (8, 7, 8, 9),
    "ASXL1 in CMML": (5, 7, 10, 9),
    "CEBPA in AML prognosis": (0, 9, 0, 9),
    "CRISPR screens in DNMT3A-mutant AML": (0, 1, 10, 6),
    "Single-cell RNA-seq in TET2-mutant hematopoiesis": (0, 0, 8, 8),
}
questions = list(data)
GREEN, PURPLE = "#58C99B", "#A069F5"

fig = make_subplots(
    cols=2,
    shared_yaxes=True,
    horizontal_spacing=0.05,
    subplot_titles=("Yes", "Yes + partial"),
)
for col, (i, j) in enumerate([(0, 1), (2, 3)], start=1):
    mini = [data[q][i] for q in questions]
    med = [data[q][j] for q in questions]
    # line between the two models
    for q, a, b in zip(questions, mini, med):
        fig.add_trace(
            go.Scatter(
                x=[a, b],
                y=[q, q],
                mode="lines",
                line=dict(color="#CDBFD0", width=4),
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=col,
        )
    # the MiniLM dot is larger, so both stay visible when overlapping
    for name, x, color, size in [
        ("MiniLM", mini, GREEN, 15),
        ("MedCPT", med, PURPLE, 11),
    ]:
        fig.add_trace(
            go.Scatter(
                x=x,
                y=questions,
                mode="markers",
                name=name,
                marker=dict(
                    color=color,
                    size=size,
                    opacity=1,
                ),
                legendgroup=name,
                showlegend=col == 1,
            ),
            row=1,
            col=col,
        )

fig.update_xaxes(
    range=[-0.7, 10.7],
    dtick=2,
    gridcolor=SITE_GRID,
    zeroline=False,
    tickfont_size=FONT_TICK,
)
fig.update_yaxes(
    autorange="reversed",
    showgrid=False,
)
fig.update_annotations(font_size=FONT_PANEL)  # subplot titles
fig.update_layout(**SITE_LAYOUT)
fig.update_layout(
    title_text="How many correct papers per question per model?",
    font_size=FONT_BASE,
    legend=dict(
        orientation="h",
        x=1,
        xanchor="right",
        y=1.08,
        yanchor="bottom",
    ),
    width=CHART_WIDTH,
    height=480,
    margin=dict(
        l=20,
        r=24,
        t=100,
        b=40,
    ),
)
fig.update_layout(
    xaxis_linecolor="rgba(0,0,0,0)",
    yaxis_linecolor="rgba(0,0,0,0)",
)
fig.write_image("precision_dumbbell.png", scale=2)
fig.write_image("precision_dumbbell.svg")
