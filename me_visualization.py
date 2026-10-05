"""Plotly-Abbildungen der MAP-Elites-Demo: Archiv-Karte (Qualität je Zelle), Bündel der Elite-Fahrten, Verläufe von Abdeckung und QD-Score, Vergleich der Verfahren über die drei Fälle, QD-Score über der Zahl der Evaluationen,
Erfolgsquote im Langlauf mit Konfidenzintervall. Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht zoomen. Das Raster `grid[i, j]` wird mit i als x-Achse gezeichnet."""

import numpy as np
import plotly.graph_objects as go

import me_constants as C
import me_evaluation as E
import me_search as S

WALL_COLOR = "#3a3f47"
EMPTY_COLOR = "#e4e7ec"
START_COLOR, GOAL_COLOR, PATH_COLOR = "#54a24b", "#e45756", "#4c78a8"
ME_COLOR, BASE_COLOR = "#2ca25f", "#4c78a8"
METHOD_COLORS = {"me1": "#006d2c", "me2": "#2ca25f", "me4": "#99d8c9", "random": "#9a9a9a", "novelty": "#4c78a8", "fitness": "#e45756"}


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height, legend_y=-0.25, top=10):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=top, b=10), legend=dict(orientation="h", y=legend_y), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def _arena_axes(fig):
    """Beide Achsen 0 bis N mit gleichem Maßstab (quadratische Zellen), Zeichenfläche passt sich der kleineren Seite an (constrain=domain)."""
    fig.update_xaxes(range=[0, C.N], showgrid=False, zeroline=False, title_text="x (Zellen)", constrain="domain")
    fig.update_yaxes(range=[0, C.N], showgrid=False, zeroline=False, title_text="y (Zellen)", scaleanchor="x", scaleratio=1, constrain="domain")


def _walls(fig, grid):
    z = np.where(grid, 1.0, np.nan)
    fig.add_trace(go.Heatmap(z=z.T, x0=0.5, dx=1, y0=0.5, dy=1, zmin=0, zmax=1, colorscale=[[0, WALL_COLOR], [1, WALL_COLOR]], showscale=False, hoverinfo="skip", xgap=0, ygap=0))


def _markers(fig):
    fig.add_trace(go.Scatter(x=[C.START[0]], y=[C.START[1]], mode="markers", marker=dict(color=START_COLOR, size=12, symbol="square", line=dict(color="white", width=1.5)), name="Start"))
    fig.add_trace(go.Scatter(x=[C.GOAL[0]], y=[C.GOAL[1]], mode="markers", marker=dict(color=GOAL_COLOR, size=15, symbol="star", line=dict(color="white", width=1.5)), name="Ziel"))
    fig.add_shape(type="circle", xref="x", yref="y", x0=C.GOAL[0] - C.SUCCESS_RADIUS, x1=C.GOAL[0] + C.SUCCESS_RADIUS, y0=C.GOAL[1] - C.SUCCESS_RADIUS, y1=C.GOAL[1] + C.SUCCESS_RADIUS,
                  line=dict(color=GOAL_COLOR, dash="dot", width=1.5))


def build_archive_map(grid, quality, b):
    """Archiv-Karte: jede Zelle der Kantenlänge b zeigt die Direktheit ihres Elites (hell = direkter); leere Zellen sind grau, Wände dunkel (in der Auflösung des Labyrinths darübergelegt)."""
    z = np.where(quality >= 0, quality, np.nan)
    fig = go.Figure(go.Heatmap(z=z.T, x0=b / 2, dx=b, y0=b / 2, dy=b, zmin=0, zmax=1, colorscale="Viridis", xgap=1 if b > 1 else 0, ygap=1 if b > 1 else 0, hoverinfo="skip",
                               colorbar=dict(title=dict(text="Direktheit des Elites", side="top"), orientation="h", thickness=10, len=0.9, y=-0.2, yanchor="top")))
    _walls(fig, grid)
    _markers(fig)
    _arena_axes(fig)
    fig.update_layout(plot_bgcolor=EMPTY_COLOR)
    return _base(fig, 470, legend_y=-0.55, top=0)


def build_paths_figure(grid, tracks, quality):
    """Bündel der Elite-Fahrten (eine dünne Linie je belegter Zelle); Endpunkte nach Direktheit gefärbt."""
    xs, ys = [], []
    for t in tracks:
        xs += list(t[:, 0]) + [None]
        ys += list(t[:, 1]) + [None]
    fig = go.Figure()
    _walls(fig, grid)
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=PATH_COLOR, width=1), opacity=0.3, name="Fahrten der Elites", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=tracks[:, -1, 0], y=tracks[:, -1, 1], mode="markers", name="Endpunkte der Elites", hoverinfo="skip",
                             marker=dict(color=quality, colorscale="Viridis", cmin=0, cmax=1, size=5, line=dict(color="white", width=0.4))))
    _markers(fig)
    _arena_axes(fig)
    return _base(fig, 470, legend_y=-0.3, top=0)


def _pair_curve(me_y, base_y, base_key, y_title, tickformat=None, y_range=None, me_label=None):
    gens = list(range(1, len(me_y) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=gens, y=me_y, mode="lines", line=dict(color=ME_COLOR, width=2.5), name=me_label or "MAP-Elites"))
    fig.add_trace(go.Scatter(x=gens, y=base_y, mode="lines", line=dict(color=METHOD_COLORS[base_key], width=2.5), name=C.METHOD_LABELS[base_key] + " (nachträgliches Archiv)"))
    fig.update_xaxes(title_text="Generation")
    fig.update_yaxes(title_text=y_title, rangemode="tozero", tickformat=tickformat, range=y_range)
    return _base(fig, 320, legend_y=-0.35)


def build_coverage_curve(me_cov, base_cov, base_key, total):
    """Anteil der Archivzellen mit freier Fläche, die belegt sind, über den Generationen: MAP-Elites gegen ein Vergleichsverfahren mit nachträglichem Archiv."""
    return _pair_curve([c / total for c in me_cov], [c / total for c in base_cov], base_key, "belegte Zellen (Anteil)", tickformat=".0%", y_range=[0, 1.03])


def build_qd_curve(me_qd, base_qd, base_key):
    """QD-Score (Summe der Direktheit über die belegten Zellen) über den Generationen: MAP-Elites gegen ein Vergleichsverfahren mit nachträglichem Archiv."""
    return _pair_curve(me_qd, base_qd, base_key, "QD-Score")


def _mean_sd(values):
    return float(np.mean(values)), float(np.std(values, ddof=1))


def build_grouped_chart(pre, b, kind):
    """Mittlere Abdeckung (Anteil der Zellen, kind='coverage') oder mittlerer QD-Score (kind='qd') je Fall und Verfahren bei Zellgröße b, Fehlerbalken = Standardabweichung über die Läufe."""
    fig = go.Figure()
    cases = list(C.CASES)
    for m in C.METHODS:
        means, sds = [], []
        for case in cases:
            cell = E.study_cell(pre, case, m)
            vals = np.array(cell["coverage"][str(b)], float) / pre["cases"][case]["totals"][str(b)] if kind == "coverage" else np.array(cell["qd"][str(b)], float)
            mu, sd = _mean_sd(vals)
            means.append(mu)
            sds.append(sd)
        fig.add_trace(go.Bar(x=[C.CASE_LABELS[c] for c in cases], y=means, name=C.METHOD_LABELS[m], marker_color=METHOD_COLORS[m], error_y=dict(type="data", array=sds, color="#555", thickness=1)))
    fig.update_layout(barmode="group")
    if kind == "coverage":
        fig.update_yaxes(title_text="belegte Zellen (Anteil, Mittel ± Standardabweichung)", tickformat=".0%", range=[0, 1.1])
    else:
        fig.update_yaxes(title_text="QD-Score (Mittel ± Standardabweichung)", rangemode="tozero")
    return _base(fig, 380, legend_y=-0.35)


def build_study_curve(pre, case, b):
    """Mittlerer QD-Score über den Evaluationen im gewählten Fall bei Zellgröße b, ein Linienzug je Verfahren."""
    fig = go.Figure()
    for m in C.METHODS:
        curve = E.study_cell(pre, case, m)["mean_qd"][str(b)]
        fig.add_trace(go.Scatter(x=[(i + 1) * C.POP for i in range(len(curve))], y=curve, mode="lines", line=dict(color=METHOD_COLORS[m], width=2.5), name=C.METHOD_LABELS[m]))
    fig.update_xaxes(title_text="Evaluationen")
    fig.update_yaxes(title_text="mittlerer QD-Score", rangemode="tozero")
    return _base(fig, 340, legend_y=-0.4)


def build_long_chart(pre):
    """Stufe 4 mit 300 Schritten: Erfolgsquote je Verfahren (100 Läufe) mit 95-%-Wilson-Intervall; Beschriftung: erfolgreiche Läufe von 100."""
    n = pre["cases"]["l4long"]["seeds"]
    succ = {m: E.success_count(E.study_cell(pre, "l4long", m)["runs"]) for m in C.METHODS}
    lo_hi = {m: E.wilson(succ[m], n) for m in C.METHODS}
    fig = go.Figure(go.Bar(y=[C.METHOD_LABELS[m] for m in C.METHODS], x=[succ[m] / n for m in C.METHODS], orientation="h", marker_color=[METHOD_COLORS[m] for m in C.METHODS],
                           error_x=dict(type="data", symmetric=False, array=[lo_hi[m][1] - succ[m] / n for m in C.METHODS], arrayminus=[succ[m] / n - lo_hi[m][0] for m in C.METHODS], color="#555"),
                           text=[f"{succ[m]} von {n}" for m in C.METHODS], textposition="outside", cliponaxis=False))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Anteil erfolgreicher Läufe (Balken) mit 95-%-Intervall", tickformat=".0%", range=[0, max(lo_hi[m][1] for m in C.METHODS) * 1.35 + 0.01])
    return _base(fig, 330)
