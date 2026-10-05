"""Abbildungen: gesperrte Achsen, Spuren, Beschriftungen, Farben, Fehlerbalken."""

import numpy as np
import pytest

import me_constants as C
import me_evaluation as E
import me_maze as M
import me_visualization as V

PRE = E.load_precomputed()


def _locked(fig):
    return all(ax.fixedrange for ax in fig.select_xaxes()) and all(ax.fixedrange for ax in fig.select_yaxes())


def test_all_charts_lock_their_axes():
    grid = M.make_maze(3)
    (me, q1, t1, _), (cmp_, q2, t2, _) = E.live_pair(3, 10, 1, 2, "novelty")
    figs = [V.build_archive_map(grid, me.archive_q, 2), V.build_archive_map(grid, cmp_.archive_q, 2), V.build_paths_figure(grid, t1, q1), V.build_paths_figure(grid, t2, q2),
            V.build_coverage_curve(me.coverage[2], cmp_.coverage[2], "novelty", me.totals[2]), V.build_qd_curve(me.qd_score[2], cmp_.qd_score[2], "random"),
            *[V.build_grouped_chart(PRE, b, k) for b in C.CELL_SIZES for k in ("coverage", "qd")], *[V.build_study_curve(PRE, case, 2) for case in C.CASES], V.build_long_chart(PRE)]
    assert all(_locked(f) for f in figs)


@pytest.mark.parametrize("cell", C.CELL_SIZES)
def test_archive_map_shows_the_quality_of_filled_cells_and_leaves_empty_cells_out(cell):
    grid = M.make_maze(3)
    (me, _, _, _), _ = E.live_pair(3, 10, 1, cell, "novelty")
    fig = V.build_archive_map(grid, me.archive_q, cell)
    heat = fig.data[0]
    z = np.array(heat.z).T
    assert heat.dx == cell and heat.x0 == cell / 2 and np.isnan(z[me.archive_q < 0]).all() and (z[me.archive_q >= 0] == me.archive_q[me.archive_q >= 0]).all()
    walls = np.array(fig.data[1].z).T
    assert (walls[grid] == 1.0).all() and np.isnan(walls[~grid]).all()


def test_paths_figure_has_one_line_per_elite_and_one_end_marker_each():
    grid = M.make_maze(3)
    _, (cmp_, q, tracks, _) = E.live_pair(3, 10, 1, 2, "random")
    fig = V.build_paths_figure(grid, tracks, q)
    lines = next(t for t in fig.data if t.name == "Fahrten der Elites")
    ends = next(t for t in fig.data if t.name == "Endpunkte der Elites")
    assert len(ends.x) == len(q) == cmp_.coverage[2][-1] and sum(1 for v in lines.x if v is None) == len(q) and list(ends.marker.color) == list(q)


def test_pair_curves_name_both_methods_and_the_colors_are_fixed():
    fig = V.build_qd_curve([1.0, 2.0], [0.5, 1.0], "novelty")
    assert [t.name for t in fig.data] == ["MAP-Elites", "Novelty-Suche (nachträgliches Archiv)"] and fig.data[0].line.color == V.ME_COLOR and fig.data[1].line.color == V.METHOD_COLORS["novelty"]
    cov = V.build_coverage_curve([10, 20], [5, 10], "fitness", 40)
    assert list(cov.data[0].y) == [0.25, 0.5] and list(cov.data[1].y) == [0.125, 0.25]


def test_grouped_chart_has_one_series_per_method_and_error_bars_equal_the_standard_deviation():
    fig = V.build_grouped_chart(PRE, 2, "qd")
    assert [t.name for t in fig.data] == [C.METHOD_LABELS[m] for m in C.METHODS] and all(len(t.x) == 3 for t in fig.data)
    me2 = fig.data[C.METHODS.index("me2")]
    vals = np.array(E.study_cell(PRE, "l3", "me2")["qd"]["2"])
    assert me2.y[0] == pytest.approx(vals.mean()) and me2.error_y.array[0] == pytest.approx(vals.std(ddof=1))
    cov = V.build_grouped_chart(PRE, 2, "coverage")
    assert cov.data[C.METHODS.index("novelty")].y[0] == pytest.approx(1.0)


def test_study_curve_has_one_line_per_method_over_the_evaluations():
    fig = V.build_study_curve(PRE, "l3", 2)
    assert [t.name for t in fig.data] == [C.METHOD_LABELS[m] for m in C.METHODS] and fig.data[0].x[0] == C.POP and fig.data[0].x[-1] == C.STUDY_BUDGET


def test_long_chart_has_a_wilson_interval_for_every_method():
    bars = V.build_long_chart(PRE).data[0]
    assert len(bars.y) == 6 and bars.text[C.METHODS.index("novelty")] == "11 von 100" and bars.text[C.METHODS.index("me1")] == "1 von 100"
    lo, hi = E.wilson(11, 100)
    i = C.METHODS.index("novelty")
    assert bars.error_x.array[i] == pytest.approx(hi - 0.11) and bars.error_x.arrayminus[i] == pytest.approx(0.11 - lo)
