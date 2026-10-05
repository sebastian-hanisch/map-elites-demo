"""Auswertung: Täuschungsmaße je Stufe, Lösbarkeit, Live-Paar, Hilfsfunktionen der Studie (Konfidenzintervall, Fisher, Mann-Whitney), Vollständigkeit und Stimmigkeit der vorgerechneten Datei (inklusive Neurechnung einzelner Läufe)."""

import numpy as np
import pytest
from scipy.stats import fisher_exact, mannwhitneyu

import me_constants as C
import me_evaluation as E
import me_maze as M
import me_search as S

PRE = E.load_precomputed()


def test_level_metrics_by_hand():
    m0, m3 = E.level_metrics(0), E.level_metrics(3)
    assert m0["path"] == 17 and m0["straight"] == pytest.approx(17.0) and m0["detour"] == pytest.approx(1.0) and m0["minima"] == 0 and m0["trap"] is None and m0["free"] == 22 * 22
    assert m3["path"] == 49 and m3["detour"] == pytest.approx(49 / 17) and m3["minima"] == 1 and m3["trap"] == pytest.approx(9.0) and m3["free"] == 22 * 22 - 19


@pytest.mark.parametrize("level", list(C.LEVELS))
def test_every_level_is_solvable_within_the_step_budget(level):
    dist, steps = E.solvability(level)
    assert dist < 0.5 and steps <= C.STEPS


def test_live_pair_runs_map_elites_and_the_comparator_from_the_same_start_with_the_same_cell_size():
    (me, q1, t1, c1), (cmp_, q2, t2, c2) = E.live_pair(2, 12, 5, 2, "novelty")
    assert me.archive_cell == cmp_.archive_cell == 2 and len(q1) == me.coverage[2][-1] and len(q2) == cmp_.coverage[2][-1]
    assert t1.shape == (len(q1), C.STEPS + 1, 2) and t2.shape == (len(q2), C.STEPS + 1, 2) and c1.shape == (len(q1), 2)
    assert me.totals == cmp_.totals


def test_success_helpers_by_hand():
    runs = [100, None, 500, 50, None]
    assert E.success_count(runs) == 3 and E.success_count(runs, 100) == 2 and E.success_count(runs, 10) == 0
    assert E.median_solved(runs) == 100.0 and E.median_solved([None, None]) is None and E.median_solved([10, 20]) == 15.0


def test_wilson_interval_by_hand_and_at_the_borders():
    lo, hi = E.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    lo0, hi0 = E.wilson(0, 20)
    assert lo0 == 0.0 and hi0 == pytest.approx(0.1611, abs=1e-3)
    lo1, hi1 = E.wilson(20, 20)
    assert hi1 == 1.0 and lo1 == pytest.approx(0.8389, abs=1e-3)


def test_fisher_and_mann_whitney_agree_with_scipy():
    a, b = [1] * 11 + [None] * 89, [1] * 2 + [None] * 98
    assert E.fisher_p(a, b) == pytest.approx(fisher_exact([[11, 89], [2, 98]])[1]) and E.fisher_p(a, a) == pytest.approx(1.0)
    x, y = [1.0, 2.0, 3.0, 4.0, 5.0], [3.5, 4.5, 5.5, 6.5, 7.5]
    assert E.mannwhitney_p(x, y) == pytest.approx(mannwhitneyu(x, y, alternative="two-sided").pvalue) and E.mannwhitney_p(x, x) == pytest.approx(1.0)


def test_the_study_covers_every_case_and_every_method():
    assert set(PRE["cases"]) == set(C.CASES) and PRE["budget"] == C.STUDY_BUDGET
    for case, (level, steps, seeds) in C.CASES.items():
        info = E.case_info(PRE, case)
        assert (info["level"], info["steps"], info["seeds"]) == (level, steps, seeds) and set(info["methods"]) == set(C.METHODS)
        for m in C.METHODS:
            c = E.study_cell(PRE, case, m)
            assert len(c["runs"]) == len(c["progress"]) == len(c["best_quality"]) == seeds
            for b in C.CELL_SIZES:
                assert len(c["coverage"][str(b)]) == len(c["qd"][str(b)]) == seeds and len(c["mean_coverage"][str(b)]) == len(c["mean_qd"][str(b)]) == C.STUDY_GENS
                assert max(c["coverage"][str(b)]) <= info["totals"][str(b)] and min(c["qd"][str(b)]) >= 0
            assert all(r is None or 1 <= r <= C.STUDY_BUDGET for r in c["runs"]) and all(0.0 <= q <= 1.0 for q in c["best_quality"])


def test_the_stored_level_metrics_equal_the_exact_ones():
    for case in C.CASES:
        stored, fresh = E.case_info(PRE, case)["metrics"], E.level_metrics(C.CASES[case][0])
        for key in ("path", "straight", "detour", "fdc", "minima", "free"):
            assert stored[key] == pytest.approx(fresh[key])
        assert stored["trap"] == pytest.approx(fresh["trap"])


@pytest.mark.parametrize("case,method,seed", [("l3", "me2", 0), ("l3", "me1", 3), ("l3", "me4", 5), ("l3", "random", 2), ("l3", "novelty", 7), ("l3", "fitness", 1), ("l4", "me2", 4)])
def test_a_study_run_is_reproduced_by_a_fresh_run_with_the_same_seed(case, method, seed):
    """Gespeicherte Zahl der Evaluationen bis zum Erfolg, Restweg, beste Direktheit, Abdeckung und QD-Score bei allen Zellgrößen stimmen mit einem frischen Lauf überein."""
    level = C.CASES[case][0]
    res = S.run_search(M.make_maze(level), seed, method, gens=C.STUDY_GENS)
    c = E.study_cell(PRE, case, method)
    assert res.first_solved == c["runs"][seed] and res.best_progress[-1] == c["progress"][seed] and res.best_quality[-1] == pytest.approx(c["best_quality"][seed], abs=1e-6)
    for b in C.CELL_SIZES:
        assert res.coverage[b][-1] == c["coverage"][str(b)][seed] and res.qd_score[b][-1] == pytest.approx(c["qd"][str(b)][seed], abs=1e-5)


def test_a_long_run_is_reproduced_by_a_fresh_run_with_the_same_seed(monkeypatch):
    """Stufe 4 mit 300 Schritten, MAP-Elites mit Zellgröße 2, Seed 3: dieselben Endwerte wie gespeichert."""
    monkeypatch.setattr(C, "STEPS", C.LONG_STEPS)
    res = S.run_search(M.make_maze(4), 3, "me2", gens=C.STUDY_GENS)
    c = E.study_cell(PRE, "l4long", "me2")
    assert res.first_solved == c["runs"][3] and res.coverage[2][-1] == c["coverage"]["2"][3] and res.qd_score[2][-1] == pytest.approx(c["qd"]["2"][3], abs=1e-5)


def test_the_mean_curves_are_the_mean_over_the_runs_and_never_get_worse():
    c = E.study_cell(PRE, "l3", "me2")
    for b in C.CELL_SIZES:
        cov, qd = c["mean_coverage"][str(b)], c["mean_qd"][str(b)]
        assert all(y >= x for x, y in zip(cov, cov[1:])) and all(y >= x - 1e-9 for x, y in zip(qd, qd[1:]))
        assert cov[-1] == pytest.approx(np.mean(c["coverage"][str(b)]), abs=1e-3) and qd[-1] == pytest.approx(np.mean(c["qd"][str(b)]), abs=1e-3)


def test_the_baseline_equals_the_novelty_of_the_earlier_pieces():
    assert E.median_solved(E.study_cell(PRE, "l3", "novelty")["runs"]) == 988.5 and E.median_solved(E.study_cell(PRE, "l3", "fitness")["runs"]) == 1267.0
    assert E.study_cell(PRE, "l4long", "novelty")["runs"].count(None) == 89


def test_the_first_twenty_seeds_of_the_long_case_are_the_seeds_of_the_short_cases():
    assert C.CASES["l4long"][2] == 100 and C.CASES["l3"][2] == C.CASES["l4"][2] == C.STUDY_SEEDS == 20
