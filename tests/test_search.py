"""Suche: Reproduzierbarkeit je Verfahren, Zählungen (Evaluationen), Monotonie der Kurven, gespeichertes Archiv, wer das Ziel sieht, Bezug gleich Stück 2."""

import numpy as np
import pytest

import me_constants as C
import me_maze as M
import me_robot as R
import me_search as S


def test_next_generation_keeps_the_elite_unchanged_and_keeps_the_size():
    genomes = R.random_genomes(np.random.default_rng(1), 10)
    score = np.array([0.0, 5.0, 1.0, 9.0, 2.0, 3.0, 4.0, 8.0, 7.0, 6.0])
    nxt = S.next_generation(np.random.default_rng(2), genomes, score)
    assert nxt.shape == genomes.shape and (nxt[0] == genomes[3]).all() and (nxt[1] == genomes[7]).all()


def test_novelty_by_hand_on_a_line():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [3.0, 0.0], [10.0, 0.0]])
    assert S.novelty_scores(pts, 2) == pytest.approx([2.0, 1.5, 2.5, 8.0])
    with pytest.raises(ValueError):
        S.novelty_scores(pts[:1], 1)


def test_unknown_method_is_refused_and_elite_tracks_need_a_stored_archive():
    with pytest.raises(ValueError):
        S.run_search(M.make_maze(0), 1, "zufall", gens=2)
    res = S.run_search(M.make_maze(0), 1, "random", gens=2)
    assert res.archive_q is None
    with pytest.raises(ValueError):
        S.elite_tracks(M.make_maze(0), res)


@pytest.mark.parametrize("method", C.METHODS)
def test_runs_are_reproducible_and_depend_on_the_seed(method):
    grid = M.make_maze(2)
    a, b, c = (S.run_search(grid, s, method, gens=10) for s in (4, 4, 5))
    assert a.best_distance == b.best_distance and a.first_solved == b.first_solved and a.coverage == b.coverage and a.qd_score == b.qd_score and a.coverage != c.coverage


@pytest.mark.parametrize("method", C.METHODS)
def test_counts_and_curves_have_the_right_shape_and_never_get_worse(method):
    res = S.run_search(M.make_maze(3), 3, method, gens=25)
    assert res.evaluations == 25 * C.POP and len(res.best_distance) == len(res.best_progress) == len(res.best_quality) == 25
    for b in C.CELL_SIZES:
        assert len(res.coverage[b]) == len(res.qd_score[b]) == 25 and res.coverage[b][-1] <= res.totals[b]
        assert all(y >= x for x, y in zip(res.coverage[b], res.coverage[b][1:])) and all(y >= x - 1e-12 for x, y in zip(res.qd_score[b], res.qd_score[b][1:]))
    assert all(y >= x for x, y in zip(res.best_quality, res.best_quality[1:])) and all(y <= x for x, y in zip(res.best_progress, res.best_progress[1:]))


def test_totals_by_hand_for_level_three():
    res = S.run_search(M.make_maze(3), 1, "random", gens=1)
    assert res.totals == {1: 465, 2: 144, 4: 36}


def test_the_finer_the_cells_the_more_of_them_are_filled():
    res = S.run_search(M.make_maze(3), 1, "random", gens=30)
    assert res.coverage[1][-1] >= res.coverage[2][-1] >= res.coverage[4][-1]


@pytest.mark.parametrize("method", C.METHODS)
def test_the_stored_archive_is_consistent_with_its_rides(method):
    """Qualität und Zelle jedes Elites stimmen mit einer frischen Fahrt der gespeicherten Steuerfolge überein; belegte Zellen = Abdeckung der Zellgröße."""
    grid = M.make_maze(3)
    cell = C.ME_CELL.get(method, 2)
    res = S.run_search(grid, 2, method, gens=15, keep_cell=cell)
    q, tracks, cells = S.elite_tracks(grid, res)
    assert res.archive_cell == cell and len(q) == res.coverage[cell][-1]
    assert S.directness(tracks) == pytest.approx(q, abs=1e-12)
    ci, cj = S.cell_indices(tracks[:, -1, :], cell)
    assert list(ci) == list(cells[:, 0]) and list(cj) == list(cells[:, 1])
    assert float(q.sum()) == pytest.approx(res.qd_score[cell][-1])


def test_a_comparator_archive_is_only_stored_when_asked():
    grid = M.make_maze(3)
    assert S.run_search(grid, 1, "novelty", gens=3).archive_q is None
    assert S.run_search(grid, 1, "novelty", gens=3, keep_cell=4).archive_q.shape == (6, 6)


def test_map_elites_parents_come_only_from_filled_cells_so_the_archive_never_loses_a_cell():
    res = S.run_search(M.make_maze(3), 5, "me2", gens=30)
    assert all(y >= x for x, y in zip(res.coverage[2], res.coverage[2][1:]))


def test_only_fitness_reacts_to_a_moved_goal_in_the_archive_curves():
    """MAP-Elites, Zufall und Novelty kennen das Ziel nicht: ihre Archiv-Kurven bleiben bei verschobenem Ziel gleich; die Fitness-Suche ändert sich."""
    grid = M.make_maze(3)

    def curves(method):
        r = S.run_search(grid, 2, method, gens=12)
        return r.coverage[2], r.qd_score[2]

    base = {m: curves(m) for m in C.METHODS}
    old_goal = C.GOAL
    try:
        C.GOAL = (20.5, 20.5)
        moved = {m: curves(m) for m in C.METHODS}
    finally:
        C.GOAL = old_goal
    for m in C.METHODS:
        assert (base[m] == moved[m]) == (m != "fitness"), m


def test_the_comparators_equal_the_first_pieces():
    """Novelty = Novelty ohne Archiv aus Stück 2 bis 4 (Seeds 0 bis 5 auf Stufe 3: 1 246, 1 737, 515, 631, 2 035, 1 641 Evaluationen); Fitness: Seed 0 und 1 lösen nach 3 355 beziehungsweise nicht (Stück 1: 11 von 20)."""
    runs = [S.run_search(M.make_maze(3), s, "novelty", gens=C.STUDY_GENS).first_solved for s in range(6)]
    assert runs == [1246, 1737, 515, 631, 2035, 1641]


def test_stop_when_solved_ends_the_run_early():
    res = S.run_search(M.make_maze(0), 3, "me2", gens=300, stop_when_solved=True)
    assert res.first_solved is not None and len(res.best_distance) < 300 and len(res.best_distance) == (res.first_solved - 1) // C.POP + 1


def test_first_solved_counts_evaluations_by_the_first_generation_with_a_hit():
    res = S.run_search(M.make_maze(0), 3, "random", gens=30)
    assert res.first_solved is not None and res.first_solved <= res.evaluations
    assert res.best_distance[(res.first_solved - 1) // C.POP] < C.SUCCESS_RADIUS and all(d >= C.SUCCESS_RADIUS for d in res.best_distance[:(res.first_solved - 1) // C.POP])
