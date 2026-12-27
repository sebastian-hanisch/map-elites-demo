"""Archiv von Hand: Direktheit, Zellen, Zellen mit freier Fläche, Eintragen (leer, besser, schlechter, gleich, Reihenfolge), Kennzahlen."""

import numpy as np
import pytest

import me_constants as C
import me_maze as M
import me_robot as R
import me_search as S

FREE = M.make_maze(0)


def test_directness_of_a_straight_slow_ride_is_one():
    g = np.zeros((1, C.STEPS, 2))
    g[:, :, 1] = 0.1
    _, track = R.simulate(g, FREE, trajectories=True)
    assert S.directness(track)[0] == pytest.approx(1.0)


def test_blocked_steps_do_not_lower_the_directness():
    """Geradeaus mit Volltempo auf Stufe 3: der Roboter steht bald vor der Wand, ein blockierter Schritt verlängert den Weg nicht, die Direktheit bleibt 1."""
    g = np.zeros((1, C.STEPS, 2))
    g[:, :, 1] = 1.0
    _, track = R.simulate(g, M.make_maze(3), trajectories=True)
    moved = int((np.linalg.norm(np.diff(track[0], axis=0), axis=1) > 0).sum())
    assert moved == 17 < C.STEPS
    assert S.directness(track)[0] == pytest.approx(1.0)


def test_directness_of_standing_still_is_zero():
    _, track = R.simulate(np.zeros((1, C.STEPS, 2)), FREE, trajectories=True)
    assert S.directness(track)[0] == 0.0


def test_directness_of_an_out_and_back_route_by_hand():
    """(3.5, 3.5) -> (3.5, 5.5) -> (4.5, 5.5) -> (4.5, 3.5): gefahren 2 + 1 + 2 = 5, Luftlinie Start–Ende 1: Direktheit 0.2."""
    track = np.array([[[3.5, 3.5], [3.5, 5.5], [4.5, 5.5], [4.5, 3.5]]])
    assert S.directness(track)[0] == pytest.approx(0.2)


def test_directness_is_between_zero_and_one_for_random_rides():
    genomes = R.random_genomes(np.random.default_rng(3), 60)
    _, track = R.simulate(genomes, M.make_maze(3), trajectories=True)
    q = S.directness(track)
    assert (q >= 0).all() and (q <= 1 + 1e-12).all() and q.max() > 0.5 and q.min() < 0.3


def test_cell_indices_by_hand_for_the_three_cell_sizes():
    end = np.array([[3.5, 3.5], [23.9, 0.1], [24.0, 24.0]])
    assert [list(a) for a in S.cell_indices(end, 1)] == [[3, 23, 23], [3, 0, 23]]
    assert [list(a) for a in S.cell_indices(end, 2)] == [[1, 11, 11], [1, 0, 11]]
    assert [list(a) for a in S.cell_indices(end, 4)] == [[0, 5, 5], [0, 0, 5]]


def test_the_number_of_blocks_per_axis():
    assert [S.n_blocks(b) for b in C.CELL_SIZES] == [24, 12, 6]


@pytest.mark.parametrize("level,expected", [(0, (484, 144, 36)), (3, (465, 144, 36)), (4, (427, 144, 36))])
def test_free_blocks_count_the_archive_cells_that_can_hold_an_end_position(level, expected):
    grid = M.make_maze(level)
    assert tuple(int(S.free_blocks(grid, b).sum()) for b in C.CELL_SIZES) == expected


def test_free_blocks_of_a_block_that_is_all_wall_is_empty():
    """Mit Zellgröße 1 fällt jede Wandzelle heraus; die Wand von Stufe 3 (Zeile 12, Spalten 1 bis 18 und 22) ist dort nicht frei, ein Block der Größe 2 enthält aber noch Zellen der Nachbarzeile."""
    grid = M.make_maze(3)
    fb1 = S.free_blocks(grid, 1)
    assert not fb1[5, 12] and fb1[20, 12] and fb1[5, 11] and not fb1[0, 0]


def test_insert_fills_an_empty_cell_replaces_with_better_and_keeps_the_better_one():
    quality = np.full((2, 2), -1.0)
    elites = np.zeros((2, 2, 1, 2))
    g = lambda v: np.full((1, 1, 2), v)
    S.insert(quality, elites, np.array([0]), np.array([1]), np.array([0.4]), g(1.0))
    assert quality[0, 1] == 0.4 and elites[0, 1, 0, 0] == 1.0 and quality[0, 0] == -1.0
    S.insert(quality, elites, np.array([0]), np.array([1]), np.array([0.6]), g(2.0))
    assert quality[0, 1] == 0.6 and elites[0, 1, 0, 0] == 2.0
    S.insert(quality, elites, np.array([0]), np.array([1]), np.array([0.5]), g(3.0))
    assert quality[0, 1] == 0.6 and elites[0, 1, 0, 0] == 2.0


def test_insert_with_equal_quality_does_not_replace():
    quality, elites = np.full((1, 1), -1.0), np.zeros((1, 1, 1, 2))
    S.insert(quality, elites, np.array([0]), np.array([0]), np.array([0.5]), np.full((1, 1, 2), 1.0))
    S.insert(quality, elites, np.array([0]), np.array([0]), np.array([0.5]), np.full((1, 1, 2), 2.0))
    assert elites[0, 0, 0, 0] == 1.0


def test_insert_of_a_zero_quality_child_fills_an_empty_cell():
    """Qualität 0 (Roboter stand still) belegt eine leere Zelle: leer ist −1, nicht 0."""
    quality, elites = np.full((1, 1), -1.0), np.zeros((1, 1, 1, 2))
    S.insert(quality, elites, np.array([0]), np.array([0]), np.array([0.0]), np.full((1, 1, 2), 5.0))
    assert quality[0, 0] == 0.0 and elites[0, 0, 0, 0] == 5.0


def test_insert_goes_through_a_batch_in_order_so_the_best_child_of_a_cell_wins():
    quality, elites = np.full((1, 1), -1.0), np.zeros((1, 1, 1, 2))
    genomes = np.array([[[1.0, 1.0]], [[2.0, 2.0]], [[3.0, 3.0]]])
    S.insert(quality, elites, np.array([0, 0, 0]), np.array([0, 0, 0]), np.array([0.3, 0.9, 0.5]), genomes)
    assert quality[0, 0] == 0.9 and elites[0, 0, 0, 0] == 2.0


def test_archive_metrics_by_hand():
    quality = np.array([[0.5, -1.0], [0.25, 1.0]])
    assert S.archive_metrics(quality) == (3, 1.75)
    assert S.archive_metrics(np.full((3, 3), -1.0)) == (0, 0.0)
    assert S.archive_metrics(np.zeros((2, 2))) == (4, 0.0)
