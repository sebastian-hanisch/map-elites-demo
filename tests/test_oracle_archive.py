"""Orakel-Tests für das Archiv: unabhängige Gegenproben.

* **Direktheit** gegen eine skalare Neuberechnung der Fahrt nur aus der Beschreibung der Kinematik (eine Schleife je Individuum und Schritt, `math` statt NumPy).
* **MAP-Elites als Ganzes** gegen eine skalare Neuimplementierung mit einem Wörterbuch (Zelle -> (Qualität, Steuerfolge)) statt der Felder; dieselben Zufallszahlen, dieselbe Reihenfolge der Eltern.
* **Nachträgliches Archiv** des Zufallsprobierens gegen ein Wörterbuch über alle bewerteten Steuerfolgen.
* **Breitensuche** für den Restweg gegen SciPy."""

import math

import numpy as np
import pytest

import me_constants as C
import me_maze as M
import me_robot as R
import me_search as S
from test_oracle_maze import scipy_distances


def scalar_track(genome, grid):
    n = grid.shape[0]
    x, y = C.START
    heading = C.START_HEADING
    out = [(x, y)]
    for turn, speed in genome:
        heading += turn * C.TURN_MAX
        nx = x + speed * C.SPEED_MAX * math.cos(heading)
        ny = y + speed * C.SPEED_MAX * math.sin(heading)
        if 0 <= nx < n and 0 <= ny < n and not grid[int(nx), int(ny)]:
            x, y = nx, ny
        out.append((x, y))
    return out


def scalar_directness(genome, grid):
    pts = scalar_track(genome, grid)
    driven = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    straight = math.hypot(pts[-1][0] - C.START[0], pts[-1][1] - C.START[1])
    return straight / driven if driven > 1e-9 else 0.0


@pytest.mark.parametrize("level", [0, 3, 4])
def test_directness_agrees_with_the_scalar_reference(level):
    grid = M.make_maze(level)
    genomes = R.random_genomes(np.random.default_rng(300 + level), 15)
    _, track = R.simulate(genomes, grid, trajectories=True)
    assert S.directness(track) == pytest.approx([scalar_directness(g, grid) for g in genomes], abs=1e-10)


def reference_map_elites(grid, seed, b, gens, pop):
    """MAP-Elites mit Wörterbuch: Zelle -> (Qualität, Steuerfolge). Gleiche Zufallszahlen wie me_search (erst zufällige Population, dann Eltern, Maske, Rauschen)."""
    rng = np.random.default_rng(seed)
    nb = int(math.ceil(grid.shape[0] / b))
    archive = {}
    genomes = R.random_genomes(rng, pop)
    for _ in range(gens):
        for g in genomes:
            pts = scalar_track(g, grid)
            ex, ey = pts[-1]
            cell = (min(max(int(ex / b), 0), nb - 1), min(max(int(ey / b), 0), nb - 1))
            q = scalar_directness(g, grid)
            if cell not in archive or q > archive[cell][0] + 1e-12:
                archive[cell] = (q, g.copy())
        keys = sorted(archive)                                      # Zeilenreihenfolge wie np.nonzero
        pick = rng.integers(0, len(keys), pop)
        parents = np.array([archive[keys[i]][1] for i in pick])
        mask = rng.random(parents.shape) < C.MUT_RATE
        genomes = R.clip_genomes(parents + rng.normal(0.0, C.MUT_SIGMA, parents.shape) * mask)
    return archive


@pytest.mark.parametrize("b", [1, 2, 4])
def test_map_elites_agrees_with_a_dictionary_based_reimplementation(b):
    grid = M.make_maze(3)
    pop, gens = 20, 6
    ref = reference_map_elites(grid, 7, b, gens, pop)
    res = S.run_search(grid, 7, f"me{b}", gens=gens, pop=pop)
    fi, fj = np.nonzero(res.archive_q >= 0)
    mine = {(int(i), int(j)): float(res.archive_q[i, j]) for i, j in zip(fi, fj)}
    assert set(mine) == set(ref)
    assert [mine[c] for c in sorted(ref)] == pytest.approx([ref[c][0] for c in sorted(ref)], abs=1e-9)
    assert res.coverage[b][-1] == len(ref) and res.qd_score[b][-1] == pytest.approx(sum(v[0] for v in ref.values()), abs=1e-8)


def test_the_elite_genomes_agree_with_the_dictionary_reimplementation_too():
    grid = M.make_maze(3)
    ref = reference_map_elites(grid, 3, 2, 5, 20)
    res = S.run_search(grid, 3, "me2", gens=5, pop=20)
    for (i, j), (q, g) in ref.items():
        assert (res.archive_g[i, j] == g).all()


def test_the_posthoc_archive_of_random_search_agrees_with_a_dictionary_over_all_evaluated_rides():
    grid = M.make_maze(4)
    pop, gens, seed = 20, 5, 11
    rng = np.random.default_rng(seed)
    best = {b: {} for b in C.CELL_SIZES}
    for _ in range(gens):
        genomes = R.random_genomes(rng, pop)                         # Zufallsprobieren: jede Generation neu, nichts hängt vom Archiv ab
        for g in genomes:
            ex, ey = scalar_track(g, grid)[-1]
            q = scalar_directness(g, grid)
            for b in C.CELL_SIZES:
                nb = int(math.ceil(grid.shape[0] / b))
                cell = (min(max(int(ex / b), 0), nb - 1), min(max(int(ey / b), 0), nb - 1))
                best[b][cell] = max(best[b].get(cell, -1.0), q)
    res = S.run_search(grid, seed, "random", gens=gens, pop=pop)
    for b in C.CELL_SIZES:
        assert res.coverage[b][-1] == len(best[b]) and res.qd_score[b][-1] == pytest.approx(sum(best[b].values()), abs=1e-8)


def test_the_best_quality_curve_agrees_with_the_best_scalar_directness():
    grid = M.make_maze(3)
    rng = np.random.default_rng(5)
    genomes = R.random_genomes(rng, 20)
    res = S.run_search(grid, 5, "random", gens=1, pop=20)
    assert res.best_quality[0] == pytest.approx(max(scalar_directness(g, grid) for g in genomes), abs=1e-10)


def test_best_progress_agrees_with_scipys_breadth_first_search():
    grid = M.make_maze(4)
    res = S.run_search(grid, 2, "fitness", gens=20)
    ref = scipy_distances(grid, M.cell_of(C.GOAL))
    rng = np.random.default_rng(2)
    genomes = R.random_genomes(rng, C.POP)
    end = R.simulate(genomes, grid)
    first = min(ref[int(x), int(y)] for x, y in end)
    assert res.best_progress[0] == first and all(b <= a for a, b in zip(res.best_progress, res.best_progress[1:]))
