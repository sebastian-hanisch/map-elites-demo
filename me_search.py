"""MAP-Elites und Vergleichsverfahren mit einem Archiv über dem Verhaltensraum.

**Verhaltensraum:** die Endposition der Fahrt, in Blöcke der Kantenlänge `b` Zellen unterteilt (b = 1, 2 oder 4); ein Block heißt Archivzelle. **Qualität:** Direktheit der Fahrt = Luftlinie von Start zu Ende geteilt durch die
gefahrene Weglänge (0 bis 1; 1 heißt: Weg so lang wie die Luftlinie, keine Umwege; blockierte Schritte vor einer Wand zählen nicht zum Weg).

**MAP-Elites** (Mouret und Clune 2015): das Archiv hält je Zelle die Steuerfolge mit der höchsten Qualität. Erste Generation: zufällige Steuerfolgen. Danach in jeder Generation: `pop` Eltern gleichverteilt aus den belegten Zellen
(jede belegte Zelle gleich wahrscheinlich), Mutation wie im Genetischen Algorithmus der früheren Stücke (Gauß σ = 0.25 auf 15 % der Gene), Bewertung, und jedes Kind ersetzt den Elite seiner Zelle, wenn es mehr Qualität hat
(oder die Zelle leer war). Gleiche Qualität ersetzt nicht; Kinder derselben Generation werden der Reihe nach eingetragen.

**Vergleichsverfahren** (Zufallsprobieren, Novelty-Suche, Fitness-Suche) wählen nicht nach dem Archiv; ihr Archiv entsteht nachträglich: jede bewertete Steuerfolge wird in ihre Zelle eingetragen, wenn sie dort die höchste Qualität hat.
Alle Verfahren führen deshalb zu denselben Kennzahlen bei gleichem Budget. Die Kennzahlen werden für alle drei Zellgrößen mitgeführt.

**Kennzahlen:** Abdeckung (belegte Zellen), QD-Score (Summe der Qualität über die belegten Zellen), beste Qualität; dazu Erfolg (Endposition im Zielkreis) und der wahre Restweg wie in den früheren Stücken."""

from dataclasses import dataclass, field

import numpy as np

import me_constants as C
import me_maze as M
import me_robot as R


@dataclass
class SearchResult:
    best_distance: list                  # kleinster Abstand zum Ziel je Generation
    best_progress: list                  # kleinster wahrer Restweg (Zellen) aller bisher besuchten Zellen nach jeder Generation
    coverage: dict                       # Zellgröße -> belegte Zellen nach jeder Generation
    qd_score: dict                       # Zellgröße -> Summe der Qualität über die belegten Zellen nach jeder Generation
    best_quality: list                   # beste Qualität über alle bewerteten Individuen nach jeder Generation
    totals: dict                         # Zellgröße -> Zahl der Archivzellen mit freier Fläche
    first_solved: object                 # Zahl der Evaluationen bis zum ersten Individuum im Zielkreis (None: nie)
    archive_cell: object = None          # Zellgröße des gespeicherten Archivs (None: keines gespeichert)
    archive_q: object = None             # Qualität je Zelle (−1 = leer), Form (nb, nb)
    archive_g: object = None             # Steuerfolge je Zelle, Form (nb, nb, STEPS, 2)
    evaluations: int = 0


def next_generation(rng, genomes, score, sigma=C.MUT_SIGMA, rate=C.MUT_RATE):
    """Neue Population für Fitness und Novelty: die ELITE höchsten `score` bleiben, der Rest sind Mutationen von Turnier-Siegern (Turniergröße TOURNAMENT). Größer ist besser."""
    pop = len(genomes)
    order = np.argsort(-score, kind="stable")
    nxt = [genomes[i].copy() for i in order[:C.ELITE]]
    while len(nxt) < pop:
        cand = rng.integers(0, pop, C.TOURNAMENT)
        parent = cand[np.argmax(score[cand])]
        child = genomes[parent] + rng.normal(0.0, sigma, genomes[parent].shape) * (rng.random(genomes[parent].shape) < rate)
        nxt.append(R.clip_genomes(child))
    return np.array(nxt)


def novelty_scores(points, k):
    """Novelty jedes Punkts: mittlerer Abstand zu den `k` nächsten anderen Punkten (euklidisch). Der Punkt selbst zählt nicht, ein anderer Punkt am selben Ort zählt mit Abstand 0."""
    if len(points) < 2 or k < 1:
        raise ValueError("Novelty braucht mindestens zwei Punkte und k >= 1")
    d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    m = min(k + 1, d.shape[1])
    d = np.partition(d, m - 1, axis=1)[:, :m]
    d.sort(axis=1)
    return d[:, 1:k + 1].mean(axis=1)


def directness(track):
    """Qualität jeder Fahrt: Luftlinie Start–Ende geteilt durch die gefahrene Weglänge (0, wenn der Roboter gar nicht gefahren ist). `track` hat die Form (P, STEPS + 1, 2)."""
    driven = np.linalg.norm(np.diff(track, axis=1), axis=2).sum(axis=1)
    straight = np.linalg.norm(track[:, -1, :] - np.array(C.START), axis=1)
    return np.where(driven > 1e-9, straight / np.maximum(driven, 1e-9), 0.0)


def n_blocks(b):
    """Zahl der Blöcke je Achse bei Zellgröße b."""
    return int(np.ceil(C.N / b))


def cell_indices(end, b):
    """Archivzelle (i, j) jeder Endposition bei Zellgröße b."""
    idx = np.clip((np.asarray(end) / b).astype(int), 0, n_blocks(b) - 1)
    return idx[:, 0], idx[:, 1]


def free_blocks(grid, b):
    """Bool-Raster: Archivzellen, die mindestens eine freie Maschenzelle des Labyrinths enthalten (nur dort kann eine Endposition liegen)."""
    nb = n_blocks(b)
    out = np.zeros((nb, nb), bool)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if not grid[i, j]:
                out[i // b, j // b] = True
    return out


def insert(quality, elites, ci, cj, q, genomes):
    """Trägt Kinder der Reihe nach ins Archiv ein: ein Kind ersetzt den Elite seiner Zelle, wenn es dort mehr Qualität hat als der Elite (oder die Zelle leer ist, Qualität −1); gleiche Qualität ersetzt nicht."""
    for kid in range(len(q)):
        if q[kid] > quality[ci[kid], cj[kid]]:
            quality[ci[kid], cj[kid]] = q[kid]
            elites[ci[kid], cj[kid]] = genomes[kid]


def archive_metrics(quality):
    """Kennzahlen eines Archivs (Qualität je Zelle, −1 = leer): (Abdeckung = belegte Zellen, QD-Score = Summe der Qualität über die belegten Zellen)."""
    filled = quality >= 0
    return int(filled.sum()), float(quality[filled].sum())


def run_search(grid, seed, method, gens=C.STUDY_GENS, pop=C.POP, keep_cell=None, k=C.K_NOVELTY, sigma=C.MUT_SIGMA, rate=C.MUT_RATE, stop_when_solved=False):
    """Ein Lauf des Verfahrens `method` (Schlüssel aus C.METHODS). Gibt die Kurven je Generation zurück; mit `keep_cell` (oder bei MAP-Elites mit seiner eigenen Zellgröße) wird auch das Archiv dieser Zellgröße
    samt Steuerfolgen gespeichert."""
    if method not in C.METHODS:
        raise ValueError(f"unbekanntes Verfahren: {method}")
    rng = np.random.default_rng(seed)
    n = grid.shape[0]
    own = C.ME_CELL.get(method)                          # nur MAP-Elites wählt seine Eltern aus dem Archiv
    store = own if own is not None else keep_cell
    quality = {b: np.full((n_blocks(b), n_blocks(b)), -1.0) for b in C.CELL_SIZES}
    elites = np.zeros((n_blocks(store), n_blocks(store), C.STEPS, 2)) if store is not None else None
    true_path = M.bfs_distances(grid, M.cell_of(C.GOAL))
    res = SearchResult(best_distance=[], best_progress=[], coverage={b: [] for b in C.CELL_SIZES}, qd_score={b: [] for b in C.CELL_SIZES}, best_quality=[],
                       totals={b: int(free_blocks(grid, b).sum()) for b in C.CELL_SIZES}, first_solved=None)
    genomes = R.random_genomes(rng, pop)
    best_q, best_p = -1.0, np.inf
    for gen in range(gens):
        end, track = R.simulate(genomes, grid, trajectories=True)
        dist = R.distance_to_goal(end)
        res.evaluations += pop
        if res.first_solved is None and dist.min() < C.SUCCESS_RADIUS:
            res.first_solved = gen * pop + int(np.argmax(dist < C.SUCCESS_RADIUS)) + 1
        idx = np.clip(end.astype(int), 0, n - 1)
        best_p = min(best_p, float(true_path[idx[:, 0], idx[:, 1]].min()))
        q = directness(track)
        best_q = max(best_q, float(q.max()))
        for b in C.CELL_SIZES:
            ci, cj = cell_indices(end, b)
            if b == store:
                insert(quality[b], elites, ci, cj, q, genomes)
            else:
                np.maximum.at(quality[b], (ci, cj), q)
            cov, qd = archive_metrics(quality[b])
            res.coverage[b].append(cov)
            res.qd_score[b].append(qd)
        res.best_distance.append(float(dist.min()))
        res.best_progress.append(best_p)
        res.best_quality.append(best_q)
        if stop_when_solved and res.first_solved is not None:
            break
        if own is not None:
            fi, fj = np.nonzero(quality[own] >= 0)
            pick = rng.integers(0, len(fi), pop)
            parents = elites[fi[pick], fj[pick]]
            mask = rng.random(parents.shape) < rate
            genomes = R.clip_genomes(parents + rng.normal(0.0, sigma, parents.shape) * mask)
        elif method == "random":
            genomes = R.random_genomes(rng, pop)
        elif method == "novelty":
            genomes = next_generation(rng, genomes, novelty_scores(end, k), sigma, rate)
        else:
            genomes = next_generation(rng, genomes, -dist, sigma, rate)
    if store is not None:
        res.archive_cell, res.archive_q, res.archive_g = store, quality[store], elites
    return res


def elite_tracks(grid, res):
    """Fahrten aller Elites des gespeicherten Archivs: (Qualität je Elite, Fahrten (E, STEPS + 1, 2), Zellen (E, 2)). Leer, wenn kein Archiv gespeichert wurde."""
    if res.archive_q is None:
        raise ValueError("kein Archiv gespeichert (keep_cell angeben)")
    fi, fj = np.nonzero(res.archive_q >= 0)
    genomes = res.archive_g[fi, fj]
    _, track = R.simulate(genomes, grid, trajectories=True)
    return res.archive_q[fi, fj], track, np.column_stack([fi, fj])
