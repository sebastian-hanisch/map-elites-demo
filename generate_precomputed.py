"""Rechnet die Studie vor (Build-Zeit, nicht in der App): `python generate_precomputed.py [Prozesse]` schreibt `precomputed_sweep.json`.

  cases   drei Fälle, je sechs Verfahren (MAP-Elites mit Zellgröße 1, 2, 4; Zufallsprobieren, Novelty-Suche, Fitness-Suche), 100 Steuerfolgen je Generation, 400 Generationen (40 000 Evaluationen):
          l3      Stufe 3, 140 Schritte, 20 Läufe
          l4      Stufe 4, 140 Schritte, 20 Läufe
          l4long  Stufe 4, 300 Schritte, 100 Läufe
          je Zelle: Evaluationen bis zum ersten Erfolg (None = nie), wahrer Restweg am Ende, beste Direktheit, Abdeckung und QD-Score am Ende für jede Zellgröße (1, 2, 4), mittlerer Verlauf von Abdeckung und QD-Score"""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import me_constants as C
import me_evaluation as E
import me_maze as M
import me_search as S


def _task(args):
    case, method, seed = args
    level, steps, _ = C.CASES[case]
    old = C.STEPS
    C.STEPS = steps                                      # Genomlänge gilt je Prozessaufruf; danach zurück
    try:
        res = S.run_search(M.make_maze(level), seed, method, gens=C.STUDY_GENS)
    finally:
        C.STEPS = old
    return case, method, seed, res.first_solved, res.best_progress[-1], res.best_quality[-1], res.coverage, res.qd_score, res.totals


def _curve(rows, index, b):
    arr = np.mean([r[index][b] for r in rows], axis=0)
    return [round(float(x), 3) for x in arr]


def main(workers):
    t0 = time.time()
    tasks = [(case, m, s) for case, (_, _, seeds) in C.CASES.items() for m in C.METHODS for s in range(seeds)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_task, tasks, chunksize=2))
    cases = {}
    for case, (level, steps, seeds) in C.CASES.items():
        methods = {}
        for m in C.METHODS:
            rows = sorted([r for r in res if r[0] == case and r[1] == m], key=lambda r: r[2])
            methods[m] = {"runs": [r[3] for r in rows], "progress": [r[4] for r in rows], "best_quality": [round(r[5], 6) for r in rows],
                          "coverage": {str(b): [r[6][b][-1] for r in rows] for b in C.CELL_SIZES}, "qd": {str(b): [round(r[7][b][-1], 6) for r in rows] for b in C.CELL_SIZES},
                          "mean_coverage": {str(b): _curve(rows, 6, b) for b in C.CELL_SIZES}, "mean_qd": {str(b): _curve(rows, 7, b) for b in C.CELL_SIZES}}
        totals = {str(b): rows_t for b, rows_t in next(r for r in res if r[0] == case)[8].items()}
        cases[case] = {"level": level, "steps": steps, "seeds": seeds, "metrics": E.level_metrics(level), "totals": totals, "methods": methods}
    data = {"budget": C.STUDY_BUDGET, "cases": cases}
    E.PRECOMPUTED_PATH.write_text(json.dumps(data), encoding="utf-8")
    print(f"fertig in {time.time() - t0:.0f} s -> {E.PRECOMPUTED_PATH}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else min(14, os.cpu_count() or 1))
