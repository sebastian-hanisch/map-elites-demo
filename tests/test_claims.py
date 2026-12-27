"""JEDE Zahl aus README und App-Texten wird hier nachgerechnet: Täuschungsmaße exakt aus dem Labyrinth, Studienzahlen aus der vorgerechneten Datei (Stufe 3 und 4 mit 140 Schritten: 20 Läufe je Verfahren, Seeds 0 bis 19;
Stufe 4 mit 300 Schritten: 100 Läufe, Seeds 0 bis 99; je 40 000 Evaluationen). Die Datei ist fest; ändern sich die Zahlen nach einer neuen Rechnung, müssen README und Hilfetexte nachgezogen werden."""

import numpy as np
import pytest

import me_constants as C
import me_evaluation as E

PRE = E.load_precomputed()
M = C.METHODS


def cell(case, m):
    return E.study_cell(PRE, case, m)


def runs(case, m):
    return cell(case, m)["runs"]


def succ(case, m):
    return E.success_count(runs(case, m))


def mean(case, m, kind, b):
    return float(np.mean(cell(case, m)[kind][str(b)]))


def test_exact_deception_measures_and_archive_sizes():
    """README: kürzester Weg 49 / 77 Zellen (Stufe 3 / 4), Umwegfaktor 2.88 / 4.53, Korrelation 0.69 / 0.68, Fallen 1 / 2; Archivzellen mit freier Fläche bei Zellgröße 1 / 2 / 4: 465 / 144 / 36 (Stufe 3), 427 / 144 / 36 (Stufe 4)."""
    m3, m4 = E.level_metrics(3), E.level_metrics(4)
    assert (m3["path"], m4["path"]) == (49, 77) and (round(m3["detour"], 2), round(m4["detour"], 2)) == (2.88, 4.53)
    assert (round(m3["fdc"], 2), round(m4["fdc"], 2)) == (0.69, 0.68) and (m3["minima"], m4["minima"]) == (1, 2)
    assert PRE["cases"]["l3"]["totals"] == {"1": 465, "2": 144, "4": 36} and PRE["cases"]["l4"]["totals"] == {"1": 427, "2": 144, "4": 36} == PRE["cases"]["l4long"]["totals"]


def test_success_and_median_on_level_three():
    """README: Stufe 3: alle Verfahren außer der Fitness lösen 20 von 20 Läufen (Fitness 11); Median der Evaluationen bis zum Erfolg: MAP-Elites 3 075.5 / 1 525 / 870.5 (Zellgröße 1 / 2 / 4), Zufall 10 138, Novelty 988.5, Fitness 1 267."""
    assert {m: succ("l3", m) for m in M} == {"me1": 20, "me2": 20, "me4": 20, "random": 20, "novelty": 20, "fitness": 11}
    assert {m: E.median_solved(runs("l3", m)) for m in M} == {"me1": 3075.5, "me2": 1525.0, "me4": 870.5, "random": 10138.0, "novelty": 988.5, "fitness": 1267.0}


def test_coverage_on_level_three():
    """README: Abdeckung auf Stufe 3 bei Zellgröße 2 (von 144): MAP-Elites 144 / 144 / 144, Novelty 144, Zufall 138.6, Fitness 116.3; bei Zellgröße 1 (von 465): MAP-Elites 464.8 / 465 / 463.1, Novelty 465, Zufall 418.4, Fitness 343.9."""
    assert [round(mean("l3", m, "coverage", 2), 1) for m in M] == [144.0, 144.0, 144.0, 138.6, 144.0, 116.3]
    assert [round(mean("l3", m, "coverage", 1), 1) for m in M] == [464.8, 465.0, 463.1, 418.4, 465.0, 343.9]


def test_qd_score_on_level_three_and_the_gain_over_novelty():
    """README: QD-Score auf Stufe 3 bei Zellgröße 2: MAP-Elites 102.02 / 102.96 / 99.64, Zufall 87.70, Novelty 86.01, Fitness 60.09; MAP-Elites (Zellgröße 2) 19.7 % über Novelty, Mann-Whitney p < 0.001; beste Direktheit 0.9855 / 0.9932 / 0.9975 gegen 0.9605, 0.9462, 0.9188."""
    assert [round(mean("l3", m, "qd", 2), 2) for m in M] == [102.02, 102.96, 99.64, 87.70, 86.01, 60.09]
    gain = mean("l3", "me2", "qd", 2) / mean("l3", "novelty", "qd", 2) - 1
    assert round(100 * gain, 1) == 19.7 and E.mannwhitney_p(cell("l3", "me2")["qd"]["2"], cell("l3", "novelty")["qd"]["2"]) < 0.001
    assert [round(float(np.mean(cell("l3", m)["best_quality"])), 4) for m in M] == [0.9855, 0.9932, 0.9975, 0.9605, 0.9462, 0.9188]


def test_qd_score_sd_of_two_methods_on_level_three():
    """README: Standardabweichung des QD-Scores auf Stufe 3 (Zellgröße 2): MAP-Elites (Zellgröße 2) 0.65, Novelty 1.18, Fitness 16.10 (sie schwankt stark, weil in 9 von 20 Läufen die Falle wirkt)."""
    sd = {m: float(np.std(cell("l3", m)["qd"]["2"], ddof=1)) for m in ("me2", "novelty", "fitness")}
    assert {m: round(v, 2) for m, v in sd.items()} == {"me2": 0.65, "novelty": 1.18, "fitness": 16.10}


def test_finer_cells_give_more_cells_and_a_larger_qd_score():
    """README: bei Zellgröße 1 / 2 / 4 ist der QD-Score von MAP-Elites 310.04 (me2 im Raster der Größe 1) / 102.96 / 28.43 (me2 im Raster der Größe 4): mehr Zellen, größerer Wert; deshalb sind Werte verschiedener Zellgrößen nicht vergleichbar."""
    assert [round(mean("l3", "me2", "qd", b), 2) for b in (1, 2, 4)] == [310.04, 102.96, 28.43]


def test_level_four_with_140_steps():
    """README: Stufe 4, 140 Schritte: kein Verfahren löst einen Lauf; Abdeckung bei Zellgröße 2 (von 144): MAP-Elites 83.45 / 85.9 / 85.65 (nach Zellgröße 1 / 2 / 4), Novelty 90.8, Zufall 72.45, Fitness 78.65; QD-Score MAP-Elites 58.32 / 59.29 / 55.76,
    Novelty 51.60, Zufall 49.15, Fitness 40.79; Restweg MAP-Elites 31.85 / 29.75 / 29.85, Novelty 26.25, Zufall 36.60, Fitness 34.75."""
    assert all(succ("l4", m) == 0 for m in M)
    assert [round(mean("l4", m, "coverage", 2), 2) for m in M] == [83.45, 85.9, 85.65, 72.45, 90.8, 78.65]
    assert [round(mean("l4", m, "qd", 2), 2) for m in M] == [58.32, 59.29, 55.76, 49.15, 51.60, 40.79]
    assert [round(float(np.mean(cell("l4", m)["progress"])), 2) for m in M] == [31.85, 29.75, 29.85, 36.60, 26.25, 34.75]


def test_map_elites_covers_less_than_novelty_on_level_four():
    """README: auf Stufe 4 belegt MAP-Elites (Zellgröße 2) weniger Zellen als Novelty: 85.9 gegen 90.8 (140 Schritte, Mann-Whitney p = 0.003) und 112.8 gegen 124.9 (300 Schritte, p < 0.001); der QD-Score bleibt höher (p < 0.001)."""
    c4, n4 = cell("l4", "me2"), cell("l4", "novelty")
    assert E.mannwhitney_p(c4["coverage"]["2"], n4["coverage"]["2"]) == pytest.approx(0.0029, abs=5e-4)
    cl, nl = cell("l4long", "me2"), cell("l4long", "novelty")
    assert round(float(np.mean(cl["coverage"]["2"])), 1) == 112.8 and round(float(np.mean(nl["coverage"]["2"])), 1) == 124.9 and E.mannwhitney_p(cl["coverage"]["2"], nl["coverage"]["2"]) < 0.001
    assert E.mannwhitney_p(c4["qd"]["2"], n4["qd"]["2"]) < 0.001 and E.mannwhitney_p(cl["qd"]["2"], nl["qd"]["2"]) < 0.001


def test_level_four_with_300_steps_in_one_hundred_runs():
    """README: Stufe 4, 300 Schritte, Erfolge von 100: MAP-Elites 1 / 4 / 2 (Zellgröße 1 / 2 / 4), Zufall 0, Novelty 11, Fitness 0; Fisher-Test gegen Novelty: 0.005 / 0.105 / 0.018 für MAP-Elites, 0.001 für Zufall und Fitness; 95-%-Intervall der Novelty 6.3 % bis 18.6 %."""
    assert {m: succ("l4long", m) for m in M} == {"me1": 1, "me2": 4, "me4": 2, "random": 0, "novelty": 11, "fitness": 0} and all(len(runs("l4long", m)) == 100 for m in M)
    nov = runs("l4long", "novelty")
    assert {m: round(E.fisher_p(nov, runs("l4long", m)), 3) for m in M if m != "novelty"} == {"me1": 0.005, "me2": 0.105, "me4": 0.018, "random": 0.001, "fitness": 0.001}
    lo, hi = E.wilson(11, 100)
    assert (round(100 * lo, 1), round(100 * hi, 1)) == (6.3, 18.6)


def test_level_four_with_300_steps_progress_and_quality():
    """README: Restweg (300 Schritte) MAP-Elites 17.15 / 16.43 / 17.16, Zufall 19.11, Novelty 7.97, Fitness 17.40; beste Direktheit MAP-Elites 0.9769 / 0.9822 / 0.9873 gegen Novelty 0.8289, Fitness 0.7977; QD-Score (Zellgröße 2) MAP-Elites 60.81 / 62.61 / 59.78, Novelty 41.58."""
    assert [round(float(np.mean(cell("l4long", m)["progress"])), 2) for m in M] == [17.15, 16.43, 17.16, 19.11, 7.97, 17.40]
    assert [round(float(np.mean(cell("l4long", m)["best_quality"])), 4) for m in ("me1", "me2", "me4", "novelty", "fitness")] == [0.9769, 0.9822, 0.9873, 0.8289, 0.7977]
    assert [round(mean("l4long", m, "qd", 2), 2) for m in ("me1", "me2", "me4", "novelty")] == [60.81, 62.61, 59.78, 41.58]


def test_map_elites_is_not_faster_than_novelty_to_the_goal_on_level_three():
    """README: auf Stufe 3 erreicht MAP-Elites das Ziel im Median nie schneller als Novelty außer mit der gröbsten Zellgröße gleichauf (870.5 gegen 988.5); mit Zellgröße 1 und 2 braucht es das 3.1- und 1.5-fache."""
    med = {m: E.median_solved(runs("l3", m)) for m in M}
    assert round(med["me1"] / med["novelty"], 1) == 3.1 and round(med["me2"] / med["novelty"], 1) == 1.5 and med["me4"] < med["novelty"]


def test_preset_help_quotes_the_study():
    """PRESET_HELP: Falle (144 von 144 beide, 20 von 20, QD-Score 102.96 gegen 86.01 = 20 %, beste Direktheit 0.993 gegen 0.946), Feine Zellen (464.8 von 465, Median 3 075.5 gegen 988.5), Grobe Zellen (Median 870.5, QD 28.31),
    Schlangenlinie (85.9 gegen 90.8 Zellen, QD 59.29 gegen 51.60, 0 von 20)."""
    assert mean("l3", "me2", "coverage", 2) == 144.0 and mean("l3", "novelty", "coverage", 2) == 144.0 and succ("l3", "me2") == succ("l3", "novelty") == 20
    assert round(mean("l3", "me2", "qd", 2), 2) == 102.96 and round(mean("l3", "novelty", "qd", 2), 2) == 86.01 and round(100 * (mean("l3", "me2", "qd", 2) / mean("l3", "novelty", "qd", 2) - 1)) == 20
    assert round(float(np.mean(cell("l3", "me2")["best_quality"])), 3) == 0.993 and round(float(np.mean(cell("l3", "novelty")["best_quality"])), 3) == 0.946
    assert round(mean("l3", "me1", "coverage", 1), 1) == 464.8
    assert f"MAP-Elites belegt im Mittel {mean('l3', 'me1', 'coverage', 1):.1f} von 465 Zellen" in C.PRESET_HELP["Feine Zellen"]
    assert round(mean("l3", "me2", "coverage", 1), 1) == 465.0
    assert E.median_solved(runs("l3", "me4")) == 870.5 and round(mean("l3", "me4", "qd", 4), 2) == 28.31
    assert round(mean("l4", "me2", "coverage", 2), 1) == 85.9 and round(mean("l4", "novelty", "coverage", 2), 1) == 90.8 and round(mean("l4", "me2", "qd", 2), 2) == 59.29 and round(mean("l4", "novelty", "qd", 2), 2) == 51.60
    assert succ("l4", "me2") == succ("l4", "novelty") == 0 and C.STUDY_BUDGET == 40_000
    for name, text in C.PRESET_HELP.items():
        assert text and name in C.PRESETS
