"""Konstanten der MAP-Elites-Demo: Labyrinth und Roboter wie in Stück 1 bis 4, Archiv-Zellgrößen, Qualitätsmaß, Vergleichsverfahren, Studien-Achsen, Regler, Voreinstellungen.
Längen in Zellen (Zellraster N × N, Zelle (i, j) belegt den Bereich [i, i + 1) × [j, j + 1))."""


def fmt_int(n):
    """Ganzzahl mit Leerzeichen als Tausendertrenner (10000 -> 10 000), wie in der README; so lässt sich ein halber Median (1 308.5) nicht mit einem Tausenderpunkt verwechseln."""
    return f"{n:,}".replace(",", " ")


def fmt_med(x):
    """Median der Evaluationen: ganze Zahl mit Leerzeichen als Tausendertrenner, ein halber Wert behält seine Stelle (988.5, 1 308.5); None = kein Lauf war erfolgreich."""
    if x is None:
        return "–"
    return fmt_int(int(x)) if x == int(x) else f"{x:,.1f}".replace(",", " ")


N = 24                                       # Kantenlänge des Labyrinths in Zellen (Rand ist Wand)
START = (3.5, 3.5)                           # Mitte der Startzelle (3, 3)
GOAL = (3.5, 20.5)                           # Mitte der Zielzelle (3, 20)
SUCCESS_RADIUS = 2.0                         # Erfolg: Endposition höchstens so weit vom Ziel
START_HEADING = 0.7853981633974483           # Anfangsrichtung π/4
STEPS = 140                                  # Länge der Steuerfolge
TURN_MAX = 0.6                               # Drehung je Schritt (rad), Gen ∈ [−1, 1]
SPEED_MAX = 0.7                              # Fahrstrecke je Schritt (Zellen), Gen ∈ [0, 1]

POP = 100                                    # Individuen (Kinder) je Generation
ELITE = 2
TOURNAMENT = 3
MUT_SIGMA = 0.25                             # Standardabweichung der Mutation je verändertem Gen
MUT_RATE = 0.15                              # Anteil der Gene, die je Kind mutieren

LEVELS = (0, 1, 2, 3, 4)
LEVEL_LABELS = {0: "0: freies Feld", 1: "1: Öffnung links", 2: "2: Öffnung in der Mitte", 3: "3: Öffnung rechts", 4: "4: Schlangenlinie"}
GAP = 3                                      # Breite einer Öffnung in der Wand (Zellen)

K_NOVELTY = 15                               # Nachbarn der Novelty beim Vergleichsverfahren Novelty (wie Stück 2 bis 4)

# Archiv: Verhaltensraum = Endposition, in Blöcken der Kantenlänge b Zellen unterteilt; Qualität = Direktheit der Fahrt (Luftlinie Start–Ende geteilt durch gefahrene Weglänge, 0 bis 1).
CELL_SIZES = (1, 2, 4)
DEFAULT_CELL = 2
QUALITY_LABEL = "Direktheit"

# Verfahren der Studie: MAP-Elites mit drei Zellgrößen und drei Vergleichsverfahren (Zufall, Novelty, Fitness), deren Archiv nachträglich aus allen bewerteten Individuen entsteht.
METHODS = ("me1", "me2", "me4", "random", "novelty", "fitness")
ME_CELL = {"me1": 1, "me2": 2, "me4": 4}     # MAP-Elites: Zellgröße, mit der es seine Eltern wählt
COMPARATORS = ("random", "novelty", "fitness")
METHOD_LABELS = {"me1": "MAP-Elites, Zellgröße 1", "me2": "MAP-Elites, Zellgröße 2", "me4": "MAP-Elites, Zellgröße 4", "random": "Zufallsprobieren", "novelty": "Novelty-Suche", "fitness": "Fitness-Suche (Bezug aus Stück 1)"}
METHOD_GROUP = {"me1": "me", "me2": "me", "me4": "me", "random": "base", "novelty": "base", "fitness": "base"}
GROUP_LABELS = {"me": "MAP-Elites", "base": "Vergleichsverfahren"}

STUDY_SEEDS = 20                             # Läufe je Zelle der Stufenstudie (140 Schritte)
STUDY_GENS = 400                             # Generationen je Lauf (bei POP = 100: 40 000 Evaluationen)
STUDY_BUDGET = POP * STUDY_GENS
LONG_SEEDS = 100                             # Läufe je Verfahren auf Stufe 4 mit längerer Steuerfolge
LONG_STEPS = 300                             # Länge der Steuerfolge im Langlauf-Experiment (Stufe 4)
# Fälle der vorgerechneten Studie: Schlüssel -> (Stufe, Länge der Steuerfolge, Zahl der Seeds)
CASES = {"l3": (3, STEPS, STUDY_SEEDS), "l4": (4, STEPS, STUDY_SEEDS), "l4long": (4, LONG_STEPS, LONG_SEEDS)}
CASE_LABELS = {"l3": "Stufe 3 (140 Schritte)", "l4": "Stufe 4 (140 Schritte)", "l4long": "Stufe 4 (300 Schritte)"}

GENS_MIN, GENS_MAX, GENS_STEP, DEFAULT_GENS = 10, 200, 10, 100      # Regler: Generationen des Live-Laufs
DEFAULT_LEVEL = 3
SEED_MAX = 999999
DEFAULT_SEED = 35
DEFAULT_COMPARATOR = "novelty"

PRESET_ORDER = ("Falle: MAP-Elites gegen Novelty", "Feine Zellen", "Grobe Zellen", "Schlangenlinie")


def _preset(level=DEFAULT_LEVEL, gens=DEFAULT_GENS, cell=DEFAULT_CELL, comparator=DEFAULT_COMPARATOR):
    return {"level": level, "gens": gens, "seed": DEFAULT_SEED, "cell": cell, "comparator": comparator}


PRESETS = {
    "Falle: MAP-Elites gegen Novelty": _preset(),
    "Feine Zellen": _preset(cell=1, gens=200),
    "Grobe Zellen": _preset(cell=4),
    "Schlangenlinie": _preset(level=4, gens=200),
}
# Zahlen aus der vorgerechneten Studie; tests/test_claims.py rechnet jede nach
PRESET_HELP = {
    "Falle: MAP-Elites gegen Novelty": "Stufe 3, Zellgröße 2: MAP-Elites und Novelty belegen beide alle 144 Zellen und lösen 20 von 20 Läufen; der QD-Score liegt bei MAP-Elites mit 102.96 um 20 % über dem der Novelty-Suche (86.01), die beste Direktheit bei 0.993 gegen 0.946.",
    "Feine Zellen": "Zellgröße 1 (465 Zellen): MAP-Elites belegt im Mittel 465.0 von 465 Zellen, braucht auf Stufe 3 aber im Median 3 075.5 Evaluationen bis zum Ziel (mit Zellgröße 1 wählt es die Eltern aus bis zu 465 Zellen), Novelty 988.5.",
    "Grobe Zellen": "Zellgröße 4 (36 Zellen): MAP-Elites erreicht das Ziel auf Stufe 3 im Median nach 870.5 Evaluationen, schneller als mit feineren Zellen; der QD-Score (28.31) ist klein, weil es nur 36 Zellen gibt.",
    "Schlangenlinie": "Stufe 4, Zellgröße 2: MAP-Elites belegt im Mittel 85.9 von 144 Zellen, Novelty 90.8; der QD-Score ist trotzdem höher (59.29 gegen 51.60). Keines der beiden löst das Ziel mit 140 Schritten (0 von 20).",
}
