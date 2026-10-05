"""AppTest-Rauchtests: Voreinstellung, jedes Preset, alle Stufen, Zellgrößen und Vergleichsverfahren, Randwerte, lokale Regler, Würfel-Knopf, Permalink-Grenzen, Abschnitte, Footer."""

import random
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import me_constants as C

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _run(**state):
    at = AppTest.from_file(APP, default_timeout=600)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    return at


def _ok(at):
    assert not at.exception, [e.value for e in at.exception]


def _metric(at, label):
    return next(m.value for m in at.metric if m.label == label)


def test_default_run_has_no_exception_and_shows_the_reference_values():
    at = _run()
    _ok(at)
    assert _metric(at, "Kürzester Weg") == "49 Zellen" and _metric(at, "Fitness-Distanz-Korrelation") == "0.69" and _metric(at, "Fallen (lokale Minima)") == "1" and _metric(at, "Freie Zellen") == "465"
    assert _metric(at, "MAP-Elites: belegte Zellen").endswith("von 144") and _metric(at, "Vergleich: belegte Zellen").endswith("von 144")
    assert len(at.get("plotly_chart")) == 10


def test_all_sections_are_present():
    at = _run()
    assert [s.value for s in at.subheader] == ["📐 Ein Lauf: MAP-Elites gegen ein Vergleichsverfahren", "🔬 Was bringt das Archiv? Die Studie über 20 Läufe",
                                               "🔬 Löst das Archiv die Schlangenlinie? Stufe 4 mit 300 Schritten", "🚧 Wo die Annahmen enden"]
    assert any(m.value.startswith("## 🔗 Wie täuschend ist diese Stufe?") for m in at.markdown)
    assert any("Diese Demo ist Teil des Portfolios" in c.value for c in at.caption)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_button_runs(name):
    at = _run()
    next(b for b in at.button if b.key == f"preset_{name}").click().run()
    _ok(at)
    p = C.PRESETS[name]
    assert (at.session_state["level_select"], at.session_state["gens_slider"], at.session_state["cell_select"], at.session_state["comparator_select"]) == (p["level"], p["gens"], p["cell"], p["comparator"])
    assert at.metric


@pytest.mark.parametrize("level", list(C.LEVELS))
def test_every_level_runs(level):
    at = _run(level_select=level, gens_slider=10)
    _ok(at)
    assert _metric(at, "MAP-Elites: belegte Zellen").split(" von ")[1] == "144"


@pytest.mark.parametrize("cell,total", [(1, "465"), (2, "144"), (4, "36")])
def test_every_cell_size_runs_and_names_the_number_of_archive_cells(cell, total):
    at = _run(cell_select=cell, gens_slider=20)
    _ok(at)
    assert _metric(at, "MAP-Elites: belegte Zellen").endswith(f"von {total}") and len(at.get("plotly_chart")) == 10


@pytest.mark.parametrize("comparator", C.COMPARATORS)
def test_every_comparator_runs(comparator):
    at = _run(comparator_select=comparator, gens_slider=20)
    _ok(at)
    assert len(at.get("plotly_chart")) == 10 and _metric(at, "Vergleich: QD-Score")


def test_the_live_info_names_both_methods_values():
    at = _run(gens_slider=30)
    text = next(i.value for i in at.info if i.value.startswith("Nach 30 Generationen hat MAP-Elites"))
    assert "Vergleich:" in text and "QD-Score" in text and "beste Direktheit" in text


def test_free_field_both_methods_fill_the_archive():
    at = _run(level_select=0, gens_slider=60)
    _ok(at)
    assert _metric(at, "Fallen (lokale Minima)") == "0" and int(_metric(at, "MAP-Elites: belegte Zellen").split(" von ")[0]) > 100


def test_the_solvability_line_names_the_steps_used():
    at = _run(level_select=4)
    assert any("136 von 140 Schritten benutzt" in c.value for c in at.caption)


@pytest.mark.parametrize("kw", [dict(gens_slider=10), dict(gens_slider=200), dict(cell_select=1, gens_slider=10), dict(cell_select=4, gens_slider=200), dict(level_select=3, gens_slider=200, seed_input=0),
                                dict(level_select=1, gens_slider=10, seed_input=999999, comparator_select="fitness"), dict(level_select=4, cell_select=1, comparator_select="random", gens_slider=40)])
def test_extreme_settings_run(kw):
    _ok(_run(**kw))


def test_the_study_table_lists_every_case_and_method():
    at = _run()
    table = next(m.value for m in at.markdown if m.value.startswith("| Fall | Verfahren |"))
    assert table.count("\n| ") == len(C.CASES) * len(C.METHODS) and "| 20 von 20 |" in table and "| 4 von 100 |" in table


def test_the_study_regulators_switch_cell_size_and_case():
    at = _run(study_cell_select=4, study_case_select="l4long")
    _ok(at)
    assert len(at.get("plotly_chart")) == 10 and any("36 Archivzellen" in m.value for m in at.markdown)


def test_the_study_info_states_the_quality_gain_and_the_coverage_loss():
    at = _run()
    text = next(i.value for i in at.info if i.value.startswith("**Stufe 3 (die Falle):**"))
    assert "um 20 % über dem der Novelty-Suche (86.01" in text and "p < 0.001" in text and "Der Gewinn liegt in der Qualität je Zelle, nicht in mehr Zellen" in text and "weniger Zellen als Novelty (85.9 gegen 90.8" in text


def test_the_long_run_info_states_that_the_archive_does_not_help_on_the_serpentine():
    at = _run()
    text = next(i.value for i in at.info if i.value.startswith("Reine Novelty löst 11 von 100"))
    assert "nur 1 / 4 / 2" in text and "p = 0.005 / 0.105 / 0.018" in text and "nicht besser, eher schlechter" in text and "Deutung der Zahlen" in text


def test_dice_button_changes_the_seed_and_the_run(monkeypatch):
    """Der Würfel zieht sonst einen unseeded Zufalls-Seed; deshalb ist der gewürfelte Seed im Test fest."""
    monkeypatch.setattr(random, "randint", lambda a, b: 508145)
    at = _run(level_select=2)
    old_seed = at.session_state["seed_input"]
    old = (_metric(at, "MAP-Elites: QD-Score"), _metric(at, "Vergleich: QD-Score"))
    next(b for b in at.button if b.label == "🎲 Neuen Lauf würfeln").click().run()
    _ok(at)
    assert at.session_state["seed_input"] == 508145 != old_seed
    assert (_metric(at, "MAP-Elites: QD-Score"), _metric(at, "Vergleich: QD-Score")) != old


def test_permalink_values_are_clamped_and_snapped():
    at = AppTest.from_file(APP, default_timeout=600)
    at.query_params["level"] = "9"
    at.query_params["gens"] = "104"
    at.query_params["cell"] = "3"
    at.query_params["comparator"] = "fitness"
    at.run()
    _ok(at)
    assert at.session_state["level_select"] == 4 and at.session_state["gens_slider"] == 100 and at.session_state["cell_select"] == 2 and at.session_state["comparator_select"] == "fitness"


def test_permalink_ignores_garbage():
    at = AppTest.from_file(APP, default_timeout=600)
    at.query_params["level"] = "viele"
    at.query_params["seed"] = "nan"
    at.query_params["comparator"] = "me2"
    at.query_params["cell"] = "0"
    at.run()
    _ok(at)
    assert at.session_state["level_select"] == C.DEFAULT_LEVEL and at.session_state["seed_input"] == C.DEFAULT_SEED and at.session_state["comparator_select"] == C.DEFAULT_COMPARATOR
    assert at.session_state["cell_select"] == 1                                               # 0 liegt unter der Grenze und wird auf 1 gehoben


def test_no_sentence_wide_comma_replacement_in_the_app_source():
    """Regressionsschutz: `.replace(",", ".")` auf einem ganzen (verketteten) Satz macht aus Kommas im Fließtext Punkte; Tausender nur über `fmt_int`."""
    source = Path(APP).read_text(encoding="utf-8")
    assert '.replace(",", ".")' not in source
