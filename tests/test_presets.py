"""Presets: Vollständigkeit, gültige Werte, Permalink-Konstanten, Formatierer."""

import pytest

import me_constants as C
import me_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP) == set(C.PRESET_ORDER) and len(C.PRESETS) == 4
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS) and C.PRESET_HELP[name]


def test_preset_values_are_valid_and_match_the_setting_specs():
    for preset in C.PRESETS.values():
        assert preset["level"] in C.LEVELS and C.GENS_MIN <= preset["gens"] <= C.GENS_MAX and P.snap_gens(preset["gens"]) == preset["gens"]
        assert preset["cell"] in C.CELL_SIZES and preset["comparator"] in C.COMPARATORS
        for key, state_key in P.PRESET_KEYS.items():
            P.SETTING_SPECS[state_key].caster(preset[key])


def test_preset_names_state_the_values_they_set():
    assert C.PRESETS["Feine Zellen"]["cell"] == 1 and C.PRESETS["Grobe Zellen"]["cell"] == 4 and C.PRESETS["Schlangenlinie"]["level"] == 4
    assert C.PRESETS["Falle: MAP-Elites gegen Novelty"]["comparator"] == "novelty" and C.PRESETS["Falle: MAP-Elites gegen Novelty"]["level"] == 3


def test_default_preset_equals_the_default_settings():
    p = C.PRESETS["Falle: MAP-Elites gegen Novelty"]
    assert (p["level"], p["gens"], p["seed"], p["cell"], p["comparator"]) == (C.DEFAULT_LEVEL, C.DEFAULT_GENS, C.DEFAULT_SEED, C.DEFAULT_CELL, C.DEFAULT_COMPARATOR)


def test_bounds_and_url_params():
    assert P.bounds("seed_input") == (0, C.SEED_MAX) and P.bounds("gens_slider") == (10, 200) and P.bounds("level_select") == (0, 4) and P.bounds("cell_select") == (1, 4)
    assert len({spec.url_param for spec in P.SETTING_SPECS.values()}) == len(P.SETTING_SPECS) == 5


@pytest.mark.parametrize("value,expected", [(0, 10), (14, 10), (16, 20), (104, 100), (106, 110), (999, 200)])
def test_generations_snap_to_the_step_from_the_lower_bound(value, expected):
    assert P.snap_gens(value) == expected


@pytest.mark.parametrize("value,expected", [(1, 1), (2, 2), (3, 2), (4, 4)])
def test_cell_sizes_snap_to_the_nearest_allowed_value_and_ties_go_down(value, expected):
    """3 liegt zwischen 2 und 4: bei Gleichstand gewinnt der kleinere Wert."""
    assert P.snap_to_option("cell_select", value) == expected


@pytest.mark.parametrize("value", C.COMPARATORS)
def test_comparator_caster_accepts_the_three_comparators(value):
    assert P.SETTING_SPECS["comparator_select"].caster(value) == value


@pytest.mark.parametrize("value", ["me2", "map-elites", "", 3, None, ["novelty"]])
def test_comparator_caster_refuses_everything_else(value):
    with pytest.raises(ValueError):
        P.SETTING_SPECS["comparator_select"].caster(value)


def test_method_tables_are_consistent():
    assert set(C.METHOD_LABELS) == set(C.METHOD_GROUP) == set(C.METHODS) and set(C.COMPARATORS) | set(C.ME_CELL) == set(C.METHODS)
    assert [C.ME_CELL[m] for m in ("me1", "me2", "me4")] == [1, 2, 4] and set(C.METHOD_GROUP.values()) == set(C.GROUP_LABELS)


def test_formatters():
    assert C.fmt_int(40000) == "40 000" and C.fmt_med(None) == "–" and C.fmt_med(988.5) == "988.5" and C.fmt_med(1195.0) == "1 195" and C.fmt_med(3075.5) == "3 075.5"
