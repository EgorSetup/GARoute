"""Изменение настроек ГА без зависимости от браузерных виджетов."""

import pytest

from interface.controls import (
    UIState,
    apply_setting_change,
    propose_fitness_change,
    rebalance_weight_percent,
    propose_setting_change,
    propose_penalty_change,
    propose_settings_reset,
    request_condition_change,
    cancel_change,
    confirm_change,
    validate_scales,
)
from config import default_config, penalty_catalog
from interface.layout import run_indicator_text


def test_run_indicator_shows_only_busy_or_error() -> None:
    state = UIState()
    assert run_indicator_text(state) == ""
    state.graph_loading = True
    assert run_indicator_text(state) == "Загрузка…"
    state.graph_loading = False
    state.graph_load_failed = True
    assert run_indicator_text(state) == "Ошибка"
    state.initial_population_running = True
    assert run_indicator_text(state) == "Загрузка…"
    state.initial_population_running = False
    state.graph_load_failed = False
    state.ui_error = True
    assert run_indicator_text(state) == "Ошибка"
    state.ui_error = False
    state.run_status = "failed"
    assert run_indicator_text(state) == "Ошибка"


def test_config_roundtrip() -> None:
    state = UIState()
    pending = propose_setting_change(state, "population_size", 12)

    assert pending.errors == ()
    assert state.config.ga.population_size == 10  # Предложение ещё не применено.
    apply_setting_change(state, pending)
    assert state.config.ga.population_size == 12
    assert propose_setting_change(state, "population_size", 13).errors
    two = propose_setting_change(state, "population_size", 2)
    assert not two.errors
    apply_setting_change(state, two)
    assert state.config.ga.elite_count == 1
    assert state.config.ga.tournament_size == 2

    probability = propose_setting_change(state, "crossover_percent", 65)
    apply_setting_change(state, probability)
    assert state.config.ga.crossover_probability == 0.65


def test_settings_reset_preserves_map_conditions_and_confirms_results() -> None:
    state = UIState()
    state.endpoint_a, state.endpoint_b = 1, 2
    state.segment_levels["road"] = 3
    state.layer_visibility["map"] = False
    apply_setting_change(state, propose_setting_change(state, "population_size", 5))
    apply_setting_change(state, propose_fitness_change(state, "preset", "custom"))
    apply_setting_change(state, propose_fitness_change(state, "weights", (20, 30, 50)))
    state.initial_population = object()
    state.run_results.append(object())

    request_condition_change(state, propose_settings_reset(state))
    assert state.pending_change is None

    assert state.config == default_config()
    assert state.custom_weights is None
    assert (state.endpoint_a, state.endpoint_b) == (1, 2)
    assert state.segment_levels == {"road": 3}
    assert state.layer_visibility["map"] is False
    assert state.initial_population is None
    assert len(state.run_results) == 1


def test_mutation_choice() -> None:
    state = UIState()
    apply_setting_change(state, propose_setting_change(state, "mutation_method", "B"))
    assert state.config.ga.mutation_method == "B"

    invalid = propose_setting_change(state, "mutation_method", "C")
    assert invalid.errors
    assert state.config.ga.mutation_method == "B"


def test_stagnation_controls() -> None:
    state = UIState()
    assert apply_setting_change(state, propose_setting_change(state, "stagnation_enabled", True))
    assert apply_setting_change(state, propose_setting_change(state, "stagnation_window", 3))
    assert apply_setting_change(state, propose_setting_change(state, "random_weight_strength", 0.5))
    assert (state.config.ga.stagnation_enabled, state.config.ga.stagnation_window,
            state.config.ga.random_weight_strength) == (True, 3, 0.5)
    assert propose_setting_change(state, "stagnation_enabled", "yes").errors
    assert propose_setting_change(state, "stagnation_window", 0).errors
    assert propose_setting_change(state, "random_weight_strength", 0).errors

def test_bad_input_does_not_change_state() -> None:
    state = UIState()
    invalid = propose_setting_change(state, "elite_count", 10)

    assert invalid.errors
    assert not apply_setting_change(state, invalid)
    assert state.config.ga.elite_count == 2


def test_preset_weights_and_custom_transition() -> None:
    state = UIState()
    assert apply_setting_change(state, propose_fitness_change(state, "preset", "fast"))
    assert state.config.fitness.weights == (1.0, 0.0, 0.0)
    assert propose_fitness_change(state, "weight_time", 40).errors
    edited = rebalance_weight_percent((100, 0, 0), 0, 80)
    assert edited == (80, 10, 10)
    assert apply_setting_change(state, propose_fitness_change(state, "weights", edited))
    assert state.config.fitness.preset == "custom"
    assert state.config.fitness.weights == (0.8, 0.1, 0.1)
    assert state.custom_weights == state.config.fitness.weights
    assert apply_setting_change(state, propose_fitness_change(state, "preset", "easy"))
    assert state.config.fitness.weights == (0.15, 0.10, 0.75)
    assert state.config.fitness.easy_length_delta == 0.5
    assert state.config.fitness.easy_time_delta == 0.5

    assert apply_setting_change(state, propose_fitness_change(state, "preset", "custom"))
    assert apply_setting_change(state, propose_fitness_change(state, "weights", (20, 30, 50)))
    assert state.config.fitness.weights == (0.2, 0.3, 0.5)
    assert propose_fitness_change(state, "weights", (20, 30, 40)).errors
    assert state.config.fitness.weights == (0.2, 0.3, 0.5)


def test_weight_rebalance_preserves_other_ratio() -> None:
    adjusted = rebalance_weight_percent((15, 10, 75), 0, 20)
    assert adjusted[0] == 20
    assert sum(adjusted) == pytest.approx(100)
    assert adjusted[1] / adjusted[2] == pytest.approx(10 / 75, abs=1e-4)


def test_switch_preset_refreshes_state_without_clearing_population() -> None:
    state = UIState()
    state.initial_population = object()
    refreshed = []
    state.refresh_run = lambda: refreshed.append(True)
    request_condition_change(state, propose_fitness_change(state, "preset", "short"))
    assert state.pending_change is None
    assert state.initial_population is not None
    assert state.config.fitness.preset == "short"
    assert refreshed == [True]


def test_manual_scales_positive() -> None:
    state = UIState()
    assert apply_setting_change(state, propose_fitness_change(state, "normalization_mode", "manual"))
    assert not validate_scales((600, 3000, 20)).errors
    for values in ((0, 3000, 20), (float("inf"), 3000, 20), (600, -1, 20)):
        assert validate_scales(values).errors
    assert propose_fitness_change(state, "time_reference_s", 0).errors
    assert apply_setting_change(state, propose_fitness_change(state, "time_reference_s", 600))
    assert state.config.fitness.time_reference_s == 600
    assert state.config.fitness.length_reference_m is None


def test_auto_scales_pending() -> None:
    state = UIState()
    assert apply_setting_change(state, propose_fitness_change(state, "normalization_mode", "auto"))
    assert state.config.fitness.time_reference_s is None
    assert state.config.fitness.length_reference_m is None
    assert state.config.fitness.complexity_reference is None
    assert propose_fitness_change(state, "time_reference_s", 600).errors


def test_reduced_penalty_catalog() -> None:
    catalog = penalty_catalog()
    assert tuple(item.id for item in catalog) == (
        "P02", "P03", "P10", "P11", "P12", "P13")
    assert len({item.name for item in catalog}) == 6
    assert all(item.evidence_note for item in catalog)
    assert catalog[2].name == "Пересечение трамвайных путей"
    assert catalog[2].working_points == 5


def test_penalty_change_applies_without_confirmation() -> None:
    state = UIState()
    assert state.config.fitness.penalties[0] == 5
    assert propose_penalty_change(state, 0, 16).errors
    assert propose_penalty_change(state, 0, float("nan")).errors
    state.initial_population = object()
    pending = propose_penalty_change(state, 0, 4)
    request_condition_change(state, pending)
    assert state.pending_change is None
    assert state.config.fitness.penalties[0] == 4
    assert state.initial_population is None
