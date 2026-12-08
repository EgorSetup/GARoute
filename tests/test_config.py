"""Проверки стартовой конфигурации приложения."""

from dataclasses import replace
from math import inf, nan

from config import default_config, validate_config, working_penalty_defaults


def test_known_defaults() -> None:
    config = default_config()

    assert config.ga.population_size == 10
    assert config.ga.elite_count == 2
    assert config.ga.crossover_probability == 0.8
    assert config.ga.mutation_probability == 0.3
    assert config.ga.max_generations == 50
    assert config.ga.max_copies == 2
    assert config.ga.attempts_per_slot == 300
    assert config.ga.tournament_size == 3
    assert config.ga.initial_length_factor == 3.0
    assert (config.ga.min_waypoints, config.ga.max_waypoints) == (1, 4)
    assert config.ga.segment_length_m == 500.0
    assert config.ga.mutation_method == "A"
    assert validate_config(config).errors == ()


def test_invalid_elitism() -> None:
    config = default_config()
    invalid = replace(config, ga=replace(config.ga, elite_count=10))

    report = validate_config(invalid)

    assert any("Число элитных особей" in error for error in report.errors)
    assert not report.ready_for_run


def test_bad_integer_input_is_reported() -> None:
    config = default_config()
    invalid = replace(config, ga=replace(config.ga, population_size="10", min_waypoints="1"))

    report = validate_config(invalid)

    assert any("Размер популяции" in error for error in report.errors)
    assert any("Минимальное число промежуточных точек" in error for error in report.errors)


def test_nonfinite_values() -> None:
    config = default_config()
    invalid_ga = replace(config.ga, mutation_probability=nan)
    invalid_fitness = replace(config.fitness, time_reference_s=inf)

    report = validate_config(replace(config, ga=invalid_ga, fitness=invalid_fitness))

    assert any("Вероятность мутации" in error for error in report.errors)
    assert any("Эталон времени" in error for error in report.errors)
    assert not report.ready_for_run


def test_fast_auto_defaults_are_ready() -> None:
    config = default_config()
    report = validate_config(config)

    assert config.ga.random_weight_strength == 1.0
    assert config.ga.stagnation_window == 10
    assert config.fitness.preset == "fast"
    assert config.fitness.weights == (1, 0, 0)
    assert config.fitness.normalization_mode == "auto"
    assert config.fitness.penalties == working_penalty_defaults()
    assert config.fitness.time_reference_s is None
    assert report.unresolved == ()
    assert report.ready_for_run


def test_fixed_preset_weights_cannot_be_overridden() -> None:
    config = default_config()
    invalid = replace(config, fitness=replace(config.fitness, preset="easy", weights=(0.2, 0.1, 0.7)))
    assert any("фиксированные" in error for error in validate_config(invalid).errors)
