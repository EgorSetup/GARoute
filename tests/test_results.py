"""Независимые запуски пресетов и выбор их сохранённой истории."""

from dataclasses import replace

from algorithm.genetic.evolution import run_evolution
from algorithm.genetic.initialization import PopulationResult
from algorithm.evaluation.fitness import resolve_preset
from algorithm.evaluation.normalization import NormalizationScales
from algorithm.models import RouteContext
from data.road_graph import NormalizedRoadData
from data.traffic import SegmentCollection
from interface.controls import UIState
from interface.results import restore_initial_population, transfer_settings
from interface.run_state import RunStore, apply_run_completion, select_run, start_run
from test_evolution import production_input


def prepared_state(context: RouteContext) -> UIState:
    source = production_input(context)
    state = UIState(config=source.config, routing_graph=context.graph,
                    turn_rules=context.turn_rules, endpoint_a=context.start, endpoint_b=context.end)
    state.normalized_roads = NormalizedRoadData(context.graph, source.roads, {}, (), (), {})
    state.base_population = PopulationResult(source.initial_population, 4, 4, ())
    state.initial_population = state.base_population
    state.base_scales = NormalizationScales(1, 3.5, 1)
    return state


def completed(state: UIState) -> str:
    handle, error = start_run(state)
    assert handle is not None and error is None
    result = run_evolution(handle.run_input)
    assert result.status == "completed", result.error
    assert apply_run_completion(state, handle.run_id, result)
    return handle.run_id


def switch_preset(state: UIState, preset: str) -> None:
    state.config = replace(state.config, fitness=replace(
        state.config.fitness, preset=preset, weights=resolve_preset(preset),
    ))


def test_presets_accumulate(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    first = completed(state)
    switch_preset(state, "fast")
    second = completed(state)
    assert first != second and len(state.saved_runs) == len(state.run_results) == 2
    assert [run.config.fitness.preset for run in state.saved_runs] == ["short", "fast"]
    assert state.saved_runs[0].outcome.history[0].population[0].route == state.saved_runs[1].outcome.history[0].population[0].route
    assert state.saved_runs[0].outcome.scales == state.saved_runs[1].outcome.scales == state.base_scales


def test_three_presets_share_exact_p0_chromosomes(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    expected = tuple(route.edges for route in state.base_population.population)
    actual = []
    for preset in ("fast", "short", "easy"):
        switch_preset(state, preset)
        completed(state)
        actual.append(tuple(person.route.edges for person in state.saved_runs[-1].outcome.history[0].population))
    assert actual == [expected] * 3
    assert len(state.saved_runs) == 3


def test_failed_generation_retains_diagnostic_data(route_context: RouteContext) -> None:
    outcome = run_evolution(production_input(route_context, max_copies=1, attempts_per_slot=1))
    assert outcome.status == "failed" and outcome.failed_generation is not None
    assert outcome.failed_generation.attempts >= 1
    assert outcome.failed_generation.rejections


def test_run_metadata(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    run_id = completed(state)
    record = state.saved_runs[0]
    assert (record.run_id, record.start, record.end) == (run_id, 1, 6)
    assert record.outcome.best is not None and record.outcome.best.metrics is not None
    assert record.outcome.stop_reason == "generation_limit"


def test_same_route_different_presets(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    completed(state)
    switch_preset(state, "fast")
    completed(state)
    assert state.saved_runs[0].outcome.best.route == state.saved_runs[1].outcome.best.route
    assert state.saved_runs[0].run_id != state.saved_runs[1].run_id


def test_select_own_history(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    first = completed(state)
    switch_preset(state, "fast")
    second = completed(state)
    refreshed = []
    state.refresh_charts = lambda: refreshed.append(state.selected_run_id)
    assert select_run(state, first)
    assert state.generation_history == list(state.saved_runs[0].outcome.history)
    assert state.generation_index == 0
    assert refreshed == [first]
    assert not select_run(state, "missing")


def test_repeated_preset_policy(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    first = completed(state)
    second = completed(state)
    assert first != second and len(state.saved_runs) == 2
    assert all(run.config.fitness.preset == "short" for run in state.saved_runs)
    assert state.base_population.population == tuple(
        person.route for person in state.saved_runs[0].outcome.history[0].population
    )


def test_easy_uses_same_p0_and_shared_scales(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    base = state.base_population.population
    state.initial_population = PopulationResult((base[0], base[1], base[2], base[0]), 4, 1, ())
    state.initial_population_preset = "easy"
    switch_preset(state, "easy")
    completed(state)
    record = state.saved_runs[0]
    assert record.outcome.scales == state.base_scales
    assert tuple(person.route for person in record.outcome.history[0].population) == base
    assert state.base_population.population == base


def test_last_ten_runs_survive_new_page_state(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    store = RunStore()
    state.run_store = store
    for _ in range(11):
        completed(state)
    reopened = UIState(saved_runs=list(store.runs), run_store=store)
    assert len(state.saved_runs) == len(reopened.saved_runs) == 10
    assert reopened.saved_runs == store.runs
    assert reopened.saved_runs[-1].run_id == state.selected_run_id


def test_saved_card_actions_restore_settings_and_p0(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    completed(state)
    record = state.saved_runs[0]
    state.traffic_segments = SegmentCollection((), ())
    shown = []
    state.show_saved_best = lambda run: shown.append(run.run_id)
    switch_preset(state, "fast")
    assert transfer_settings(state, record)
    assert state.config == record.config and shown == [record.run_id]
    assert state.base_population.population == record.initial_population
    switch_preset(state, "fast")
    assert restore_initial_population(state, record)
    assert state.config.fitness.preset == "fast"
    assert state.base_population.population == record.initial_population
