"""Изменения условий применяются без окна, карточки остаются."""

import pytest

from algorithm.genetic.evolution import run_evolution
from algorithm.models import RouteContext
from data.traffic import CoveredInterval, SegmentCollection, VisualSegment
from interface.controls import (
    UIState, propose_fitness_change, propose_penalty_change, propose_setting_change,
    propose_traffic_edit, request_condition_change, select_endpoint,
)
from interface.run_state import apply_run_completion, start_run
from test_results import completed, prepared_state


def two_run_state(context: RouteContext) -> UIState:
    state = prepared_state(context)
    completed(state)
    request_condition_change(state, propose_fitness_change(state, "preset", "fast"))
    completed(state)
    return state


@pytest.mark.parametrize("kind", ("endpoint_a", "endpoint_b", "traffic", "ga",
                                   "penalty", "easy_limit", "normalization", "max_generations"))
def test_change_preserves_cards_and_clears_current(route_context: RouteContext, kind: str) -> None:
    state = two_run_state(route_context)
    if kind == "traffic":
        edge = state.normalized_roads.edges[(1, 2, 0)]
        segment = VisualSegment("test", 1, "Тест", edge.geometry_lonlat, edge.length_m,
                                (CoveredInterval(edge.edge_id, 0, edge.length_m),))
        state.traffic_segments = SegmentCollection((segment,), (), ((edge.edge_id, edge.length_m),))
    changes = {
        "endpoint_a": lambda: select_endpoint(state, "A", 2),
        "endpoint_b": lambda: select_endpoint(state, "B", 5),
        "traffic": lambda: propose_traffic_edit(state, "test", 1),
        "ga": lambda: propose_setting_change(state, "population_size", 5),
        "penalty": lambda: propose_penalty_change(state, 0, 3),
        "easy_limit": lambda: propose_fitness_change(state, "easy_length_delta", 60),
        "normalization": lambda: propose_fitness_change(state, "normalization_mode", "manual"),
        "max_generations": lambda: propose_setting_change(state, "max_generations", 4),
    }
    saved = tuple(state.saved_runs)
    change = changes[kind]()
    assert not change.errors
    assert not request_condition_change(state, change).errors
    assert state.pending_change is None
    assert tuple(state.saved_runs) == saved
    assert len(state.run_results) == 2 and state.generation_history
    assert state.selected_run_id == saved[-1].run_id
    if kind in ("endpoint_a", "endpoint_b", "traffic", "ga"):
        assert state.base_population is None
    else:
        assert state.base_population is not None


def test_preset_switch_keeps_current_p0_and_cards(route_context: RouteContext) -> None:
    state = two_run_state(route_context)
    population = state.base_population
    saved = tuple(state.saved_runs)
    request_condition_change(state, propose_fitness_change(state, "preset", "short"))
    assert state.base_population is population
    assert tuple(state.saved_runs) == saved
    assert state.generation_history


def test_fixed_preset_weight_edit_becomes_custom() -> None:
    state = UIState()
    request_condition_change(state, propose_fitness_change(state, "weights", (80, 10, 10)))
    assert state.config.fitness.preset == "custom"
    assert state.config.fitness.weights == (0.8, 0.1, 0.1)


def test_active_run_rejects_parameter_change(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    handle, error = start_run(state)
    assert handle is not None and error is None
    proposal = propose_setting_change(state, "population_size", 5)
    assert request_condition_change(state, proposal).errors
    outcome = run_evolution(handle.run_input)
    assert apply_run_completion(state, handle.run_id, outcome)
    assert not apply_run_completion(state, handle.run_id, outcome)
