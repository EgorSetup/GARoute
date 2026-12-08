"""Снимок входных данных не меняется вместе с состоянием страницы."""

from algorithm.models import RouteContext
from interface.controls import propose_setting_change, apply_condition_change
from interface.run_state import build_run_snapshot
from test_results import completed, prepared_state


def test_population_policy(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    snapshot = build_run_snapshot(state)
    base = state.base_population.population
    state.routing_graph[1][2][0]["length"] = 99
    state.traffic_levels[(1, 2, 0)] = 8
    assert snapshot.routes.graph[1][2][0]["length"] == 1
    assert snapshot.traffic_levels == {}
    assert snapshot.initial_population == base
    assert state.base_population.population == base


def test_changed_conditions_preserve_cards(route_context: RouteContext) -> None:
    state = prepared_state(route_context)
    completed(state)
    previous = tuple(state.saved_runs)
    apply_condition_change(state, propose_setting_change(state, "population_size", 5))
    assert tuple(state.saved_runs) == previous
    assert state.base_population is None
