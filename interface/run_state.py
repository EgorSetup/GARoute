"""Подготовка независимого расчёта и приём только актуального результата."""

from copy import deepcopy
from dataclasses import dataclass, field
from uuid import uuid4

from algorithm.genetic.evolution import RunInput, RunResult
from algorithm.genetic.initialization import PopulationResult
from algorithm.evaluation.fitness import TimeModel, all_required_speeds_known
from algorithm.models import AppConfig, RouteContext
from config import validate_config
from interface.controls import UIState


@dataclass(frozen=True, slots=True)
class RunHandle:
    """Идентификатор запуска и его зафиксированные входные данные."""

    run_id: str
    run_input: RunInput


RUN_COLORS = ("#d67b35", "#268b74", "#8064b5", "#cf5571", "#397db7", "#a87e27")


@dataclass(frozen=True, slots=True)
class SavedRun:
    """Сохранённые настройки и результат одного запуска."""

    run_id: str
    config: AppConfig
    start: object
    end: object
    outcome: RunResult
    color: str
    initial_population: tuple = ()
    segment_levels: tuple[tuple[str, int], ...] = ()


@dataclass(slots=True)
class RunStore:
    """Хранилище последних десяти запусков."""

    runs: list[SavedRun] = field(default_factory=list)

    def add(self, record: SavedRun) -> None:
        self.runs.append(record)
        del self.runs[:-10]

    def remove(self, run_id: str) -> SavedRun | None:
        record = next((item for item in self.runs if item.run_id == run_id), None)
        if record is not None:
            self.runs.remove(record)
        return record


def delete_saved_run(state: UIState, run_id: str) -> bool:
    """Удалить запуск из истории."""

    record = next((item for item in state.saved_runs if item.run_id == run_id), None)
    if record is None:
        return False
    if isinstance(state.run_store, RunStore):
        state.run_store.remove(run_id)
        state.saved_runs = list(state.run_store.runs)
    else:
        state.saved_runs.remove(record)
    if state.selected_run_id == run_id:
        state.selected_run_id = None
        state.generation_history = []
        state.generation_index = 0
        state.run_status = "idle"
        state.displayed_run_id = None
        if state.show_generation_frame is not None:
            state.show_generation_frame(None)
        for callback in (state.refresh_playback, state.refresh_charts,
                         state.refresh_run_overlays):
            if callback is not None:
                callback()
    if state.refresh_runs is not None:
        state.refresh_runs()
    return True


def build_run_snapshot(state: UIState) -> RunInput:
    """Скопировать данные расчёта в отдельный снимок."""

    population = state.base_population or state.initial_population
    if not isinstance(population, PopulationResult) or state.routing_graph is None or state.normalized_roads is None:
        raise ValueError("Нет начальной популяции или дорожного графа для расчёта")
    frozen_config = deepcopy(state.config)
    return RunInput(
        tuple(deepcopy(population.population)), frozen_config,
        RouteContext(deepcopy(state.routing_graph), state.endpoint_a, state.endpoint_b,
                     deepcopy(state.turn_rules)),
        deepcopy(dict(state.normalized_roads.edges)),
        traffic_levels=deepcopy(state.traffic_levels),
        auto_scales=deepcopy(state.base_scales),
    )


def start_run(state: UIState) -> RunHandle | None:
    """Проверить готовность и начать новый расчёт."""

    if state.active_run_id is not None:
        return None
    if state.initial_population_running:
        return None
    report = validate_config(state.config)
    if not report.ready_for_run:
        return None
    population = state.base_population or state.initial_population
    if (not isinstance(population, PopulationResult)
            or len(population.population) != state.config.ga.population_size):
        return None
    if (state.routing_graph is None or state.normalized_roads is None
            or state.endpoint_a is None or state.endpoint_b is None):
        return None
    run_input = build_run_snapshot(state)
    if not all_required_speeds_known(
        run_input.routes, TimeModel(run_input.roads, run_input.traffic_levels),
    ):
        return None
    run_id = uuid4().hex
    state.active_run_id = run_id
    state.active_run_input = run_input
    state.run_status = "running"
    if state.refresh_run is not None:
        state.refresh_run()
    return RunHandle(run_id, run_input)


def apply_run_completion(state: UIState, run_id: str, outcome: RunResult) -> bool:
    """Сохранить результат завершившегося расчёта."""

    if state.active_run_id != run_id:
        return False
    run_input = state.active_run_input
    state.active_run_id = None
    state.active_run_input = None
    state.run_status = outcome.status
    successful_refreshes = ()
    if outcome.status == "completed":
        if isinstance(run_input, RunInput):
            _save_completed_run(state, run_id, run_input, outcome)
        state.generation_history = list(outcome.history)
        state.selected_run_id = run_id
        state.generation_index = 0
        successful_refreshes = (
            state.refresh_run_overlays, state.refresh_playback,
            state.refresh_charts, state.refresh_runs,
        )
    if state.refresh_run is not None:
        state.refresh_run()
    for refresh in successful_refreshes:
        if refresh is not None:
            refresh()
    return True


def _save_completed_run(state: UIState, run_id: str, run_input: RunInput,
                        outcome: RunResult) -> SavedRun:
    """Сохранить завершённый запуск в историю."""

    if any(run.run_id == run_id for run in state.saved_runs):
        raise ValueError("Идентификатор запуска уже используется")
    record = SavedRun(
        run_id, run_input.config,
        run_input.routes.start, run_input.routes.end, outcome,
        RUN_COLORS[len(state.saved_runs) % len(RUN_COLORS)],
        initial_population=tuple(run_input.initial_population),
        segment_levels=tuple(sorted(state.segment_levels.items())),
    )
    if isinstance(state.run_store, RunStore):
        state.run_store.add(record)
        state.saved_runs = list(state.run_store.runs)
    else:
        state.saved_runs.append(record)
        del state.saved_runs[:-10]
    return record


def select_run(state: UIState, run_id: str) -> bool:
    """Показать выбранный запуск из истории."""

    if state.active_run_id is not None:
        return False
    record = next((run for run in state.saved_runs if run.run_id == run_id), None)
    if record is None:
        return False
    state.selected_run_id = run_id
    state.run_status = "completed"
    state.generation_history = list(record.outcome.history)
    state.generation_index = 0
    if state.refresh_playback is not None:
        state.refresh_playback()
    if state.refresh_charts is not None:
        state.refresh_charts()
    if state.refresh_runs is not None:
        state.refresh_runs()
    if state.refresh_run is not None:
        state.refresh_run()
    return True
