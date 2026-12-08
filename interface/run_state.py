"""Подготовка независимого расчёта и приём только актуального результата."""

from copy import deepcopy
from collections import Counter
from dataclasses import dataclass, field
from uuid import uuid4

from algorithm.genetic.evolution import RunInput, RunResult
from algorithm.genetic.initialization import PopulationResult
from algorithm.evaluation.fitness import TimeModel, unknown_required_speeds
from algorithm.models import AppConfig, ConditionKey, RouteContext
from config import validate_config
from interface.controls import UIState


@dataclass(frozen=True, slots=True)
class RunHandle:
    """Идентификатор и неизменяемый для UI вход фонового расчёта."""

    run_id: str
    run_input: RunInput


RUN_COLORS = ("#d67b35", "#268b74", "#8064b5", "#cf5571", "#397db7", "#a87e27")


@dataclass(frozen=True, slots=True)
class SavedRun:
    """Отдельный успешный запуск с собственными настройками и историей."""

    run_id: str
    config: AppConfig
    start: object
    end: object
    outcome: RunResult
    color: str
    condition_key: ConditionKey | None = None
    initial_population: tuple = ()
    segment_levels: tuple[tuple[str, int], ...] = ()


@dataclass(slots=True)
class RunStore:
    """До десяти запусков в памяти серверного процесса, включая перезагрузку страницы."""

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
    """Удалить запуск из текущей страницы и серверного хранилища."""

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
        state.latest_run = None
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


def build_condition_key(state: UIState) -> ConditionKey:
    """Сравнить только входные общие условия, исключив пресет и показ."""

    fitness = state.config.fitness
    manual = (fitness.time_reference_s, fitness.length_reference_m,
              fitness.complexity_reference) if fitness.normalization_mode == "manual" else (None, None, None)
    custom_weights = (fitness.weights if fitness.preset == "custom" else state.custom_weights)
    return ConditionKey(
        state.graph_version,
        id(state.normalized_roads) if state.normalized_roads is not None else None,
        (state.endpoint_a, state.endpoint_b), state.turn_rules.forbidden,
        tuple(sorted(state.traffic_levels.items(), key=lambda item: repr(item[0]))),
        tuple(sorted(state.segment_levels.items())), state.config.ga,
        fitness.penalties, (fitness.normalization_mode, *manual),
        (fitness.easy_length_delta, fitness.easy_time_delta), custom_weights,
    )


def build_run_snapshot(state: UIState) -> RunInput:
    """Скопировать вход запуска без ссылок на изменяемый UI и его будущий результат."""

    population = state.base_population or state.initial_population
    if not isinstance(population, PopulationResult) or state.routing_graph is None or state.normalized_roads is None:
        raise ValueError("P0 or road graph is unavailable")
    frozen_config = deepcopy(state.config)
    return RunInput(
        tuple(deepcopy(population.population)), frozen_config,
        RouteContext(deepcopy(state.routing_graph), state.endpoint_a, state.endpoint_b,
                     deepcopy(state.turn_rules)),
        deepcopy(dict(state.normalized_roads.edges)),
        traffic_levels=deepcopy(state.traffic_levels),
        auto_scales=deepcopy(state.base_scales),
    )


def start_run(state: UIState) -> tuple[RunHandle | None, str | None]:
    """Проверить готовность и снять копию всех условий до запуска потока."""

    if state.active_run_id is not None:
        return None, "Расчёт уже выполняется"
    if state.initial_population_running:
        return None, "Формирование P0 ещё выполняется"
    if state.pending_change is not None:
        return None, "Завершите изменение условий перед расчётом"
    report = validate_config(state.config)
    if not report.ready_for_run:
        return None, "; ".join((*report.errors, *report.unresolved))
    population = state.base_population or state.initial_population
    if not isinstance(population, PopulationResult) or population.error is not None:
        return None, "Сначала сформируйте полную P0"
    if (state.routing_graph is None or state.normalized_roads is None
            or state.endpoint_a is None or state.endpoint_b is None):
        return None, "Дорожный граф или точки A/B не готовы"
    if len(population.population) != state.config.ga.population_size:
        return None, "Размер P0 не совпадает с N"
    condition_key = build_condition_key(state)
    run_input = build_run_snapshot(state)
    missing_speeds = unknown_required_speeds(
        run_input.routes, TimeModel(run_input.roads, run_input.traffic_levels),
    )
    if missing_speeds:
        classes = Counter(
            str(run_input.roads[edge_id].raw_attributes.get("highway", "без класса"))
            if edge_id in run_input.roads and run_input.roads[edge_id].raw_speed is None
            else "неоднозначный maxspeed"
            for edge_id in missing_speeds
        )
        details = ", ".join(f"{name}: {count}" for name, count in sorted(classes.items()))
        return None, f"Неизвестна скорость {len(missing_speeds)} доступных рёбер дороги ({details})"
    run_id = uuid4().hex
    state.active_run_id = run_id
    state.active_run_input = run_input
    state.active_condition_key = condition_key
    state.run_status = "running"
    state.run_error = None
    if state.refresh_run is not None:
        state.refresh_run()
    return RunHandle(run_id, run_input), None


def apply_run_completion(state: UIState, run_id: str, outcome: RunResult) -> bool:
    """Сохранить успех или ошибку лишь для текущего запуска страницы."""

    if state.active_run_id != run_id:
        return False
    run_input = state.active_run_input
    condition_key = state.active_condition_key
    state.active_run_id = None
    state.active_run_input = None
    state.active_condition_key = None
    state.run_status = outcome.status
    state.run_error = outcome.error
    state.latest_run = outcome
    if outcome.status == "completed":
        state.run_results.append(outcome)
        del state.run_results[:-10]
        if isinstance(run_input, RunInput):
            append_run_result(state, run_id, run_input, outcome, condition_key)
            if state.series_condition_key is None:
                state.series_condition_key = condition_key
        state.generation_history = list(outcome.history)
        state.selected_run_id = run_id
        state.generation_index = 0
    if state.refresh_run is not None:
        state.refresh_run()
    if outcome.status == "completed" and state.refresh_run_overlays is not None:
        state.refresh_run_overlays()
    if outcome.status == "completed" and state.refresh_playback is not None:
        state.refresh_playback()
    if outcome.status == "completed" and state.refresh_charts is not None:
        state.refresh_charts()
    if outcome.status == "completed" and state.refresh_runs is not None:
        state.refresh_runs()
    return True


def append_run_result(state: UIState, run_id: str, run_input: RunInput,
                      outcome: RunResult, condition_key: ConditionKey | None = None) -> SavedRun:
    """Добавить завершённый запуск с новым ID, включая повтор того же пресета."""

    if outcome.status != "completed":
        raise ValueError("only completed runs can be compared")
    if any(run.run_id == run_id for run in state.saved_runs):
        raise ValueError("duplicate run ID")
    record = SavedRun(
        run_id, run_input.config,
        run_input.routes.start, run_input.routes.end, outcome,
        RUN_COLORS[len(state.saved_runs) % len(RUN_COLORS)],
        condition_key=condition_key,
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
    """Переключить только сохранённую историю выбранного запуска."""

    if state.active_run_id is not None:
        return False
    record = next((run for run in state.saved_runs if run.run_id == run_id), None)
    if record is None:
        return False
    state.selected_run_id = run_id
    state.latest_run = record.outcome
    state.run_status = "completed"
    state.run_error = None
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
