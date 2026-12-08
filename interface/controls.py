"""Состояние интерфейса, которое позже свяжет виджеты с расчётом."""

from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Callable

import networkx as nx
from nicegui import ui
from nicegui.elements.number import Number

from algorithm.evaluation.penalties import PenaltyBreakdown
from algorithm.evaluation.normalization import NormalizationScales, validate_manual_scales
from algorithm.models import AppConfig, ConditionKey, EasyReferences, RouteContext, ValidationReport
from config import (
    EASY_DELTA_MAX, PRESET_WEIGHTS, default_config, penalty_catalog, validate_config,
    working_penalty_defaults,
)
from data.osm_loader import RoadData
from data.restrictions import TurnRules, apply_access_to_graph
from data.road_graph import NormalizedRoadData, check_reachability
from data.traffic import SegmentCollection, assign_edge_levels
from visualization.animation import PlaybackState


@dataclass(slots=True)
class UIState:
    """Хранить настройки и готовность графа отдельно от элементов NiceGUI."""

    config: AppConfig = field(default_factory=default_config)
    graph_loaded: bool = False
    graph_loading: bool = False
    graph_version: int = 0
    road_data: RoadData | None = None
    normalized_roads: NormalizedRoadData | None = None
    routing_graph: nx.MultiDiGraph | None = None
    traffic_segments: SegmentCollection | None = None
    segment_levels: dict[str, int] = field(default_factory=dict)
    traffic_levels: dict[tuple[object, object, object], int] = field(default_factory=dict)
    refresh_traffic: Callable[[], None] | None = None
    request_traffic_reset: Callable[[], None] | None = None
    refresh_traffic_controls: Callable[[], None] | None = None
    layer_visibility: dict[str, bool] = field(default_factory=lambda: {
        "graph": False, "traffic": True, "routes": True, "map": True,
    })
    refresh_layers: Callable[[], None] | None = None
    show_generation_frame: Callable[[object | None], None] | None = None
    refresh_playback: Callable[[], None] | None = None
    refresh_charts: Callable[[], None] | None = None
    turn_rules: TurnRules = field(default_factory=TurnRules)
    endpoint_a: object | None = None
    endpoint_b: object | None = None
    initial_population: object | None = None
    base_population: object | None = None
    base_scales: NormalizationScales | None = None
    initial_population_running: bool = False
    initial_population_preset: str | None = None
    initial_complexities: tuple[PenaltyBreakdown, ...] = ()
    initial_previews: tuple["RoutePreview", ...] = ()
    initial_scales: NormalizationScales | None = None
    initial_scale_error: str | None = None
    easy_references: EasyReferences | None = None
    easy_reference_error: str | None = None
    refresh_population_results: Callable[[], None] | None = None
    refresh_normalization: Callable[[], None] | None = None
    refresh_easy: Callable[[], None] | None = None
    clear_population_layers: Callable[[], None] | None = None
    custom_weights: tuple[float, float, float] | None = None
    map_mode: str = "view"
    refresh_map_controls: Callable[[], None] | None = None
    reset_settings: Callable[[], None] | None = None
    create_p0: Callable[[], object] | None = None
    load_roads: Callable[[], object] | None = None
    graph_load_failed: bool = False
    demo_mode: bool = False
    demo_point_a: tuple[float, float] | None = None
    demo_point_b: tuple[float, float] | None = None
    demo_segment_level: int = 1
    demo_map_clicks: int = 0
    demo_segment_clicks: int = 0
    playback: PlaybackState = field(default_factory=PlaybackState)
    run_results: list[object] = field(default_factory=list)
    saved_runs: list[object] = field(default_factory=list)
    generation_history: list[object] = field(default_factory=list)
    chart_data: dict[str, object] = field(default_factory=dict)
    selected_run_id: str | None = None
    active_run_id: str | None = None
    active_run_input: object | None = None
    active_condition_key: ConditionKey | None = None
    series_condition_key: ConditionKey | None = None
    run_status: str = "idle"
    run_error: str | None = None
    latest_run: object | None = None
    refresh_run: Callable[[], None] | None = None
    refresh_runs: Callable[[], None] | None = None
    refresh_run_overlays: Callable[[], None] | None = None
    highlighted_route_ids: set[str] = field(default_factory=set)
    pending_change: "PendingChange | None" = None
    pending_base_config: AppConfig | None = None
    change_demo_mode: bool = False


@dataclass(frozen=True, slots=True)
class PendingChange:
    """Предложение изменения до подтверждения общих условий расчёта."""

    key: str
    value: object
    candidate: AppConfig | None
    errors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RoutePreview:
    """Доступные метры/секунды особи P0 без подстановки неизвестной скорости."""

    length_m: float | None
    time_s: float | None
    error: str | None = None


SubmitChange = Callable[[PendingChange, Callable[[], None], Callable[[], None]], None]


def _setting_pair(label: str, value: float | int | None, minimum: float,
                  maximum: float | None, step: float, on_commit: Callable[[object], None]) -> Number:
    """Связать ползунок и ручной ввод; применять значение при отпускании ползунка."""

    upper = maximum if maximum is not None else max(minimum + 10 * step, (value or minimum) * 2)
    syncing = False
    with ui.element("div").classes("setting-row"):
        ui.label(label).classes("setting-row-label")

        def slide(event) -> None:
            nonlocal syncing
            if syncing:
                return
            syncing = True
            number.set_value(event.value)
            syncing = False

        slider = ui.slider(min=minimum, max=upper, step=step,
                           value=value if value is not None else minimum,
                           on_change=slide).props("dense")

        def type_number(event) -> None:
            nonlocal syncing
            if syncing:
                return
            entered = event.value
            if isinstance(entered, (int, float)) and isfinite(entered) and entered >= minimum:
                if maximum is None and entered > slider._props["max"]:
                    slider._props["max"] = entered * 2
                    slider.update()
                syncing = True
                slider.set_value(entered)
                syncing = False
            on_commit(entered)

        number = ui.number(value=value, min=minimum, max=maximum, step=step,
                           on_change=type_number).props("outlined dense")
        slider.on("change", lambda event: on_commit(
            event.args if isinstance(event.args, (int, float)) else slider.value
        ))
    return number


INTEGER_FIELDS = {
    "population_size", "elite_count", "max_generations", "max_copies",
    "attempts_per_slot", "tournament_size", "min_waypoints", "max_waypoints",
    "stagnation_window",
}
FLOAT_FIELDS = {"initial_length_factor", "segment_length_m", "random_weight_strength"}
PERCENT_FIELDS = {
    "crossover_percent": "crossover_probability",
    "mutation_percent": "mutation_probability",
}


def _numeric_input(value: object) -> float | None:
    """Прочитать число из виджета без принятия NaN и бесконечности."""

    if type(value) in (int, float):
        try:
            number = float(value)
        except OverflowError:
            return None
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return number if isfinite(number) else None


def propose_setting_change(state: UIState, key: str, value: object) -> PendingChange:
    """Проверить изменение, не затрагивая действующие настройки."""

    if key == "stagnation_enabled":
        if type(value) is not bool:
            return PendingChange(key, value, None, ("stagnation_enabled: нужно да/нет",))
        parsed = value
    elif key == "mutation_method":
        parsed = value
    elif key in INTEGER_FIELDS | FLOAT_FIELDS | PERCENT_FIELDS.keys():
        number = _numeric_input(value)
        if number is None:
            return PendingChange(key, value, None, (f"{key}: введите конечное число",))
        if key in INTEGER_FIELDS:
            if not number.is_integer():
                return PendingChange(key, value, None, (f"{key}: нужно целое число",))
            parsed = int(number)
        elif key in PERCENT_FIELDS:
            parsed = number / 100.0
        else:
            parsed = number
    else:
        return PendingChange(key, value, None, (f"{key}: неизвестная настройка",))

    field_name = PERCENT_FIELDS.get(key, key)
    candidate_ga = replace(state.config.ga, **{field_name: parsed})
    candidate = replace(state.config, ga=candidate_ga)
    errors = validate_config(candidate).errors
    return PendingChange(key, parsed, candidate if not errors else None, errors)


def apply_setting_change(state: UIState, pending: PendingChange) -> bool:
    """Применить проверенное предложение, если оно ещё допустимо."""

    if pending.candidate is None or pending.errors:
        return False
    if pending.key in ("endpoint_a", "endpoint_b"):
        setattr(state, pending.key, pending.value)
        return True
    if pending.key in ("traffic_edit", "traffic_reset"):
        segment_levels, edge_levels = pending.value
        if state.normalized_roads is None:
            return False
        graph, _ = apply_access_to_graph(state.normalized_roads, edge_levels)
        state.segment_levels = dict(segment_levels)
        state.traffic_levels = dict(edge_levels)
        state.routing_graph = graph
        if state.refresh_traffic is not None:
            state.refresh_traffic()
        return True
    state.config = pending.candidate
    if pending.key == "weights" and state.config.fitness.preset == "custom":
        state.custom_weights = state.config.fitness.weights
    elif pending.key == "settings_reset":
        state.custom_weights = None
    if state.refresh_population_results is not None:
        state.refresh_population_results()
    if state.refresh_run is not None:
        state.refresh_run()
    return True


def propose_display_change(state: UIState, key: str, value: object) -> PendingChange:
    """Проверить параметр показа, который не удаляет расчётную историю."""

    if key != "playback_speed":
        return PendingChange(key, value, None, ("Неизвестный параметр показа",))
    speed = _numeric_input(value)
    if speed is None or speed <= 0:
        return PendingChange(key, value, None, ("Скорость должна быть положительной",))
    return PendingChange(key, speed, state.config)


def request_condition_change(state: UIState, change: PendingChange) -> PendingChange:
    """Применить безопасную правку сразу либо сохранить предложение до ответа."""

    if change.errors or change.candidate is None:
        return change
    if state.active_run_id is not None and change.key != "playback_speed":
        return PendingChange(change.key, change.value, None, ("Расчёт уже выполняется",))
    if state.initial_population_running and change.key != "playback_speed":
        return PendingChange(change.key, change.value, None, ("Формирование P0 ещё выполняется",))
    if state.pending_change is not None:
        return PendingChange(change.key, change.value, None, ("Есть незавершённое изменение",))
    if change.key == "playback_speed":
        state.playback.speed = change.value
    elif change.key in ("endpoint_a", "endpoint_b"):
        old = getattr(state, change.key)
        if old != change.value and state.endpoint_a is not None and state.endpoint_b is not None:
            state.pending_change = change
            state.pending_base_config = state.config
        else:
            apply_setting_change(state, change)
    elif change.key == "preset" or (change.key not in ("traffic_edit", "traffic_reset")
                                      and change.candidate == state.config) or not (
        state.run_results or state.generation_history or state.chart_data or state.initial_population
    ):
        apply_setting_change(state, change)
    elif change.key not in (
        "population_size", "initial_length_factor", "min_waypoints", "max_waypoints",
        "attempts_per_slot", "max_copies", "random_weight_strength",
        "traffic_edit", "traffic_reset", "settings_reset",
    ):
        state.pending_change = change
        state.pending_base_config = state.config
        confirm_change(state)
    else:
        state.pending_change = change
        state.pending_base_config = state.config
    return change


def propose_traffic_edit(state: UIState, segment_id: str, delta: int) -> PendingChange:
    """Предложить один шаг уровня, вычислив все связанные рёбра до применения."""

    coverage = state.traffic_segments
    if coverage is None or state.routing_graph is None:
        return PendingChange("traffic_edit", None, None, ("Дорожные сегменты не готовы",))
    if type(delta) is not int or delta not in (-1, 1):
        return PendingChange("traffic_edit", None, None, ("Шаг уровня должен быть +1 или −1",))
    if segment_id not in {item.segment_id for item in coverage.segments}:
        return PendingChange("traffic_edit", None, None, ("Неизвестный сегмент",))
    current = state.segment_levels.get(segment_id, 1)
    updated = max(1, min(11, current + delta))
    if updated == current:
        return PendingChange("traffic_edit", None, None, (f"Уровень уже {current}",))
    proposed = dict(state.segment_levels)
    if updated == 1:
        proposed.pop(segment_id, None)
    else:
        proposed[segment_id] = updated
    try:
        levels = assign_edge_levels(coverage, proposed)
    except ValueError as error:
        return PendingChange("traffic_edit", None, None, (str(error),))
    return PendingChange("traffic_edit", (proposed, levels), state.config)


def reset_traffic(state: UIState) -> PendingChange:
    """Подготовить сброс всех сегментов к исходному уровню 1."""

    if state.traffic_segments is None:
        return PendingChange("traffic_reset", None, None, ("Дорожные сегменты не готовы",))
    try:
        levels = assign_edge_levels(state.traffic_segments, {})
    except ValueError as error:
        return PendingChange("traffic_reset", None, None, (str(error),))
    return PendingChange("traffic_reset", ({}, levels), state.config)


def select_endpoint(state: UIState, endpoint: str, node: object) -> PendingChange:
    """Предложить A/B после проверки узла и достижимости с запретами поворотов."""

    if state.active_run_id is not None:
        return PendingChange("endpoint", node, None, ("Расчёт уже выполняется",))
    if endpoint not in ("A", "B"):
        return PendingChange("endpoint", node, None, ("Неизвестная точка маршрута",))
    graph = state.routing_graph
    if graph is None or node not in graph:
        return PendingChange(f"endpoint_{endpoint.lower()}", node, None, ("Дорожный граф не готов",))
    start = node if endpoint == "A" else state.endpoint_a
    end = node if endpoint == "B" else state.endpoint_b
    if start is not None and end is not None:
        if start == end:
            return PendingChange(f"endpoint_{endpoint.lower()}", node, None, ("A и B должны быть разными вершинами",))
        accessible = nx.subgraph_view(
            graph, filter_edge=lambda u, v, key: graph[u][v][key].get("car_access") is True,
        )
        if not nx.has_path(accessible, start, end):
            return PendingChange(f"endpoint_{endpoint.lower()}", node, None, ("Между A и B нет направленного проезда",))
        context = RouteContext(graph, start, end, state.turn_rules)
        if not check_reachability(start, end, context).reachable:
            return PendingChange(f"endpoint_{endpoint.lower()}", node, None, ("Проезд между A и B запрещён правилами поворотов",))
    return PendingChange(f"endpoint_{endpoint.lower()}", node, state.config)


def cancel_change(state: UIState) -> None:
    """Отменить предложение, не трогая действующие условия и историю."""

    state.pending_change = None
    state.pending_base_config = None


def confirm_change(state: UIState) -> UIState:
    """Атомарно применить предложение и удалить данные прежних условий."""

    if state.active_run_id is not None:
        return state
    change = state.pending_change
    if change is None or state.pending_base_config != state.config:
        cancel_change(state)
        return state
    if not apply_setting_change(state, change):
        cancel_change(state)
        return state
    state.run_results.clear()
    state.saved_runs.clear()
    state.generation_history.clear()
    state.chart_data.clear()
    state.selected_run_id = None
    state.active_run_input = None
    state.active_condition_key = None
    state.series_condition_key = None
    state.latest_run = None
    state.run_status = "idle"
    state.run_error = None
    state.highlighted_route_ids.clear()
    state.playback = PlaybackState()
    if state.refresh_playback is not None:
        state.refresh_playback()
    if state.refresh_charts is not None:
        state.refresh_charts()
    state.initial_population = None
    state.base_population = None
    state.base_scales = None
    state.initial_population_preset = None
    state.initial_complexities = ()
    state.initial_previews = ()
    state.initial_scales = None
    state.initial_scale_error = None
    state.easy_references = None
    state.easy_reference_error = None
    if state.clear_population_layers is not None:
        state.clear_population_layers()
    elif state.refresh_population_results is not None:
        state.refresh_population_results()
    if state.clear_population_layers is None and state.refresh_normalization is not None:
        state.refresh_normalization()
    if state.clear_population_layers is None and state.refresh_easy is not None:
        state.refresh_easy()
    if state.refresh_run is not None:
        state.refresh_run()
    if state.refresh_runs is not None:
        state.refresh_runs()
    if state.refresh_run_overlays is not None:
        state.refresh_run_overlays()
    cancel_change(state)
    return state


def validate_scales(values: tuple[object, object, object]) -> ValidationReport:
    """Проверить три ручных эталона без автоподстановки чисел."""

    if len(values) != 3:
        return ValidationReport(errors=("Нужны три эталона",))
    return validate_manual_scales(NormalizationScales(*values))


def propose_fitness_change(state: UIState, key: str, value: object) -> PendingChange:
    """Подготовить изменение Fitness, сохранив неизвестные параметры пустыми."""

    fitness = state.config.fitness
    if key == "preset":
        if value not in ("fast", "short", "easy", "custom"):
            return PendingChange(key, value, None, ("Неизвестный пресет",))
        weights = PRESET_WEIGHTS.get(
            value, (state.custom_weights or fitness.weights) if value == "custom" else None,
        )
        updated = replace(fitness, preset=value, weights=weights)
    elif key == "weights":
        if fitness.preset not in (*PRESET_WEIGHTS, "custom"):
            return PendingChange(key, value, None, ("Сначала выберите пресет",))
        if not isinstance(value, (tuple, list)) or len(value) != 3:
            return PendingChange(key, value, None, ("Нужны три веса",))
        numbers = tuple(_numeric_input(v) for v in value)
        if any(v is None or v < 0 for v in numbers):
            return PendingChange(key, value, None, ("Веса должны быть конечными и неотрицательными",))
        if abs(sum(numbers) - 100) > 1e-7:
            return PendingChange(key, value, None, ("Сумма весов должна быть 100%",))
        updated = replace(fitness, preset="custom", weights=tuple(v / 100 for v in numbers))
    elif key == "normalization_mode":
        if value not in ("auto", "manual"):
            return PendingChange(key, value, None, ("Неизвестный режим нормализации",))
        updated = fitness if value == fitness.normalization_mode else replace(
            fitness, normalization_mode=value,
            time_reference_s=None, length_reference_m=None,
            complexity_reference=None,
        )
    elif key in ("time_reference_s", "length_reference_m", "complexity_reference"):
        if fitness.normalization_mode != "manual":
            return PendingChange(key, value, None, ("Эталоны вручную задаются только в ручном режиме",))
        number = None if value in (None, "") else _numeric_input(value)
        if value not in (None, "") and (number is None or number <= 0):
            return PendingChange(key, value, None, ("Эталон должен быть положительным конечным числом",))
        updated = replace(fitness, **{key: number})
    elif key in ("easy_length_delta", "easy_time_delta"):
        number = _numeric_input(value)
        if number is None or not 0 <= number <= EASY_DELTA_MAX * 100:
            return PendingChange(key, value, None, ("Превышение должно быть в диапазоне 0–200%",))
        updated = replace(fitness, **{key: number / 100})
    else:
        return PendingChange(key, value, None, ("Неизвестная настройка Fitness",))

    candidate = replace(state.config, fitness=updated)
    errors = validate_config(candidate).errors
    return PendingChange(key, value, candidate if not errors else None, errors)


def rebalance_weight_percent(weights: tuple[float, float, float], index: int,
                             value: float) -> tuple[float, float, float]:
    """Изменить один вес, сохранив сумму 100% и пропорцию двух остальных."""

    if index not in (0, 1, 2) or not isfinite(value) or not 0 <= value <= 100:
        raise ValueError("Недопустимый вес")
    others = [i for i in range(3) if i != index]
    remainder = 100 - value
    other_total = weights[others[0]] + weights[others[1]]
    first = (round(remainder * weights[others[0]] / other_total, 2)
             if other_total else round(remainder / 2, 2))
    result = list(weights)
    result[index] = value
    result[others[0]] = first
    result[others[1]] = round(remainder - first, 2)
    return tuple(result)


def propose_settings_reset(state: UIState) -> PendingChange:
    """Вернуть все параметры панели настроек к стартовым значениям."""

    defaults = default_config()
    return PendingChange("settings_reset", None, defaults)


def propose_penalty_change(state: UIState, index: int, value: object) -> PendingChange:
    """Проверить коэффициент, оставив подтверждение общих условий общему механизму."""

    if type(index) is not int or not 0 <= index < len(penalty_catalog()):
        return PendingChange("penalties", value, None, ("Неизвестный штраф",))
    number = _numeric_input(value)
    if number is None:
        return PendingChange("penalties", value, None, ("Введите конечное число",))
    values = list(state.config.fitness.penalties or working_penalty_defaults())
    values[index] = number
    candidate = replace(state.config, fitness=replace(state.config.fitness, penalties=tuple(values)))
    errors = validate_config(candidate).errors
    return PendingChange("penalties", number, candidate if not errors else None, errors)


def build_penalty_controls(state: UIState, submit: SubmitChange) -> None:
    """Показать рабочие коэффициенты, ограничения и подтверждаемое изменение."""

    with ui.expansion("Штрафы сложности", value=False).classes("w-full"):
        values = state.config.fitness.penalties
        error_label = ui.label("").classes("setting-error")
        widgets: dict[int, Number] = {}

        def change(index: int, value: object) -> None:
            pending = propose_penalty_change(state, index, value)
            error_label.set_text("; ".join(pending.errors))
            if not pending.errors:
                old = state.config.fitness.penalties[index]
                submit(pending, lambda: widgets[index].set_value(old), lambda: None)
        for index, item in enumerate(penalty_catalog()):
            value = values[index] if values is not None and index < len(values) else None
            widgets[index] = _setting_pair(
                item.name, value, 0, item.maximum_points, 0.5,
                lambda new_value, i=index: change(i, new_value),
            )


def build_fitness_controls(state: UIState, submit: SubmitChange) -> None:
    """Показать пресеты и веса без выдуманных значений для открытых решений."""

    with ui.expansion("Параметры Fitness-функции", value=False).classes("w-full"):
        error_label = ui.label("").classes("setting-error")
        details = None
        easy_details = None

        def render_weights() -> None:
            assert details is not None
            details.clear()
            fitness = state.config.fitness
            with details:
                if fitness.preset in PRESET_WEIGHTS or fitness.preset == "custom":
                    draft = [v * 100 for v in fitness.weights] if fitness.weights else [None] * 3

                    def change_weight(index: int, value: object) -> None:
                        number = _numeric_input(value)
                        if number is None or not 0 <= number <= 100:
                            error_label.set_text("Вес должен быть от 0 до 100%")
                            return
                        number = round(number, 2)
                        if all(v is not None for v in draft):
                            candidate = rebalance_weight_percent(tuple(draft), index, number)
                            draft[:] = candidate
                        else:
                            draft[index] = number
                        if any(v is None for v in draft):
                            error_label.set_text("Заполните все три веса; сумма должна быть 100%")
                            return
                        pending = propose_fitness_change(state, "weights", tuple(draft))
                        error_label.set_text("; ".join(pending.errors))
                        if not pending.errors:
                            submit(pending, render_weights, sync_preset_and_weights)

                    for index, name in enumerate(("Время T", "Длина L", "Сложность C")):
                        _setting_pair(name + ", %", draft[index], 0, 100, 0.1,
                                      lambda value, i=index: change_weight(i, value))

        def sync_preset_and_weights() -> None:
            if preset_select.value != state.config.fitness.preset:
                preset_select.set_value(state.config.fitness.preset)
            render_weights()

        def select_preset(value: object) -> None:
            if value == state.config.fitness.preset:
                error_label.set_text("")
                render_weights()
                render_easy()
                return
            pending = propose_fitness_change(state, "preset", value)
            error_label.set_text("; ".join(pending.errors))
            if not pending.errors:
                old = state.config.fitness.preset
                submit(pending, lambda: restore_preset(old), lambda: (render_weights(), render_easy()))

        def restore_preset(old: str | None) -> None:
            preset_select.set_value(old)
            render_weights()
            render_easy()
            error_label.set_text("")

        preset_select = ui.select(
            {"fast": "Быстрый", "short": "Экономичный", "easy": "Лёгкий",
             "custom": "Пользовательский"},
            label="Пресет", value=state.config.fitness.preset,
            on_change=lambda event: select_preset(event.value),
        ).props("outlined dense").classes("setting-field")
        details = ui.column().classes("w-full")
        render_weights()
        easy_details = ui.column().classes("w-full")

        def render_easy() -> None:
            easy_details.clear()
            if state.config.fitness.preset != "easy":
                return
            with easy_details:
                if state.easy_references is not None:
                    ui.label(f"L_min: {state.easy_references.length_min_m:.2f} м; "
                             f"T_min: {state.easy_references.time_min_s:.2f} с").classes("panel-copy")
                elif state.easy_reference_error is not None:
                    ui.label(state.easy_reference_error).classes("setting-error")
                else:
                    ui.label("Lmin/Tmin: ожидается P0").classes("panel-copy")
                fields = (("easy_length_delta", "Превышение длины δL, %"),
                          ("easy_time_delta", "Превышение времени δT, %"))
                for key, label in fields:
                    def change(value: object, field: str = key) -> None:
                        pending = propose_fitness_change(state, field, value)
                        error_label.set_text("; ".join(pending.errors))
                        if not pending.errors:
                            submit(pending, render_easy, render_easy)
                    _setting_pair(label, getattr(state.config.fitness, key) * 100,
                                  0, 200, 10, lambda value, field=key: change(value, field))

        state.refresh_easy = render_easy
        render_easy()


def build_normalization_controls(state: UIState, submit: SubmitChange) -> None:
    """Показать выбор режима и ручные эталоны с единицами."""

    with ui.expansion("Параметры нормализации", value=False).classes("w-full"):
        error_label = ui.label("").classes("setting-error")
        details = None
        fields = (
            ("time_reference_s", "Tref, секунды"),
            ("length_reference_m", "Lref, метры"),
            ("complexity_reference", "Cref, баллы"),
        )

        def render_references() -> None:
            assert details is not None
            details.clear()
            fitness = state.config.fitness
            with details:
                if fitness.normalization_mode == "auto":
                    scales = state.initial_scales
                    if scales is None:
                        ui.label(state.initial_scale_error or "Эталоны: ожидается P0").classes(
                            "setting-error" if state.initial_scale_error else "panel-copy"
                        )
                    else:
                        for label, value in (("Tref, секунды", scales.time_s),
                                             ("Lref, метры", scales.length_m),
                                             ("Cref, баллы", scales.complexity)):
                            ui.label(f"{label}: {value:.2f}").classes("panel-copy")
                elif fitness.normalization_mode == "manual":

                    def change_reference(key: str, value: object) -> None:
                        pending = propose_fitness_change(state, key, value)
                        error_label.set_text("; ".join(pending.errors))
                        if not pending.errors:
                            old = getattr(state.config.fitness, key)
                            submit(
                                pending,
                                lambda field=key, previous=old: reference_widgets[field].set_value(previous),
                                lambda: None,
                            )

                    reference_widgets: dict[str, Number] = {}
                    for key, label in fields:
                        reference_widgets[key] = _setting_pair(
                            label, getattr(fitness, key), 0, None, 1,
                            lambda value, field=key: change_reference(field, value),
                        )

        def select_mode(value: object) -> None:
            if value == state.config.fitness.normalization_mode:
                error_label.set_text("")
                render_references()
                return
            pending = propose_fitness_change(state, "normalization_mode", value)
            error_label.set_text("; ".join(pending.errors))
            if not pending.errors:
                old = state.config.fitness.normalization_mode
                submit(pending, lambda: restore_mode(old), render_references)

        def restore_mode(old: str | None) -> None:
            mode_select.set_value(old)
            render_references()
            error_label.set_text("")

        mode_select = ui.select(
            {"auto": "По начальной популяции", "manual": "Вручную"},
            label="Режим нормализации", value=state.config.fitness.normalization_mode,
            on_change=lambda event: select_mode(event.value),
        ).props("outlined dense").classes("setting-field")
        details = ui.column().classes("w-full")
        state.refresh_normalization = render_references
        render_references()


def build_ga_controls(state: UIState, submit: SubmitChange) -> None:
    """Построить поля ГА; виджеты лишь предлагают изменения состояния."""

    widgets: dict[str, Number] = {}
    error_label = ui.label("").classes("setting-error")

    def change(key: str, value: object) -> None:
        pending = propose_setting_change(state, key, value)
        error_label.set_text("; ".join(pending.errors))
        if not pending.errors:
            field_name = PERCENT_FIELDS.get(key, key)
            old = getattr(state.config.ga, field_name)
            if key in PERCENT_FIELDS:
                old *= 100
            if key == "mutation_method":
                restore = lambda previous=old: mutation_select.set_value(previous)
            elif key == "stagnation_enabled":
                restore = lambda previous=old: stagnation_switch.set_value(previous)
            else:
                restore = lambda field=key, previous=old: widgets[field].set_value(previous)
            submit(pending, restore, lambda: None)

    def add_number(
        key: str, label: str, value: float | int | None, *,
        minimum: float | None = None, maximum: float | None = None,
        step: float = 1,
    ) -> None:
        widgets[key] = _setting_pair(label, value, minimum or 0, maximum, step,
                                     lambda new_value, field=key: change(field, new_value))

    ga = state.config.ga
    with ui.expansion("Параметры начальной популяции", value=False).classes("w-full"):
        add_number("population_size", "Размер популяции N", ga.population_size,
                   minimum=5, maximum=50)
        add_number("initial_length_factor", "Предел длины ×Lmin", ga.initial_length_factor,
                   minimum=1, step=0.1)
        add_number("min_waypoints", "Мин. промеж. вершин", ga.min_waypoints, minimum=1)
        add_number("max_waypoints", "Макс. промеж. вершин", ga.max_waypoints, minimum=1)
        add_number("attempts_per_slot", "Попытки на место", ga.attempts_per_slot, minimum=1)
        add_number("max_copies", "Максимум копий особи", ga.max_copies, minimum=1)
        add_number("random_weight_strength", "Сила случайных весов",
                   ga.random_weight_strength, minimum=0, step=0.1)

    with ui.expansion("Параметры ГА", value=False).classes("w-full"):
        add_number("elite_count", "Элитизм E", ga.elite_count, minimum=0)
        add_number("crossover_percent", "Скрещивание, %",
                   ga.crossover_probability * 100, minimum=0, maximum=100)
        add_number("tournament_size", "Размер турнира", ga.tournament_size, minimum=1)

    with ui.expansion("Параметры мутации", value=False).classes("w-full"):
        mutation_select = ui.select({"A": "A — заменить участок", "B": "B — через промежуточную точку"},
                  label="Метод мутации", value=ga.mutation_method,
                  on_change=lambda event: change("mutation_method", event.value)
                  ).props("outlined dense").classes("setting-field")
        add_number("mutation_percent", "Мутация, %",
                   ga.mutation_probability * 100, minimum=0, maximum=100)

    with ui.expansion("Параметры стагнации", value=False).classes("w-full"):
        stagnation_switch = ui.switch(
            "Останавливать при стагнации", value=ga.stagnation_enabled,
            on_change=lambda event: change("stagnation_enabled", event.value),
        )
        add_number("stagnation_window", "Окно стагнации",
                   ga.stagnation_window, minimum=1)
        add_number("max_generations", "Переходы поколений", ga.max_generations, minimum=1)
