"""Карточки запусков, ручной просмотр поколений и графики."""

from dataclasses import replace
from typing import Callable

from nicegui import background_tasks, ui

from algorithm.genetic.initialization import PopulationResult
from config import DEFAULT_FITNESS_SETTINGS, DEFAULT_GA_SETTINGS, penalty_catalog
from data.restrictions import apply_access_to_graph
from data.traffic import assign_edge_levels
from interface.controls import UIState
from interface.run_state import SavedRun, delete_saved_run, select_run
from visualization.charts import cost_statistics, diversity_percentage, render_charts


PRESET_NAMES = {"fast": "Быстрый", "short": "Экономичный",
                "easy": "Лёгкий", "custom": "Пользовательский"}


def run_description(record: SavedRun) -> tuple[str, ...]:
    """Статистика последнего поколения и параметры лучшего маршрута."""

    stats = cost_statistics(record.outcome.history)[-1]
    best = record.outcome.best
    lines = [f"Поколений: {len(record.outcome.history)}",
             f"Лучшая стоимость J: {best.j:.4f}" if best is not None else "Лучшая стоимость J: —",
             f"Средняя стоимость J: {stats.mean:.4f}"]
    if best is not None and best.metrics is not None:
        metrics = best.metrics
        lines.extend((f"Длина (расстояние): {metrics.length_m:.0f} м",
                      f"Время: {metrics.time_s:.0f} с",
                      f"Штрафные баллы: {metrics.complexity:.2f}",
                      f"Сложность C: {metrics.complexity:.2f}"))
    return tuple(lines)


def run_settings(record: SavedRun) -> tuple[str, ...]:
    """Снимок параметров в порядке вкладки настроек."""

    ga, fitness = record.config.ga, record.config.fitness
    lines = [f"{name}: {getattr(ga, name)}" for name in DEFAULT_GA_SETTINGS]
    for name in DEFAULT_FITNESS_SETTINGS:
        if name == "penalties":
            lines.extend(f"{item.name}: {value:g}"
                         for item, value in zip(penalty_catalog(), fitness.penalties or ()))
            continue
        value = getattr(fitness, name)
        if name == "preset":
            value = PRESET_NAMES.get(value, value)
        elif name == "normalization_mode" and value == "auto":
            value = "A (автоматическая)"
        lines.append(f"{name}: {value}")
    return tuple(lines)


def _record_population(record: SavedRun) -> PopulationResult:
    routes = record.initial_population
    return PopulationResult(routes, len(routes), 0, ())


def transfer_settings(state: UIState, record: SavedRun) -> bool:
    """Вернуть настройки запуска и его P0, показав только лучший маршрут."""

    if (state.active_run_id is not None or state.initial_population_running
            or state.routing_graph is None or state.normalized_roads is None
            or state.traffic_segments is None or not record.initial_population
            or record.start not in state.routing_graph or record.end not in state.routing_graph):
        return False
    levels = dict(record.segment_levels)
    edge_levels = assign_edge_levels(state.traffic_segments, levels)
    graph, _ = apply_access_to_graph(state.normalized_roads, edge_levels)
    state.config = record.config
    state.endpoint_a, state.endpoint_b = record.start, record.end
    state.segment_levels, state.traffic_levels, state.routing_graph = levels, edge_levels, graph
    state.base_population = state.initial_population = _record_population(record)
    state.base_scales = record.outcome.scales
    state.run_status, state.ui_error = "idle", False
    for callback in (state.refresh_settings, state.refresh_markers, state.refresh_traffic,
                     state.refresh_run):
        if callback is not None:
            callback()
    if state.show_saved_best is not None:
        state.show_saved_best(record)
    return True


def restore_initial_population(state: UIState, record: SavedRun) -> bool:
    """Повторно использовать записанную P0 при текущих остальных настройках."""

    if (state.active_run_id is not None or state.initial_population_running
            or state.routing_graph is None or state.normalized_roads is None
            or state.traffic_segments is None or not record.initial_population
            or record.start not in state.routing_graph or record.end not in state.routing_graph):
        return False
    levels = dict(record.segment_levels)
    edge_levels = assign_edge_levels(state.traffic_segments, levels)
    graph, _ = apply_access_to_graph(state.normalized_roads, edge_levels)
    size = len(record.initial_population)
    ga = replace(state.config.ga, population_size=size,
                 elite_count=min(state.config.ga.elite_count, size - 1),
                 tournament_size=min(state.config.ga.tournament_size, size))
    state.config = replace(state.config, ga=ga)
    state.endpoint_a, state.endpoint_b = record.start, record.end
    state.segment_levels, state.traffic_levels, state.routing_graph = levels, edge_levels, graph
    state.base_population = _record_population(record)
    state.initial_population = None
    state.base_scales = None
    state.ui_error = False
    for callback in (state.refresh_settings, state.refresh_markers, state.refresh_traffic,
                     state.restore_population_view):
        if callback is not None:
            callback()
    if state.create_p0 is not None:
        background_tasks.create(state.create_p0(), name="restore saved P0")
    return True


def build_playback_controls(state: UIState, on_refresh: Callable[[], None] | None = None) -> None:
    """Листать сохранённые поколения без таймера и перерасчёта."""

    with ui.element("section").classes("results-section"):
        ui.label("Воспроизведение поколений").classes("panel-heading")
        summary = ui.label("").classes("panel-copy")
        rendered: list[tuple[object, int] | None] = [None]

        def step(delta: int) -> None:
            if state.generation_history:
                state.generation_index = max(0, min(len(state.generation_history) - 1,
                                                    state.generation_index + delta))
                refresh()

        with ui.element("div").classes("playback-actions"):
            back_button = ui.button("Шаг влево", on_click=lambda: step(-1)).props("outline dense")
            next_button = ui.button("Шаг вправо", on_click=lambda: step(1)).props("outline dense")

        def refresh() -> None:
            history = state.generation_history
            if not history:
                state.generation_index = 0
                summary.set_text("")
                back_button.disable()
                next_button.disable()
                if rendered[0] is not None and state.show_generation_frame is not None:
                    state.show_generation_frame(None)
                rendered[0] = None
            else:
                index = min(state.generation_index, len(history) - 1)
                state.generation_index = index
                snapshot = history[index]
                best = snapshot.population[snapshot.best_index]
                best_text = f"{best.j:.4f}" if best.eligible else "нет допустимой"
                summary.set_text(f"Поколение {index}/{len(history) - 1} · "
                                 f"{len(snapshot.population)} особей · лучшая J {best_text}")
                (back_button.disable if index == 0 else back_button.enable)()
                (next_button.disable if index == len(history) - 1 else next_button.enable)()
                key = (state.selected_run_id or id(history), index)
                if key != rendered[0]:
                    if state.show_generation_frame is not None:
                        state.show_generation_frame(snapshot, history[index - 1] if index else None)
                    rendered[0] = key
            if on_refresh is not None:
                on_refresh()

        state.refresh_playback = refresh
        refresh()


def build_results_panel(state: UIState) -> None:
    """Карточки наверху, затем управление историей и четыре графика."""

    cards = ui.column().classes("w-full")

    def show_best(record: SavedRun) -> None:
        if select_run(state, record.run_id) and state.show_saved_best is not None:
            state.show_saved_best(record)

    def render_saved_runs() -> None:
        cards.clear()
        with cards:
            for index, record in enumerate(state.saved_runs, start=1):
                if not isinstance(record, SavedRun):
                    continue
                with ui.card().classes("w-full penalty-card"):
                    with ui.row().classes("w-full items-center justify-between no-wrap"):
                        ui.label(f"Запуск {index} · {PRESET_NAMES.get(record.config.fitness.preset, 'Пользовательский')}").classes("penalty-title")
                        ui.button("Удалить", on_click=lambda item=record: delete_saved_run(
                            state, item.run_id,
                        )).props("flat dense color=negative")
                    with ui.expansion("Описание", value=False).classes("w-full"):
                        for line in run_description(record):
                            ui.label(line).classes("panel-copy")
                    with ui.row().classes("w-full"):
                        buttons = (
                            ui.button("Перенести настройки", on_click=lambda item=record: transfer_settings(state, item)),
                            ui.button("Показать лучший", on_click=lambda item=record: show_best(item)),
                            ui.button("Вернуть начальную популяцию",
                                      on_click=lambda item=record: restore_initial_population(state, item)),
                        )
                        for button in buttons:
                            button.props("flat dense")
                            if not state.graph_loaded:
                                button.disable()
                    with ui.expansion("Подробнее", value=False).classes("w-full"):
                        for line in run_settings(record):
                            ui.label(line).classes("panel-copy")

    state.refresh_runs = render_saved_runs
    render_saved_runs()

    overview = ui.label("").classes("result-overview")
    metrics_line = ui.label("").classes("panel-copy")

    def refresh_overview() -> None:
        history = state.generation_history
        if not history:
            overview.set_text("")
            metrics_line.set_text("")
            return
        snapshot = history[state.generation_index]
        stats = cost_statistics((snapshot,))[0]
        overview.set_text(f"Поколение {snapshot.generation}/{len(history) - 1} · "
                          f"лучшая J {stats.best:.4f} · средняя J {stats.mean:.4f}"
                          if stats.best is not None else "")
        eligible = [person for person in snapshot.population if person.eligible]
        if eligible:
            route = min(eligible, key=lambda person: person.j)
            if route.metrics is not None:
                metrics_line.set_text(f"L {route.metrics.length_m:.0f} м · "
                                      f"T {route.metrics.time_s:.0f} с · "
                                      f"разнообразие {diversity_percentage(snapshot.population):.0f}%")

    build_playback_controls(state, refresh_overview)
    with ui.expansion("Графики", value=True).classes("w-full"):
        state.refresh_charts = render_charts(lambda: state.generation_history)
    refresh_overview()
