"""Поля и блоки панели настроек GARoute."""

from math import isfinite
from typing import Callable

from nicegui import ui
from nicegui.elements.number import Number

from config import PRESET_WEIGHTS, penalty_catalog
from interface.controls import (
    UIState, ChangeProposal, PERCENT_FIELDS, _numeric_input,
    propose_fitness_change, propose_penalty_change, propose_setting_change,
    rebalance_weight_percent,
)


ApplyChange = Callable[[ChangeProposal, Callable[[], None], Callable[[], None]], None]


def _setting_pair(label: str, value: float | int | None, minimum: float,
                  maximum: float | None, step: float, on_commit: Callable[[object], None]) -> Number:
    """Связать ползунок с числовым полем настройки."""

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


def build_penalty_controls(state: UIState, submit: ApplyChange) -> None:
    """Показать настройки активных штрафов сложности."""

    with ui.expansion("Штрафы сложности", value=False).classes("w-full"):
        values = state.config.fitness.penalties
        error_label = ui.label("").classes("setting-error")
        widgets: dict[int, Number] = {}

        def change(index: int, value: object) -> None:
            proposal = propose_penalty_change(state, index, value)
            error_label.set_text("; ".join(proposal.errors))
            if not proposal.errors:
                old = state.config.fitness.penalties[index]
                submit(proposal, lambda: widgets[index].set_value(old), lambda: None)
        for index, item in enumerate(penalty_catalog()):
            value = values[index] if values is not None and index < len(values) else None
            widgets[index] = _setting_pair(
                item.name, value, 0, item.maximum_points, 0.5,
                lambda new_value, i=index: change(i, new_value),
            )


def build_fitness_controls(state: UIState, submit: ApplyChange) -> None:
    """Показать пресеты и веса Fitness."""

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
                        proposal = propose_fitness_change(state, "weights", tuple(draft))
                        error_label.set_text("; ".join(proposal.errors))
                        if not proposal.errors:
                            submit(proposal, render_weights, sync_preset_and_weights)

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
            proposal = propose_fitness_change(state, "preset", value)
            error_label.set_text("; ".join(proposal.errors))
            if not proposal.errors:
                old = state.config.fitness.preset
                submit(proposal, lambda: restore_preset(old), lambda: (render_weights(), render_easy()))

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
                fields = (("easy_length_delta", "Превышение длины δL, %"),
                          ("easy_time_delta", "Превышение времени δT, %"))
                for key, label in fields:
                    def change(value: object, field: str = key) -> None:
                        proposal = propose_fitness_change(state, field, value)
                        error_label.set_text("; ".join(proposal.errors))
                        if not proposal.errors:
                            submit(proposal, render_easy, render_easy)
                    _setting_pair(label, getattr(state.config.fitness, key) * 100,
                                  0, 200, 10, lambda value, field=key: change(value, field))

        state.refresh_easy = render_easy
        render_easy()


def build_normalization_controls(state: UIState, submit: ApplyChange) -> None:
    """Показать режим нормализации и эталоны."""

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
                        if state.initial_scale_error:
                            ui.label(state.initial_scale_error).classes("setting-error")
                    else:
                        for label, value in (("Tref, секунды", scales.time_s),
                                             ("Lref, метры", scales.length_m),
                                             ("Cref, баллы", scales.complexity)):
                            ui.label(f"{label}: {value:.2f}").classes("panel-copy")
                elif fitness.normalization_mode == "manual":

                    def change_reference(key: str, value: object) -> None:
                        proposal = propose_fitness_change(state, key, value)
                        error_label.set_text("; ".join(proposal.errors))
                        if not proposal.errors:
                            old = getattr(state.config.fitness, key)
                            submit(
                                proposal,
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
            proposal = propose_fitness_change(state, "normalization_mode", value)
            error_label.set_text("; ".join(proposal.errors))
            if not proposal.errors:
                old = state.config.fitness.normalization_mode
                submit(proposal, lambda: restore_mode(old), render_references)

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


def build_ga_controls(state: UIState, submit: ApplyChange) -> None:
    """Показать настройки генетического алгоритма."""

    widgets: dict[str, Number] = {}
    error_label = ui.label("").classes("setting-error")

    def change(key: str, value: object) -> None:
        proposal = propose_setting_change(state, key, value)
        error_label.set_text("; ".join(proposal.errors))
        if not proposal.errors:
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
            submit(proposal, restore, lambda: None)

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
                   minimum=2, maximum=12)
        add_number("initial_length_factor", "Предел длины ×Lmin", ga.initial_length_factor,
                   minimum=1, step=0.1)
        add_number("min_waypoints", "Мин. промеж. вершин", ga.min_waypoints, minimum=1)
        add_number("max_waypoints", "Макс. промеж. вершин", ga.max_waypoints, minimum=1)
        add_number("attempts_per_slot", "Попытки на место", ga.attempts_per_slot,
                   minimum=1, maximum=2000)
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
