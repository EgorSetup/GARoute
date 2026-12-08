"""Точка запуска локального интерфейса GARoute."""

from nicegui import ui

from interface.controls import UIState
from interface.layout import build_layout
from interface.run_state import RunStore


RUN_STORE = RunStore()


@ui.page("/")
def index() -> None:
    """Создать отдельное состояние для открытой страницы."""

    build_layout(UIState(saved_runs=list(RUN_STORE.runs), run_store=RUN_STORE))


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="GARoute", host="127.0.0.1", port=8080, reload=False, show=False,
           uvicorn_logging_level="critical", access_log=False)
