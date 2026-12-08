"""Точка запуска локального интерфейса GARoute."""

from nicegui import app, ui

from data.osm_loader import DEFAULT_CACHE_DIR
from interface.controls import UIState
from interface.layout import build_layout

DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
app.add_static_files("/osm-basemap", DEFAULT_CACHE_DIR)

@ui.page("/")
def index() -> None:
    """Создать отдельное состояние для открытой страницы."""

    build_layout(UIState())


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(title="GARoute", host="127.0.0.1", port=8080, reload=False, show=False)
