"""Общие обработчики ошибок GARoute и числового ввода."""

import asyncio
from collections.abc import Callable
from typing import TypeVar


T = TypeVar("T")

# Загрузка дорожной сети и локального кэша OSM.
class OSMLoadError(RuntimeError):
    """Ошибка, возникшая при загрузке дорожных данных OSM."""

    def __init__(self, kind: str, message: str):
        self.kind = kind
        self.detail = message
        super().__init__(message)


def osm_error(error: Exception, kind: str, message: str):
    raise OSMLoadError(kind, message) from error


# Общий перехват ожидаемого исключения с доменным результатом.
def recover(operation: Callable[[], T],
            expected: tuple[type[Exception], ...],
            fallback: Callable[[Exception], T]) -> T:
    try:
        return operation()
    except expected as error:
        return fallback(error)


def raise_as(error: Exception, error_type: type[Exception], message: str):
    """Преобразовать системную ошибку в сообщение приложения."""

    raise error_type(message) from error


# Фоновые задачи и единое состояние страницы.
async def run_worker(operation: Callable[..., T], *args: object,
                     recover_with: Callable[[Exception], T | None],
                     expected: tuple[type[Exception], ...] = (Exception,)) -> T | None:
    try:
        return await asyncio.to_thread(operation, *args)
    except expected as error:
        return recover_with(error)


def mark_page_error(state: object, failed: bool = True) -> None:
    state.ui_error = failed
    if state.refresh_run is not None:
        state.refresh_run()


# Преобразование пользовательского числового ввода.
def parse_number(value: object) -> float | None:
    if type(value) not in (int, float, str):
        return None
    return recover(lambda: float(value.strip() if isinstance(value, str) else value),
                   (ValueError, OverflowError), lambda _: None)
