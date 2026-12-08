"""Центральная обработка ошибок GARoute.

Публичные сообщения и восстановление собраны по подсистемам ниже. Ошибки
проверки данных остаются исключениями; модуль задаёт единое место их перехвата.
"""

import asyncio
import logging
from collections.abc import Callable
from typing import TypeVar


logger = logging.getLogger("garoute")
T = TypeVar("T")

# Переводы состояний сбоев, которые могут попасть в результат запуска.
ERROR_MESSAGES_RU = {
    "worker_error": "Не удалось выполнить фоновую задачу",
    "calculation_failed": "Не удалось выполнить расчёт маршрутов",
    "invalid_input": "Проверьте параметры расчёта",
    "unknown_required_speeds": "Для части дорог неизвестна скорость",
    "generation_failed": "Не удалось построить следующее поколение",
    "attempts_exhausted": "Не удалось заполнить начальную популяцию за отведённое число попыток",
    "invalid_initial_population": "Начальная популяция не соответствует настройкам",
    "no_eligible_route": "Не найден маршрут, удовлетворяющий ограничениям",
    "road_data_failed": "Не удалось подготовить дорожные данные",
    "traffic_data_failed": "Не удалось обновить данные пробок",
    "osm_load_failed": "Не удалось загрузить дорожные данные OSM",
}


def russian_error(code: str) -> str:
    return ERROR_MESSAGES_RU.get(code, "Произошла ошибка")


# Загрузка дорожной сети и локального кэша OSM.
class OSMLoadError(RuntimeError):
    """Понятная ошибка загрузки дорог или отношений OSM."""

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
    """Перевести низкоуровневую ошибку в сообщение на русском языке."""

    raise error_type(message) from error


def russian_detail(_error: Exception) -> str:
    """Скрыть технический текст исключения в сообщении приложения."""

    return "Не удалось обработать дорожные данные"


# Фоновые задачи и единое состояние страницы.
async def run_worker(operation: Callable[..., T], *args: object,
                     recover_with: Callable[[Exception], T | None],
                     expected: tuple[type[Exception], ...] = (Exception,)) -> T | None:
    try:
        return await asyncio.to_thread(operation, *args)
    except expected as error:
        logger.exception("Ошибка фоновой задачи %s", getattr(operation, "__name__", "worker"))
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
