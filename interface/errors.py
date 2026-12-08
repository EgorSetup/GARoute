"""Единая граница ошибок фоновых задач интерфейса."""

import asyncio
import logging
from collections.abc import Callable
from typing import TypeVar


logger = logging.getLogger("garoute")
T = TypeVar("T")


async def run_worker(operation: Callable[..., T], *args: object,
                     recover: Callable[[Exception], T | None],
                     expected: tuple[type[Exception], ...] = (Exception,)) -> T | None:
    """Выполнить блокирующую задачу в потоке, залогировать сбой один раз."""

    try:
        return await asyncio.to_thread(operation, *args)
    except expected as error:
        logger.exception("Background task %s failed", operation.__name__)
        return recover(error)


def mark_page_error(state: object, failed: bool = True) -> None:
    """Обновить единый индикатор ошибки страницы без уведомлений."""

    state.ui_error = failed
    if state.refresh_run is not None:
        state.refresh_run()
