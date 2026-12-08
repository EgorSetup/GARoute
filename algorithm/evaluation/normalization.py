"""Неизменяемые эталоны нормализации для одного расчёта."""

from dataclasses import dataclass
from math import fsum, isfinite
from typing import Sequence

from algorithm.models import RouteMetrics, ValidationReport
from errors import recover


@dataclass(frozen=True, slots=True)
class NormalizationScales:
    """Эталоны времени, длины и сложности для нормализации."""

    time_s: float
    length_m: float
    complexity: float


def _finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    return recover(lambda: isfinite(value), (OverflowError,), lambda _: False)


def validate_manual_scales(scales: NormalizationScales) -> ValidationReport:
    """Проверить введённые эталоны нормализации."""

    errors = tuple(
        f"{name}: требуется положительное конечное число"
        for name, value in (
            ("Tref (с)", scales.time_s),
            ("Lref (м)", scales.length_m),
            ("Cref (баллы)", scales.complexity),
        )
        if not _finite_number(value) or value <= 0
    )
    return ValidationReport(errors=errors)


def compute_scales(metrics: Sequence[RouteMetrics]) -> NormalizationScales:
    """Вычислить эталоны по всей начальной популяции."""

    if not metrics:
        raise ValueError("В P0 нет показателей маршрутов")
    for item in metrics:
        if any(not _finite_number(value)
               for value in (item.time_s, item.length_m, item.complexity)):
            raise ValueError("Показатели маршрутов P0 должны быть конечными числами")
        if item.time_s <= 0 or item.length_m <= 0 or item.complexity < 0:
            raise ValueError("Некорректные показатели маршрутов P0")
    count = len(metrics)
    scales = NormalizationScales(
        fsum(item.time_s for item in metrics) / count,
        fsum(item.length_m for item in metrics) / count,
        max(1.0, fsum(item.complexity for item in metrics) / count),
    )
    if validate_manual_scales(scales).errors:
        raise ValueError("Некорректные автоматические масштабы")
    return scales
