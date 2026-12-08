"""Расчёт длины, времени и стоимости маршрута."""

from dataclasses import dataclass, field
from math import fsum, isclose, isfinite
from random import Random
from typing import Mapping

from algorithm.genetic.validation import validate_route
from algorithm.evaluation.normalization import NormalizationScales, validate_manual_scales
from algorithm.models import (
    EasyLimits, EasyReferences, EdgeId, EligibilityReport, RoadEdge, Route, RouteContext,
    RouteMetrics,
)
from config import EASY_DELTA_MAX, PRESET_WEIGHTS, TRAFFIC_SPEED_FACTORS
from data.traffic import speed_factor
from data.road_graph import find_connector
from errors import recover


Weights = tuple[float, float, float]


def _finite_number(value: object) -> bool:
    if type(value) not in (int, float):
        return False
    return recover(lambda: isfinite(value), (OverflowError,), lambda _: False)


def _valid_weights(weights: object) -> bool:
    return (
        isinstance(weights, (tuple, list)) and len(weights) == 3
        and all(_finite_number(value) and 0 <= value <= 1
                for value in weights)
        and isclose(fsum(weights), 1.0, rel_tol=0, abs_tol=1e-9)
    )


def resolve_preset(name: str, custom_weights: Weights | None = None) -> Weights:
    """Вернуть веса выбранного пресета для расчёта стоимости маршрута."""

    if name in PRESET_WEIGHTS:
        weights = PRESET_WEIGHTS[name]
    elif name == "custom":
        weights = custom_weights
    else:
        raise ValueError("Неизвестный пресет функции приспособленности")
    if not _valid_weights(weights):
        raise ValueError("Некорректные веса функции приспособленности")
    return tuple(weights)


def evaluate_cost(metrics: RouteMetrics, weights: Weights,
                  scales: NormalizationScales) -> float:
    """Рассчитать стоимость маршрута по времени, длине и сложности."""

    if not _valid_weights(weights):
        raise ValueError("Некорректные веса функции приспособленности")
    if validate_manual_scales(scales).errors:
        raise ValueError("Некорректные масштабы нормализации")
    if (any(not _finite_number(value)
            for value in (metrics.time_s, metrics.length_m, metrics.complexity))
            or metrics.time_s <= 0 or metrics.length_m <= 0 or metrics.complexity < 0):
        raise ValueError("Некорректные показатели маршрута")
    cost = fsum((weights[0] * metrics.time_s / scales.time_s,
                 weights[1] * metrics.length_m / scales.length_m,
                 weights[2] * metrics.complexity / scales.complexity))
    if not isfinite(cost) or cost < 0:
        raise ValueError("Стоимость функции приспособленности не является конечным числом")
    return cost


def check_easy_constraints(metrics: RouteMetrics, references: EasyReferences,
                           limits: EasyLimits) -> EligibilityReport:
    """Проверить ограничения пресета «Лёгкий» по длине и времени."""

    values = (metrics.length_m, metrics.time_s, references.length_min_m,
              references.time_min_s, limits.length_delta, limits.time_delta)
    if not all(_finite_number(value) for value in values):
        raise ValueError("Показатели ограничений пресета «Лёгкий» должны быть конечными числами")
    if (metrics.length_m <= 0 or metrics.time_s <= 0
            or references.length_min_m <= 0 or references.time_min_s <= 0
            or not 0 <= limits.length_delta <= EASY_DELTA_MAX
            or not 0 <= limits.time_delta <= EASY_DELTA_MAX):
        raise ValueError("Некорректные ограничения пресета «Лёгкий»")
    length_bound = (1 + limits.length_delta) * references.length_min_m
    time_bound = (1 + limits.time_delta) * references.time_min_s
    if not isfinite(length_bound) or not isfinite(time_bound):
        raise ValueError("Границы пресета «Лёгкий» не являются конечными числами")
    reasons = []
    if metrics.length_m > length_bound:
        reasons.append("easy_length_exceeded")
    if metrics.time_s > time_bound:
        reasons.append("easy_time_exceeded")
    return EligibilityReport(not reasons, tuple(reasons))


@dataclass(frozen=True, slots=True)
class TimeModel:
    """Скорости и уровни пробок для оценки маршрутов."""

    roads: Mapping[EdgeId, RoadEdge]
    levels: Mapping[EdgeId, int] = field(default_factory=dict)
    factors: Mapping[int, float] = field(default_factory=lambda: TRAFFIC_SPEED_FACTORS.copy())


def resolve_speed(edge: RoadEdge, model: TimeModel) -> float | None:
    """Вернуть допустимую скорость ребра в километрах в час."""

    speed = edge.speed_kph
    if type(speed) in (int, float) and isfinite(speed) and speed > 0:
        return float(speed)
    return None


def _valid_edges(route: Route, context: RouteContext, model: TimeModel):
    report = validate_route(route, context)
    if not report.valid:
        raise ValueError(f"Некорректный маршрут: {', '.join(report.codes)}")
    for edge_id in route.edges:
        edge = model.roads.get(edge_id)
        if edge is None:
            raise ValueError(f"Для ребра {edge_id!r} отсутствуют подготовленные дорожные данные")
        level = model.levels.get(edge_id, 1)
        if level == 11:
            raise ValueError(f"Ребро {edge_id!r} закрыто для проезда")
        yield edge_id, edge, speed_factor(level, model.factors)


def calculate_length(route: Route, context: RouteContext, time_model: TimeModel) -> float:
    """Сложить длины рёбер допустимого маршрута."""

    total = 0.0
    for edge_id, edge, _ in _valid_edges(route, context, time_model):
        if not isfinite(edge.length_m) or edge.length_m <= 0:
            raise ValueError(f"Недопустимая длина ребра {edge_id!r}")
        total += edge.length_m
    if not isfinite(total):
        raise ValueError("Длина маршрута не является конечным числом")
    return total


def calculate_travel_time(route: Route, context: RouteContext, time_model: TimeModel) -> float:
    """Рассчитать время пути с учётом скоростей и пробок."""

    total = 0.0
    for edge_id, edge, factor in _valid_edges(route, context, time_model):
        if not isfinite(edge.length_m) or edge.length_m <= 0:
            raise ValueError(f"Недопустимая длина ребра {edge_id!r}")
        resolved = resolve_speed(edge, time_model)
        if resolved is None:
            raise ValueError(f"Скорость ребра {edge_id!r} неизвестна или некорректна")
        total += 3.6 * edge.length_m / (resolved * factor)
    if not isfinite(total):
        raise ValueError("Время маршрута не является конечным числом")
    return total


def all_required_speeds_known(context: RouteContext, time_model: TimeModel) -> bool:
    """Проверить наличие скорости на каждом нужном для расчёта ребре."""

    for edge_id in context.graph.edges(keys=True):
        if edge_id in context.closed_edges or time_model.levels.get(edge_id, 1) == 11:
            continue
        if context.graph[edge_id[0]][edge_id[1]][edge_id[2]].get("car_access") is not True:
            continue
        edge = time_model.roads.get(edge_id)
        if edge is None:
            return False
        if resolve_speed(edge, time_model) is None:
            return False
    return True


def compute_easy_references(context: RouteContext, time_model: TimeModel) -> EasyReferences:
    """Найти минимальную длину и время пути в текущих дорожных условиях."""

    if not all_required_speeds_known(context, time_model):
        raise ValueError("Неизвестна скорость на доступной дороге")
    def by_length(edge_id: EdgeId, _attributes: Mapping[str, object]) -> float:
        return time_model.roads[edge_id].length_m

    shortest = find_connector(context.start, context.end, context, Random(0),
                              weight=by_length, complete=True)
    if shortest is None:
        raise ValueError("Не найден маршрут для расчёта минимальной длины")
    length_min = calculate_length(shortest, context, time_model)

    def by_time(edge_id: EdgeId, _attributes: Mapping[str, object]) -> float:
        edge = time_model.roads[edge_id]
        level = time_model.levels.get(edge_id, 1)
        resolved = resolve_speed(edge, time_model)
        if resolved is None:
            raise ValueError(f"Неизвестна требуемая скорость ребра {edge_id!r}")
        return 3.6 * edge.length_m / (resolved * speed_factor(level, time_model.factors))

    quickest = find_connector(context.start, context.end, context, Random(0),
                              weight=by_time, complete=True)
    if quickest is None:
        raise ValueError("Не найден маршрут для расчёта минимального времени")
    references = EasyReferences(length_min, calculate_travel_time(quickest, context, time_model))
    if not all(_finite_number(value) and value > 0 for value in
               (references.length_min_m, references.time_min_s)):
        raise ValueError("Некорректные опорные значения пресета «Лёгкий»")
    return references
