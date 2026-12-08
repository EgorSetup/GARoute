"""Модель скорости и редактируемые сегменты пробок."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from typing import Mapping
from zlib import crc32

import networkx as nx
from pyproj import Geod

from algorithm.models import EdgeId, RoadEdge
from config import TRAFFIC_SPEED_FACTORS
from data.road_graph import NormalizedRoadData
from data.restrictions import is_edge_accessible
from errors import recover


_GEOD = Geod(ellps="WGS84")


@dataclass(frozen=True, slots=True)
class CoveredInterval:
    """Часть ребра, покрытая дорожным сегментом пробок."""

    edge_id: EdgeId
    start_m: float
    end_m: float


@dataclass(frozen=True, slots=True)
class VisualSegment:
    """Редактируемый сегмент дороги на карте."""

    segment_id: str
    way_id: int
    name: str
    geometry_lonlat: tuple[tuple[float, float], ...]
    length_m: float
    coverage: tuple[CoveredInterval, ...]


@dataclass(frozen=True, slots=True)
class SegmentationIssue:
    """Ошибка, из-за которой дорожный сегмент нельзя редактировать."""

    edge_id: EdgeId
    reason: str


@dataclass(frozen=True, slots=True)
class SegmentCollection:
    """Сегменты пробок и результаты проверки их покрытия."""

    segments: tuple[VisualSegment, ...]
    issues: tuple[SegmentationIssue, ...]
    target_lengths: tuple[tuple[EdgeId, float], ...] = ()


def modeled_default_levels(coverage: SegmentCollection, roads: NormalizedRoadData) -> dict[str, int]:
    """Создать начальные уровни пробок с замедлением у перекрёстков."""

    graph = roads.graph
    junctions = {
        node for node, attrs in graph.nodes(data=True)
        if len(set(graph.predecessors(node)) | set(graph.successors(node))) >= 3
        or attrs.get("highway") == "traffic_signals"
    }
    levels: dict[str, int] = {}
    for segment in coverage.segments:
        near_junction = any(
            (interval.start_m < 120 and interval.edge_id[0] in junctions)
            or (roads.edges[interval.edge_id].length_m - interval.end_m < 120
                and interval.edge_id[1] in junctions)
            for interval in segment.coverage
        )
        if not near_junction:
            continue
        choice = crc32(segment.segment_id.encode("utf-8")) % 100
        if choice < 65:
            levels[segment.segment_id] = 4 if choice < 35 else 6 if choice < 58 else 8
    return levels


def _edge_order(edge_id: EdgeId) -> str:
    return repr(edge_id)


def _geometry_lengths(edge: RoadEdge) -> tuple[float, ...]:
    """Рассчитать длины частей геометрической линии."""

    points = edge.geometry_lonlat
    if not isinstance(points, (tuple, list)) or len(points) < 2 or any(
        not isinstance(point, (tuple, list)) or len(point) != 2
        or any(type(value) not in (int, float) for value in point)
        or not all(isfinite(value) for value in point)
        or not -180 <= point[0] <= 180 or not -90 <= point[1] <= 90
        for point in points
    ):
        raise ValueError("Некорректная геометрия")
    cumulative = [0.0]
    for first, second in zip(points, points[1:]):
        _, _, distance = _GEOD.inv(*first, *second)
        if not isfinite(distance) or distance < 0:
            raise ValueError("Некорректная геометрия")
        cumulative.append(cumulative[-1] + distance)
    if cumulative[-1] <= 0:
        raise ValueError("Некорректная геометрия")
    return tuple(cumulative)


def _point_at(points: tuple[tuple[float, float], ...], distances: tuple[float, ...],
              target: float) -> tuple[float, float]:
    if target <= 0:
        return points[0]
    if target >= distances[-1]:
        return points[-1]
    for index in range(len(points) - 1):
        if distances[index + 1] < target or distances[index + 1] == distances[index]:
            continue
        first, second = points[index], points[index + 1]
        azimuth, _, length = _GEOD.inv(*first, *second)
        lon, lat, _ = _GEOD.fwd(*first, azimuth, target - distances[index])
        return lon, lat
    raise ValueError("Некорректная геометрия")


def _slice_geometry(edge: RoadEdge, distances: tuple[float, ...],
                    start_m: float, end_m: float) -> tuple[tuple[float, float], ...]:
    """Вырезать часть линии дороги по её длине."""

    start = distances[-1] * start_m / edge.length_m
    end = distances[-1] * end_m / edge.length_m
    points = [_point_at(edge.geometry_lonlat, distances, start)]
    points.extend(point for point, distance in zip(edge.geometry_lonlat[1:-1], distances[1:-1])
                  if start < distance < end)
    points.append(_point_at(edge.geometry_lonlat, distances, end))
    return tuple(point for index, point in enumerate(points)
                 if index == 0 or point != points[index - 1])


def _chains(edges: tuple[EdgeId, ...]) -> tuple[tuple[EdgeId, ...], ...]:
    """Собрать последовательные рёбра одной дороги в цепочки."""

    incoming: dict[object, list[EdgeId]] = defaultdict(list)
    outgoing: dict[object, list[EdgeId]] = defaultdict(list)
    for edge_id in edges:
        outgoing[edge_id[0]].append(edge_id)
        incoming[edge_id[1]].append(edge_id)
    successor: dict[EdgeId, EdgeId] = {}
    for edge_id in edges:
        candidates = [next_edge for next_edge in outgoing[edge_id[1]]
                      if next_edge[1] != edge_id[0]]
        if len(candidates) != 1:
            continue
        next_edge = candidates[0]
        predecessors = [previous for previous in incoming[next_edge[0]]
                        if previous[0] != next_edge[1]]
        if predecessors == [edge_id]:
            successor[edge_id] = next_edge
    has_predecessor = set(successor.values())
    ordered = sorted((edge for edge in edges if edge not in has_predecessor), key=_edge_order)
    ordered.extend(sorted((edge for edge in edges if edge in has_predecessor), key=_edge_order))
    seen: set[EdgeId] = set()
    chains = []
    for first in ordered:
        if first in seen:
            continue
        chain = []
        edge = first
        while edge not in seen:
            chain.append(edge)
            seen.add(edge)
            if edge not in successor:
                break
            edge = successor[edge]
        chains.append(tuple(chain))
    return tuple(chains)


def build_visual_segments(
    road_data: NormalizedRoadData, segment_length: float,
    street_policy: str = "osm_way",
) -> SegmentCollection:
    """Разбить дороги на редактируемые сегменты пробок."""

    if (type(segment_length) not in (int, float) or not isfinite(segment_length)
            or segment_length <= 0):
        raise ValueError("Длина сегмента должна быть положительной и конечной")
    if street_policy != "osm_way":
        raise ValueError("Неподдерживаемое правило объединения улиц")
    if not isinstance(road_data.graph, nx.MultiDiGraph):
        raise ValueError("Дорожные данные должны быть ориентированным мультиграфом")
    by_way: dict[int, list[EdgeId]] = defaultdict(list)
    geometry_lengths: dict[EdgeId, tuple[float, ...]] = {}
    issues: list[SegmentationIssue] = []
    target_edges = [edge_id for edge_id in road_data.graph.edges(keys=True)
                    if is_edge_accessible(edge_id, road_data)]
    for edge_id in target_edges:
        edge = road_data.edges.get(edge_id)
        if edge is None:
            issues.append(SegmentationIssue(edge_id, "missing_normalized_edge"))
            continue
        if len(edge.osm_way_ids) != 1:
            issues.append(SegmentationIssue(edge_id, "ambiguous_way_id"))
            continue
        if type(edge.length_m) not in (int, float) or not isfinite(edge.length_m) or edge.length_m <= 0:
            issues.append(SegmentationIssue(edge_id, "invalid_length"))
            continue
        measured = recover(lambda: _geometry_lengths(edge), (ValueError,), lambda error: error)
        if isinstance(measured, ValueError):
            issues.append(SegmentationIssue(edge_id, "invalid_geometry"))
            continue
        geometry_lengths[edge_id] = measured
        by_way[edge.osm_way_ids[0]].append(edge_id)

    segments: list[VisualSegment] = []
    for way_id in sorted(by_way):
        for chain_index, chain in enumerate(_chains(tuple(by_way[way_id]))):
            part_index = 0
            coverage: list[CoveredInterval] = []
            geometry: list[tuple[float, float]] = []
            accumulated = 0.0
            name = next((raw for edge_id in chain
                         if isinstance(raw := road_data.edges[edge_id].raw_attributes.get("name"), str)
                         and raw.strip()), f"way {way_id}")

            def flush() -> None:
                nonlocal part_index, accumulated
                if not coverage:
                    return
                segments.append(VisualSegment(
                    f"{way_id}:{chain_index}:{part_index}", way_id, name,
                    tuple(geometry), accumulated, tuple(coverage),
                ))
                part_index += 1
                coverage.clear()
                geometry.clear()
                accumulated = 0.0

            for edge_id in chain:
                edge = road_data.edges[edge_id]
                start = 0.0
                while start < edge.length_m:
                    remaining = segment_length - accumulated
                    end = min(edge.length_m, start + remaining)
                    if end <= start:
                        raise ValueError(f"Длина сегмента не увеличивается на ребре {edge_id!r}")
                    piece = _slice_geometry(edge, geometry_lengths[edge_id], start, end)
                    if not geometry:
                        geometry.extend(piece)
                    else:
                        geometry.extend(piece[1:] if geometry[-1] == piece[0] else piece)
                    coverage.append(CoveredInterval(edge_id, start, end))
                    accumulated += end - start
                    start = end
                    if accumulated >= segment_length:
                        flush()
            flush()

    covered: dict[EdgeId, list[CoveredInterval]] = defaultdict(list)
    for segment in segments:
        for interval in segment.coverage:
            covered[interval.edge_id].append(interval)
    issue_edges = {issue.edge_id for issue in issues}
    for edge_id in target_edges:
        if edge_id in issue_edges:
            continue
        intervals = sorted(covered[edge_id], key=lambda item: item.start_m)
        previous = 0.0
        for interval in intervals:
            if interval.start_m != previous or interval.end_m <= interval.start_m:
                issues.append(SegmentationIssue(edge_id, "invalid_coverage"))
                break
            previous = interval.end_m
        else:
            if previous != road_data.edges[edge_id].length_m:
                issues.append(SegmentationIssue(edge_id, "missing_coverage"))
    return SegmentCollection(
        tuple(segments), tuple(issues),
        tuple((edge_id, road_data.edges[edge_id].length_m)
              for edge_id in target_edges if edge_id in road_data.edges),
    )


def assign_edge_levels(
    coverage: SegmentCollection, segment_levels: Mapping[str, int],
    policy: str = "dominant_coverage",
) -> dict[EdgeId, int]:
    """Назначить рёбрам уровни покрывающих их сегментов."""

    if policy != "dominant_coverage":
        raise ValueError("Неподдерживаемое правило покрытия рёбер")
    if coverage.issues:
        raise ValueError(f"После сегментации осталось непокрытых или некорректных рёбер: {len(coverage.issues)}")
    segment_ids = {segment.segment_id for segment in coverage.segments}
    if len(segment_ids) != len(coverage.segments):
        raise ValueError("Идентификатор сегмента повторяется")
    unknown_ids = set(segment_levels) - segment_ids
    if unknown_ids:
        raise ValueError(f"Неизвестные идентификаторы сегментов: {sorted(unknown_ids)!r}")
    if any(type(level) is not int or not 1 <= level <= 11
           for level in segment_levels.values()):
        raise ValueError("Уровни пробок должны быть целыми числами от 1 до 11")

    lengths: dict[EdgeId, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    intervals: dict[EdgeId, list[CoveredInterval]] = defaultdict(list)
    for segment in coverage.segments:
        for interval in segment.coverage:
            if (type(interval.start_m) not in (int, float)
                    or type(interval.end_m) not in (int, float)
                    or not isfinite(interval.start_m) or not isfinite(interval.end_m)
                    or interval.start_m < 0 or interval.end_m <= interval.start_m):
                raise ValueError(f"Некорректный интервал покрытия ребра {interval.edge_id!r}")
            lengths[interval.edge_id][segment.segment_id] += interval.end_m - interval.start_m
            intervals[interval.edge_id].append(interval)

    expected = dict(coverage.target_lengths)
    if len(expected) != len(coverage.target_lengths):
        raise ValueError("Целевое ребро указано повторно")
    if lengths and not expected:
        raise ValueError("Для проверки покрытия нужны длины целевых рёбер")
    if expected and set(lengths) != set(expected):
        raise ValueError("Покрытие рёбер не совпадает с целевой сетью")
    for edge_id, total_length in expected.items():
        ordered = sorted(intervals[edge_id], key=lambda item: item.start_m)
        previous = 0.0
        for interval in ordered:
            if interval.start_m != previous:
                raise ValueError(f"Пропуск или пересечение в покрытии ребра {edge_id!r}")
            previous = interval.end_m
        if previous != total_length:
            raise ValueError(f"Покрытие ребра {edge_id!r} неполное")

    result = {}
    for edge_id, amounts in lengths.items():
        winner = max(sorted(amounts), key=lambda segment_id: (
            amounts[segment_id], segment_levels.get(segment_id, 1),
        ))
        result[edge_id] = segment_levels.get(winner, 1)
    return result


def speed_factor(level: int, factors: Mapping[int, float] = TRAFFIC_SPEED_FACTORS) -> float:
    """Вернуть коэффициент скорости для уровня пробки."""

    if type(level) is not int or not 1 <= level <= 11:
        raise ValueError(f"Недопустимый уровень пробок: {level!r}")
    if level == 11:
        raise ValueError("Уровень пробок 11 закрывает ребро")
    factor = factors.get(level)
    if type(factor) not in (int, float) or not isfinite(factor) or factor <= 0 or factor > 1:
        raise ValueError(f"Недопустимый коэффициент скорости для уровня пробок {level}")
    return float(factor)
