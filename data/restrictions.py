"""Общий контракт для запретов пар направленных рёбер."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, TYPE_CHECKING

import networkx as nx

from algorithm.models import EdgeId

if TYPE_CHECKING:
    from data.road_graph import NormalizedRoadData


@dataclass(frozen=True, slots=True)
class TurnRules:
    """Запрещённые переходы между направленными рёбрами."""

    forbidden: frozenset[tuple[EdgeId, EdgeId]] = frozenset()


_SIMPLE_NO = frozenset({"no_left_turn", "no_right_turn", "no_u_turn", "no_straight_on"})
_SIMPLE_ONLY = frozenset({"only_left_turn", "only_right_turn", "only_u_turn", "only_straight_on"})


def is_turn_allowed(in_edge: EdgeId, out_edge: EdgeId, rules: TurnRules) -> bool:
    """Проверить именно заданную пару полных EdgeId."""

    return (in_edge, out_edge) not in rules.forbidden


def build_forbidden_turns(
    relations: tuple[dict, ...], road_data: NormalizedRoadData,
) -> TurnRules:
    """Перенести только однозначные no/only via-node на точные пары EdgeId."""

    forbidden: set[tuple[EdgeId, EdgeId]] = set()
    for relation in relations:
        relation_id = relation.get("id")
        if type(relation_id) is not int:
            raise ValueError("restriction relation has no numeric ID")
        tags = relation.get("tags")
        members = relation.get("members")
        if not isinstance(tags, dict) or not isinstance(members, list):
            continue
        if tags.get("type") != "restriction":
            continue
        restriction = tags.get("restriction")
        if any("conditional" in key for key in tags):
            continue
        if "except" in tags or any(key.startswith("restriction:") for key in tags):
            continue
        if not isinstance(restriction, str) or restriction not in _SIMPLE_NO | _SIMPLE_ONLY:
            continue
        by_role: dict[str, list[dict]] = {"from": [], "via": [], "to": []}
        for member in members:
            if not isinstance(member, dict) or member.get("role") not in by_role:
                continue
            by_role[member["role"]].append(member)
        if any(len(by_role[role]) != 1 for role in by_role):
            continue
        from_member, via_member, to_member = (by_role[role][0] for role in ("from", "via", "to"))
        if via_member.get("type") != "node":
            continue
        if from_member.get("type") != "way" or to_member.get("type") != "way":
            continue
        from_way, via, to_way = (member.get("ref") for member in (from_member, via_member, to_member))
        if any(type(value) is not int for value in (from_way, via, to_way)):
            continue
        incoming = [edge for edge in road_data.way_to_edges.get(from_way, ()) if edge[1] == via]
        outgoing = [edge for edge in road_data.way_to_edges.get(to_way, ()) if edge[0] == via]
        if len(incoming) != 1 or len(outgoing) != 1:
            continue
        in_edge, to_edge = incoming[0], outgoing[0]
        if restriction in _SIMPLE_NO:
            forbidden.add((in_edge, to_edge))
        else:
            for edge in road_data.graph.out_edges(via, keys=True):
                if edge != to_edge:
                    forbidden.add((in_edge, edge))
    return TurnRules(frozenset(forbidden))


_ACCESS_KEYS = ("access", "vehicle", "motor_vehicle", "motorcar")
_ALLOW = frozenset({"yes", "permissive", "designated", "official"})


def is_edge_accessible(
    edge_id: EdgeId,
    road_data: NormalizedRoadData,
    traffic: Mapping[EdgeId, int] | None = None,
) -> bool:
    """Разрешить ребро только при подтверждённом автомобильном проезде."""

    if edge_id not in road_data.edges or not road_data.graph.has_edge(*edge_id):
        return False
    level = (traffic or {}).get(edge_id, 1)
    if type(level) is not int or not 1 <= level <= 11:
        return False
    if level == 11:
        return False

    attrs = road_data.edges[edge_id].raw_attributes
    if any(f"{key}:conditional" in attrs for key in (*_ACCESS_KEYS, "oneway")):
        return False
    reversed_way = attrs.get("reversed")
    if reversed_way not in (True, False) and any(
        f"{key}:{direction}" in attrs
        for key in _ACCESS_KEYS for direction in ("forward", "backward")
    ):
        return False

    value = None
    direction = "backward" if reversed_way is True else "forward"
    for key in _ACCESS_KEYS:
        if key in attrs:
            value = attrs[key]
        directional_key = f"{key}:{direction}"
        if reversed_way in (True, False) and directional_key in attrs:
            value = attrs[directional_key]
    if value is None:
        return True
    if not isinstance(value, str):
        return False
    normalized = value.strip().lower()
    return normalized in _ALLOW


def apply_access_to_graph(
    road_data: NormalizedRoadData,
    traffic: Mapping[EdgeId, int] | None = None,
) -> nx.MultiDiGraph:
    """Пометить копию графа доступными для автомобиля рёбрами."""

    graph = road_data.graph.copy()
    for edge_id in road_data.edges:
        graph[edge_id[0]][edge_id[1]][edge_id[2]]["car_access"] = is_edge_accessible(
            edge_id, road_data, traffic,
        )
    return graph
