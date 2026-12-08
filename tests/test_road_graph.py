"""Нормализация исходного графа для маршрутизации."""

import networkx as nx
import pytest
from shapely.geometry import LineString

from algorithm.models import RoadEdge
from data.osm_loader import RoadData
from data.road_graph import build_road_data


def raw_data(graph: nx.MultiDiGraph) -> RoadData:
    return RoadData(graph, ())


def graph_with_parallel_edges() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph(crs="epsg:4326")
    graph.add_node(1, x=30.38, y=60.01)
    graph.add_node(2, x=30.39, y=60.02)
    graph.add_edge(1, 2, key=0, osmid=100, length=120.0,
                   maxspeed="40", highway="residential", reversed=False)
    graph.add_edge(1, 2, key=1, osmid=200, length=140.0,
                   maxspeed="25 mph", highway="primary", reversed=False)
    graph.add_edge(2, 1, key=0, osmid=100, length=120.0,
                   maxspeed="RU:urban", highway="residential", reversed=True)
    return graph


def test_parallel_keys() -> None:
    data = build_road_data(raw_data(graph_with_parallel_edges()))
    assert set(data.edges) == {(1, 2, 0), (1, 2, 1), (2, 1, 0)}
    assert data.edges[1, 2, 0].osm_way_ids == (100,)
    assert data.edges[1, 2, 1].osm_way_ids == (200,)
    assert set(data.way_to_edges[100]) == {(1, 2, 0), (2, 1, 0)}
    assert data.edges[1, 2, 0].length_m == 120
    assert data.edges[1, 2, 1].length_m == 140
    assert data.edges[1, 2, 1].speed_kph == pytest.approx(40.2336)


def test_geometry_direction() -> None:
    graph = graph_with_parallel_edges()
    graph[1][2][0]["geometry"] = LineString([(30.39, 60.02), (30.385, 60.015), (30.38, 60.01)])
    data = build_road_data(raw_data(graph))
    edge = data.edges[1, 2, 0]
    assert isinstance(edge, RoadEdge)
    assert edge.geometry_lonlat == ((30.38, 60.01), (30.385, 60.015), (30.39, 60.02))
    assert data.edges[2, 1, 0].geometry_lonlat == ((30.39, 60.02), (30.38, 60.01))


def test_missing_length_is_measured_from_geometry() -> None:
    graph = graph_with_parallel_edges()
    graph[1][2][0].pop("length")
    edge = build_road_data(raw_data(graph)).edges[1, 2, 0]
    assert 1200 < edge.length_m < 1300


def test_missing_speed() -> None:
    graph = graph_with_parallel_edges()
    graph[1][2][0].pop("maxspeed")
    graph[1][2][1]["maxspeed"] = ["40", "60"]
    data = build_road_data(raw_data(graph))
    assert data.edges[1, 2, 0].speed_kph is None
    assert data.edges[1, 2, 1].speed_kph is None
    assert data.edges[2, 1, 0].speed_kph == 60
    assert data.edges[1, 2, 1].raw_attributes["maxspeed"] == ["40", "60"]


def test_osm_way_mapping() -> None:
    graph = graph_with_parallel_edges()
    graph[1][2][0]["osmid"] = [100, 101, 100]
    graph[1][2][0]["maxspeed:forward"] = "30 km/h"
    graph[2][1][0]["maxspeed:backward"] = "45"
    data = build_road_data(raw_data(graph))
    assert data.edges[1, 2, 0].osm_way_ids == (100, 101)
    assert (1, 2, 0) in data.way_to_edges[101]
    assert data.edges[1, 2, 0].speed_kph == 30
    assert data.edges[2, 1, 0].speed_kph == 45
    assert graph[2][1][0]["maxspeed"] == "RU:urban"


@pytest.mark.parametrize("highway,raw_speed,expected", [
    ("residential", "30", 30),
    ("residential", "RU:urban", 60),
    ("living_street", "RU:living_street", 20),
    ("living_street", None, 20),
    ("unclassified", None, 60),
    ("secondary_link", None, 60),
    ("service", None, None),
    ("residential", "30;50", None),
])
def test_urban_speed_policy(highway, raw_speed, expected) -> None:
    graph = graph_with_parallel_edges()
    attrs = graph[1][2][0]
    attrs["highway"] = highway
    attrs.pop("maxspeed")
    if raw_speed is not None:
        attrs["maxspeed"] = raw_speed
    edge = build_road_data(raw_data(graph), urban_context=True).edges[1, 2, 0]
    assert edge.speed_kph == expected
    assert graph[1][2][0].get("maxspeed") == raw_speed
