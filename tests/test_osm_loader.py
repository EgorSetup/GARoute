"""Границы, кэш и честные ошибки загрузки OSM без сетевых запросов."""

import networkx as nx
import pytest
import requests

from config import GAROUTE_BBOX
from data import osm_loader


def sample_graph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph(crs="epsg:4326")
    graph.add_node(1, x=30.38, y=60.01)
    graph.add_node(2, x=30.39, y=60.01)
    graph.add_edge(1, 2, key=0, osmid=42, length=100.0, highway="residential")
    graph.add_edge(2, 1, key=0, osmid=42, length=100.0, highway="residential")
    return graph


def test_road_area_is_fixed() -> None:
    assert GAROUTE_BBOX == (30.342574, 59.988787, 30.427426, 60.031213)
    assert osm_loader._request_description()["network_type"] == "drive"


def test_cache_reuses_graph_and_relations(monkeypatch, tmp_path) -> None:
    calls = {"graph": 0, "relations": 0}
    def graph(cache_dir):
        calls["graph"] += 1
        return sample_graph()
    def relations():
        calls["relations"] += 1
        return ({"type": "relation", "id": 7, "members": [],
                 "tags": {"type": "restriction", "restriction": "no_left_turn"}},)
    monkeypatch.setattr(osm_loader, "_fetch_graph", graph)
    monkeypatch.setattr(osm_loader, "_fetch_relations", relations)
    first = osm_loader.load_road_network(cache_dir=tmp_path)
    second = osm_loader.load_road_network(cache_dir=tmp_path)
    assert first.graph.number_of_edges() == second.graph.number_of_edges() == 2
    assert second.raw_relations[0]["id"] == 7
    assert calls == {"graph": 1, "relations": 1}


def test_network_error(monkeypatch, tmp_path) -> None:
    def unavailable(*args, **kwargs):
        raise requests.Timeout("timed out")
    monkeypatch.setattr(osm_loader.ox, "graph_from_bbox", unavailable)
    with pytest.raises(osm_loader.OSMLoadError) as error:
        osm_loader.load_road_network(cache_dir=tmp_path)
    assert str(error.value) == "Не удалось загрузить дорожный граф OSM"


def test_empty_area(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(osm_loader.ox, "graph_from_bbox", lambda *args, **kwargs: nx.MultiDiGraph())
    with pytest.raises(osm_loader.OSMLoadError) as error:
        osm_loader.load_road_network(cache_dir=tmp_path)
    assert str(error.value) == "В выбранной области нет автомобильных дорог"


def test_relation_format_error(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(osm_loader, "_fetch_graph", lambda cache: sample_graph())
    class Response:
        content = b"not XML"
        def raise_for_status(self):
            pass
    class Session:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def get(self, *args, **kwargs):
            return Response()
    monkeypatch.setattr(osm_loader.requests, "Session", Session)
    with pytest.raises(osm_loader.OSMLoadError) as error:
        osm_loader.load_road_network(cache_dir=tmp_path)
    assert str(error.value) == "Ответ OSM с ограничениями имеет неверный формат"


def test_raw_relations_are_deduplicated_across_tiles(monkeypatch) -> None:
    class Response:
        content = (b'<osm><relation id="7" version="2" timestamp="2026-01-01T00:00:00Z">'
                   b'<member type="way" ref="123" role="from"/>'
                   b'<member type="node" ref="456" role="via"/>'
                   b'<tag k="type" v="restriction"/>'
                   b'<tag k="restriction" v="no_left_turn"/>'
                   b'</relation></osm>')
        def raise_for_status(self):
            pass
    class Session:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def get(self, *args, **kwargs):
            return Response()
    monkeypatch.setattr(osm_loader.requests, "Session", Session)
    relations = osm_loader._fetch_relations()
    assert len(relations) == 1
    assert relations[0]["members"][0] == {"type": "way", "ref": 123, "role": "from"}
    assert relations[0]["tags"]["restriction"] == "no_left_turn"
