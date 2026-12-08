"""Границы, кэш и честные ошибки загрузки OSM без сетевых запросов."""

import networkx as nx
from pyproj import Geod
import pytest
import requests

import dowload_all
from config import AreaConfig, GAROUTE_AREA
from data import osm_loader
from data.basemap import render_basemap
from interface.map_view import MapHandle, show_load_error


def sample_graph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph(crs="epsg:4326")
    graph.add_node(1, x=30.38, y=60.01)
    graph.add_node(2, x=30.39, y=60.01)
    graph.add_edge(1, 2, key=0, osmid=42, length=100.0, highway="residential")
    graph.add_edge(2, 1, key=0, osmid=42, length=100.0, highway="residential")
    return graph


def test_area_expansion_is_explicit() -> None:
    area = GAROUTE_AREA
    assert area.bbox == (30.342574, 59.988787, 30.427426, 60.031213)
    assert area.network_type == "drive"
    expanded = area.expanded()
    assert area.bbox == (30.342574, 59.988787, 30.427426, 60.031213)
    assert expanded.west < area.west and expanded.east > area.east
    assert expanded.south < area.south and expanded.north > area.north
    geod = Geod(ellps="WGS84")
    assert geod.inv(area.west, area.north, expanded.west, area.north)[2] == pytest.approx(1000, abs=3)
    with pytest.raises(ValueError, match="WGS84"):
        AreaConfig(59.0, 60.0, 30.4, 30.3)


def test_current_area_doubles_original_footprint_around_same_center() -> None:
    original = AreaConfig(north=60.025, south=59.995, east=30.415, west=30.355)
    current = GAROUTE_AREA
    assert (current.north + current.south) / 2 == pytest.approx((original.north + original.south) / 2)
    assert (current.east + current.west) / 2 == pytest.approx((original.east + original.west) / 2)
    original_area = (original.north - original.south) * (original.east - original.west)
    current_area = (current.north - current.south) * (current.east - current.west)
    assert current_area / original_area == pytest.approx(2, rel=1e-4)


def test_cache_metadata(monkeypatch, tmp_path) -> None:
    calls = {"graph": 0, "relations": 0}
    def graph(area):
        calls["graph"] += 1
        return sample_graph()
    def map_data(area):
        calls["relations"] += 1
        return (({"type": "relation", "id": 7, "members": [],
                  "tags": {"type": "restriction", "restriction": "no_left_turn"}},),
                '<svg xmlns="http://www.w3.org/2000/svg"/>')
    monkeypatch.setattr(dowload_all, "_fetch_graph", graph)
    monkeypatch.setattr(dowload_all, "_fetch_map_data", map_data)
    dowload_all.download_all(GAROUTE_AREA, cache_dir=tmp_path)
    first = osm_loader.load_road_network(GAROUTE_AREA, cache_dir=tmp_path)
    assert first.cache_hit and first.metadata["nodes"] == 2
    assert first.metadata["edges"] == 2 and first.metadata["relation_count"] == 1
    assert first.metadata["request"]["bbox_wsen"] == list(GAROUTE_AREA.bbox)
    assert first.metadata["request"]["simplify"] is False
    assert first.metadata["fetched_at_utc"] and first.metadata["source"]
    assert first.graph.number_of_edges() == 2
    assert first.raw_relations[0]["id"] == 7
    assert first.basemap_path is not None and first.basemap_path.exists()
    assert calls == {"graph": 1, "relations": 1}
    dowload_all.download_all(GAROUTE_AREA, cache_dir=tmp_path)
    updated = osm_loader.load_road_network(GAROUTE_AREA, cache_dir=tmp_path)
    assert updated.basemap_path != first.basemap_path
    assert first.basemap_path.exists()
    assert calls == {"graph": 2, "relations": 2}


def test_missing_snapshot_never_uses_network(monkeypatch, tmp_path) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("network call from app")
    monkeypatch.setattr(osm_loader.ox, "graph_from_bbox", forbidden)
    monkeypatch.setattr(requests, "Session", forbidden)
    with pytest.raises(osm_loader.OSMLoadError) as error:
        osm_loader.load_road_network(GAROUTE_AREA, cache_dir=tmp_path)
    assert error.value.kind == "missing"
    assert "dowload_all.py" in error.value.detail


def test_network_error(monkeypatch) -> None:
    def unavailable(*args, **kwargs):
        raise requests.Timeout("timed out")
    monkeypatch.setattr(dowload_all.ox, "graph_from_bbox", unavailable)
    with pytest.raises(osm_loader.OSMLoadError) as error:
        dowload_all._fetch_graph(GAROUTE_AREA)
    assert error.value.kind == "network"


def test_empty_area(monkeypatch) -> None:
    monkeypatch.setattr(dowload_all.ox, "graph_from_bbox", lambda *args, **kwargs: nx.MultiDiGraph())
    with pytest.raises(osm_loader.OSMLoadError) as error:
        dowload_all._fetch_graph(GAROUTE_AREA)
    assert error.value.kind == "empty"


def test_relation_format_error(monkeypatch) -> None:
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
    monkeypatch.setattr(dowload_all.requests, "Session", Session)
    with pytest.raises(osm_loader.OSMLoadError) as error:
        dowload_all._fetch_map_data(GAROUTE_AREA)
    assert error.value.kind == "format"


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
    monkeypatch.setattr(dowload_all.requests, "Session", Session)
    relations, svg = dowload_all._fetch_map_data(GAROUTE_AREA)
    assert len(relations) == 1
    assert relations[0]["members"][0] == {"type": "way", "ref": 123, "role": "from"}
    assert relations[0]["tags"]["restriction"] == "no_left_turn"
    assert svg.startswith("<svg")


def test_offline_basemap_contains_roads_and_labels() -> None:
    nodes = {1: (30.35, 60.0), 2: (30.39, 60.0), 3: (30.40, 60.02)}
    ways = {1: ((1, 2), {"highway": "residential", "name": "Тестовая улица"}),
            2: ((2, 3), {"highway": "primary"})}
    svg = render_basemap(GAROUTE_AREA, nodes, ways)
    assert "Тестовая улица" in svg
    assert "#ffffff" in svg and "<path" in svg


def test_error_visible_in_map_status() -> None:
    class Label:
        text = ""
        def set_text(self, text):
            self.text = text
    label = Label()
    show_load_error(MapHandle(None, label), osm_loader.OSMLoadError("missing", "нет файлов"))
    assert label.text == "Нет локальных дорог: нет файлов"
