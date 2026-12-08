"""Ручное обновление локальных данных GARoute из OSM.

Запуск: .venv/Scripts/python.exe dowload_all.py
Обычный запуск main.py этот модуль не импортирует.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import sleep
from uuid import uuid4
from typing import Iterator
from xml.etree import ElementTree

import networkx as nx
import osmnx as ox
from osmnx._errors import InsufficientResponseError, ResponseStatusCodeError
import requests

from config import GAROUTE_AREA, OVERPASS_URL, AreaConfig
from data.basemap import render_basemap
from data.osm_loader import (
    DEFAULT_CACHE_DIR, OSM_MAP_URL, OSMLoadError, _cache_paths, _graph_summary,
    _hash_file, _request_description, _validate_graph,
)


@contextmanager
def _osmnx_settings() -> Iterator[None]:
    """Временно задать источник и нужные OSM-теги для ручной загрузки."""
    old_url = ox.settings.overpass_url
    old_cache = ox.settings.use_cache
    old_tags = list(ox.settings.useful_tags_way)
    try:
        ox.settings.overpass_url = OVERPASS_URL
        ox.settings.use_cache = False
        ox.settings.useful_tags_way = list(dict.fromkeys(old_tags + [
            "surface", "smoothness", "maxspeed:forward", "maxspeed:backward",
            "lanes:forward", "lanes:backward", "turn:lanes",
        ]))
        yield
    finally:
        ox.settings.overpass_url = old_url
        ox.settings.use_cache = old_cache
        ox.settings.useful_tags_way = old_tags


def _fetch_graph(area: AreaConfig) -> nx.MultiDiGraph:
    try:
        with _osmnx_settings():
            graph = ox.graph_from_bbox(
                area.bbox, network_type=area.network_type,
                simplify=False, retain_all=True,
            )
    except InsufficientResponseError as error:
        raise OSMLoadError("empty", "OSM не нашёл автомобильных дорог в области") from error
    except (requests.RequestException, ResponseStatusCodeError, TimeoutError, ConnectionError) as error:
        raise OSMLoadError("network", f"Не удалось загрузить дорожный граф OSM: {error}") from error
    return _validate_graph(graph, area)


def _fetch_map_data(area: AreaConfig) -> tuple[tuple[dict, ...], str]:
    """Получить отношения и объекты для подложки через OSM API."""
    middle_lon = (area.west + area.east) / 2
    middle_lat = (area.south + area.north) / 2
    boxes = (
        (area.west, area.south, middle_lon, middle_lat),
        (middle_lon, area.south, area.east, middle_lat),
        (area.west, middle_lat, middle_lon, area.north),
        (middle_lon, middle_lat, area.east, area.north),
    )
    relations: dict[int, dict] = {}
    nodes: dict[int, tuple[float, float]] = {}
    ways: dict[int, tuple[tuple[int, ...], dict[str, str]]] = {}
    with requests.Session() as session:
        for box in boxes:
            try:
                response = session.get(
                    OSM_MAP_URL,
                    params={"bbox": ",".join(map(str, box))},
                    timeout=90,
                    headers={"User-Agent": "GARoute/0.1 (local educational application)"},
                )
                response.raise_for_status()
            except requests.RequestException as error:
                raise OSMLoadError("network", f"Не удалось загрузить ограничения OSM: {error}") from error
            try:
                root = ElementTree.fromstring(response.content)
                if root.tag != "osm":
                    raise ValueError("not an OSM document")
                for element in root.iter("node"):
                    nodes[int(element.attrib["id"])] = (
                        float(element.attrib["lon"]), float(element.attrib["lat"]),
                    )
                for element in root.iter("way"):
                    tags = {tag.attrib["k"]: tag.attrib["v"] for tag in element.iter("tag")}
                    if not ("highway" in tags or "building" in tags or "landuse" in tags
                            or "natural" in tags or "leisure" in tags or "railway" in tags
                            or "waterway" in tags):
                        continue
                    refs = tuple(int(nd.attrib["ref"]) for nd in element.iter("nd"))
                    ways[int(element.attrib["id"])] = (refs, tags)
                for element in root.iter("relation"):
                    tags = {tag.attrib["k"]: tag.attrib["v"] for tag in element.iter("tag")}
                    if tags.get("type") != "restriction":
                        continue
                    relation_id = int(element.attrib["id"])
                    members = [
                        {"type": member.attrib["type"], "ref": int(member.attrib["ref"]),
                         "role": member.attrib.get("role", "")}
                        for member in element.iter("member")
                    ]
                    relations[relation_id] = {
                        "type": "relation", "id": relation_id,
                        "members": members, "tags": tags,
                        "version": element.attrib.get("version"),
                        "timestamp": element.attrib.get("timestamp"),
                    }
            except (ElementTree.ParseError, KeyError, ValueError) as error:
                raise OSMLoadError("format", "Ответ OSM с ограничениями имеет неверный формат") from error
    return tuple(relations[key] for key in sorted(relations)), render_basemap(area, nodes, ways)


def download_all(area: AreaConfig = GAROUTE_AREA, *, cache_dir: Path = DEFAULT_CACHE_DIR) -> dict:
    """Скачать свежие данные и заменить локальный снимок только после полного успеха."""
    graph = _fetch_graph(area)
    relations, basemap_svg = _fetch_map_data(area)
    request = _request_description(area)
    metadata = {
        "request": request,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "OpenStreetMap: drive graph via OSMnx/Overpass; restriction relations via OSM API v0.6/map",
        "relation_count": len(relations),
        **_graph_summary(graph),
    }
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    legacy_paths = _cache_paths(cache_dir, request)
    stem = cache_dir / f"{legacy_paths[0].stem}_{uuid4().hex[:12]}"
    graph_path, relations_path, metadata_path = (
        stem.with_suffix(".graphml"), stem.with_suffix(".relations.json"),
        stem.with_suffix(".metadata.json"),
    )
    basemap_path = graph_path.with_suffix(".basemap.svg")
    pointer = legacy_paths[2].with_name(legacy_paths[2].name.replace(".metadata.json", ".current.json"))
    graph_tmp = graph_path.with_suffix(".graphml.tmp")
    relations_tmp = relations_path.with_suffix(".json.tmp")
    metadata_tmp = metadata_path.with_suffix(".json.tmp")
    basemap_tmp = basemap_path.with_suffix(".svg.tmp")
    pointer_tmp = stem.with_suffix(".current.json.tmp")
    try:
        ox.save_graphml(graph, filepath=graph_tmp)
        relations_tmp.write_text(json.dumps(relations, ensure_ascii=False), encoding="utf-8")
        basemap_tmp.write_text(basemap_svg, encoding="utf-8")
        metadata["graph_sha256"] = _hash_file(graph_tmp)
        metadata["relations_sha256"] = _hash_file(relations_tmp)
        metadata["basemap_sha256"] = _hash_file(basemap_tmp)
        metadata_tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(graph_tmp, graph_path)
        os.replace(relations_tmp, relations_path)
        os.replace(basemap_tmp, basemap_path)
        os.replace(metadata_tmp, metadata_path)
        pointer_tmp.write_text(json.dumps({"stem": stem.name}), encoding="utf-8")
        for attempt in range(10):
            try:
                os.replace(pointer_tmp, pointer)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                sleep(0.2)
    except (OSError, TypeError, ValueError) as error:
        raise OSMLoadError("format", f"Не удалось сохранить данные OSM: {error}") from error
    return metadata


if __name__ == "__main__":
    result = download_all()
    print(f"Данные OSM сохранены: {result['nodes']} узлов, {result['edges']} рёбер, "
          f"{result['relation_count']} отношений; {result['fetched_at_utc']}")
