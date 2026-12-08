"""Загрузка исходной автомобильной сети OSM и отношений ограничений."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import RLock
from typing import Iterator
from xml.etree import ElementTree

import networkx as nx
import osmnx as ox
from osmnx._errors import InsufficientResponseError, ResponseStatusCodeError
import requests

from config import GAROUTE_BBOX, OVERPASS_URL
from errors import OSMLoadError, recover, osm_error


DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "osm_cache"
OSM_MAP_URL = "https://api.openstreetmap.org/api/0.6/map"
_LOAD_LOCK = RLock()


@dataclass(frozen=True, slots=True)
class RoadData:
    """Сырой граф и отношения ограничений для маршрутизации."""

    graph: nx.MultiDiGraph
    raw_relations: tuple[dict, ...]


def _request_description() -> dict:
    return {
        "bbox_wsen": list(GAROUTE_BBOX),
        "network_type": "drive",
        "simplify": False,
        "retain_all": True,
        "osmnx_version": ox.__version__,
        "overpass_url": OVERPASS_URL,
        "relations_source": OSM_MAP_URL,
        "relations_tiles_per_axis": 2,
    }


def _cache_paths(cache_dir: Path, request: dict) -> tuple[Path, Path, Path]:
    key = sha256(json.dumps(request, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    stem = cache_dir / f"drive_{key}"
    return stem.with_suffix(".graphml"), stem.with_suffix(".relations.json"), stem.with_suffix(".metadata.json")


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_graph(graph: object) -> nx.MultiDiGraph:
    if not isinstance(graph, nx.MultiDiGraph):
        raise OSMLoadError("format", "OSM не вернул ориентированный мультиграф")
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise OSMLoadError("empty", "В выбранной области нет автомобильных дорог")
    for _, attrs in graph.nodes(data=True):
        x, y = recover(
            lambda: (float(attrs["x"]), float(attrs["y"])),
            (KeyError, TypeError, ValueError),
            lambda error: osm_error(error, "format", "У вершины OSM нет корректных координат"),
        )
        west, south, east, north = GAROUTE_BBOX
        if not (west - 0.001 <= x <= east + 0.001
                and south - 0.001 <= y <= north + 0.001):
            raise OSMLoadError("format", "Вершина OSM расположена вне запрошенной области")
    return graph


@contextmanager
def _osmnx_cache(cache_dir: Path) -> Iterator[None]:
    old_folder, old_use_cache = ox.settings.cache_folder, ox.settings.use_cache
    old_overpass_url = ox.settings.overpass_url
    old_tags = list(ox.settings.useful_tags_way)
    try:
        ox.settings.cache_folder = cache_dir / "http"
        ox.settings.use_cache = True
        ox.settings.overpass_url = OVERPASS_URL
        ox.settings.useful_tags_way = list(dict.fromkeys(old_tags + [
            "surface", "smoothness", "maxspeed:forward", "maxspeed:backward",
            "lanes:forward", "lanes:backward", "turn:lanes",
        ]))
        yield
    finally:
        ox.settings.cache_folder, ox.settings.use_cache = old_folder, old_use_cache
        ox.settings.overpass_url = old_overpass_url
        ox.settings.useful_tags_way = old_tags


def _fetch_graph(cache_dir: Path) -> nx.MultiDiGraph:
    def fetch() -> nx.MultiDiGraph:
        with _osmnx_cache(cache_dir):
            return ox.graph_from_bbox(
                GAROUTE_BBOX, network_type="drive",
                simplify=False, retain_all=True,
            )
    def convert(error: Exception):
        if isinstance(error, InsufficientResponseError):
            return osm_error(error, "empty", "OSM не нашёл автомобильных дорог в области")
        return osm_error(error, "network", "Не удалось загрузить дорожный граф OSM")

    graph = recover(
        fetch,
        (InsufficientResponseError, requests.RequestException, ResponseStatusCodeError,
         TimeoutError, ConnectionError),
        convert,
    )
    return _validate_graph(graph)


def _fetch_relations() -> tuple[dict, ...]:
    """Получить исходные отношения через OSM API небольшими плитками."""

    west, south, east, north = GAROUTE_BBOX
    middle_lon = (west + east) / 2
    middle_lat = (south + north) / 2
    boxes = (
        (west, south, middle_lon, middle_lat),
        (middle_lon, south, east, middle_lat),
        (west, middle_lat, middle_lon, north),
        (middle_lon, middle_lat, east, north),
    )
    relations: dict[int, dict] = {}
    with requests.Session() as session:
        for box in boxes:
            def request_tile():
                response = session.get(
                    OSM_MAP_URL,
                    params={"bbox": ",".join(map(str, box))},
                    timeout=90,
                    headers={"User-Agent": "GARoute/0.1 (local educational application)"},
                )
                response.raise_for_status()
                return response

            response = recover(
                request_tile,
                (requests.RequestException,),
                lambda error: osm_error(error, "network", "Не удалось загрузить ограничения OSM"),
            )

            def parse_response():
                root = ElementTree.fromstring(response.content)
                if root.tag != "osm":
                    raise ValueError("Ответ OSM не является документом osm")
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
            recover(
                parse_response,
                (ElementTree.ParseError, KeyError, ValueError),
                lambda error: osm_error(error, "format", "Ответ OSM с ограничениями имеет неверный формат"),
            )
    return tuple(relations[key] for key in sorted(relations))


def _read_cache(request: dict, paths: tuple[Path, Path, Path]) -> RoadData | None:
    graph_path, relations_path, metadata_path = paths
    if not metadata_path.exists():
        return None
    def read():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata["request"] != request or not graph_path.exists() or not relations_path.exists()
                or metadata["graph_sha256"] != _hash_file(graph_path)
                or metadata["relations_sha256"] != _hash_file(relations_path)):
            raise ValueError("cache manifest mismatch")
        graph = _validate_graph(ox.load_graphml(filepath=graph_path))
        relations = json.loads(relations_path.read_text(encoding="utf-8"))
        if not isinstance(relations, list):
            raise ValueError("invalid cached relations")
        return RoadData(graph, tuple(relations))

    return recover(
        read, (OSError, KeyError, TypeError, ValueError),
        lambda error: osm_error(error, "format", "Локальный кэш OSM повреждён; требуется явное обновление"),
    )


def _load_road_network(*, cache_dir: Path = DEFAULT_CACHE_DIR) -> RoadData:
    """Выполнить загрузку при удерживаемой блокировке общего состояния OSMnx."""

    cache_dir = Path(cache_dir)
    request = _request_description()
    paths = _cache_paths(cache_dir, request)
    cached = _read_cache(request, paths)
    if cached is not None:
        return cached

    graph = _fetch_graph(cache_dir)
    relations = _fetch_relations()
    manifest = {"request": request}
    cache_dir.mkdir(parents=True, exist_ok=True)
    graph_path, relations_path, metadata_path = paths
    graph_tmp = graph_path.with_suffix(".graphml.tmp")
    relations_tmp = relations_path.with_suffix(".json.tmp")
    metadata_tmp = metadata_path.with_suffix(".json.tmp")
    def write_cache() -> None:
        ox.save_graphml(graph, filepath=graph_tmp)
        relations_tmp.write_text(json.dumps(relations, ensure_ascii=False), encoding="utf-8")
        manifest["graph_sha256"] = _hash_file(graph_tmp)
        manifest["relations_sha256"] = _hash_file(relations_tmp)
        metadata_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(graph_tmp, graph_path)
        os.replace(relations_tmp, relations_path)
        os.replace(metadata_tmp, metadata_path)

    recover(
        write_cache, (OSError, TypeError, ValueError),
        lambda error: osm_error(error, "format", "Не удалось сохранить локальный кэш OSM"),
    )
    return RoadData(graph, relations)


def load_road_network(*, cache_dir: Path = DEFAULT_CACHE_DIR) -> RoadData:
    """Загрузить drive-граф и отношения, не допуская конкурирующей записи кэша."""

    with _LOAD_LOCK:
        return _load_road_network(cache_dir=cache_dir)
