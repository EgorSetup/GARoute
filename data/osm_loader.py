"""Чтение сохранённой автомобильной сети OSM без обращения к сети."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from threading import RLock

import networkx as nx
import osmnx as ox

from config import AreaConfig, OVERPASS_URL


DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "osm_cache"
OSM_MAP_URL = "https://api.openstreetmap.org/api/0.6/map"
_LOAD_LOCK = RLock()


class OSMLoadError(RuntimeError):
    """Ошибка сети, формата или пустой области с понятным типом для UI."""

    def __init__(self, kind: str, detail: str):
        self.kind = kind
        self.detail = detail
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class RoadData:
    """Сырой граф, полные OSM-отношения и происхождение загрузки."""

    graph: nx.MultiDiGraph
    raw_relations: tuple[dict, ...]
    metadata: dict
    cache_hit: bool
    basemap_path: Path | None = None


def _request_description(area: AreaConfig) -> dict:
    return {
        "bbox_wsen": list(area.bbox),
        "network_type": area.network_type,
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


def _current_paths(cache_dir: Path, request: dict) -> tuple[Path, Path, Path]:
    """Выбрать опубликованный снимок, сохраняя поддержку прежних файлов."""
    legacy = _cache_paths(cache_dir, request)
    pointer = legacy[2].with_name(legacy[2].name.replace(".metadata.json", ".current.json"))
    if not pointer.exists():
        return legacy
    try:
        name = json.loads(pointer.read_text(encoding="utf-8"))["stem"]
        if not isinstance(name, str) or not name.startswith(legacy[0].stem + "_") or Path(name).name != name:
            raise ValueError("invalid snapshot name")
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise OSMLoadError("format", "Указатель локального снимка OSM повреждён") from error
    stem = cache_dir / name
    return stem.with_suffix(".graphml"), stem.with_suffix(".relations.json"), stem.with_suffix(".metadata.json")


def _hash_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_graph(graph: object, area: AreaConfig) -> nx.MultiDiGraph:
    if not isinstance(graph, nx.MultiDiGraph):
        raise OSMLoadError("format", "OSM не вернул ориентированный мультиграф")
    if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
        raise OSMLoadError("empty", "В выбранной области нет автомобильных дорог")
    for _, attrs in graph.nodes(data=True):
        try:
            x, y = float(attrs["x"]), float(attrs["y"])
        except (KeyError, TypeError, ValueError) as error:
            raise OSMLoadError("format", "У вершины OSM нет корректных координат") from error
        if not (area.west - 0.001 <= x <= area.east + 0.001
                and area.south - 0.001 <= y <= area.north + 0.001):
            raise OSMLoadError("format", "Вершина OSM расположена вне запрошенной области")
    return graph


def _graph_summary(graph: nx.MultiDiGraph) -> dict:
    weak = [len(nodes) for nodes in nx.weakly_connected_components(graph)]
    strong = [len(nodes) for nodes in nx.strongly_connected_components(graph)]
    xs = [float(attrs["x"]) for _, attrs in graph.nodes(data=True)]
    ys = [float(attrs["y"]) for _, attrs in graph.nodes(data=True)]
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "weak_components": len(weak),
        "largest_weak_component": max(weak),
        "strong_components": len(strong),
        "largest_strong_component": max(strong),
        "graph_bbox_wsen": [min(xs), min(ys), max(xs), max(ys)],
    }


def _read_cache(area: AreaConfig, request: dict, paths: tuple[Path, Path, Path]) -> RoadData | None:
    graph_path, relations_path, metadata_path = paths
    if not metadata_path.exists():
        return None
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata["request"] != request or not graph_path.exists() or not relations_path.exists()
                or metadata["graph_sha256"] != _hash_file(graph_path)
                or metadata["relations_sha256"] != _hash_file(relations_path)):
            raise ValueError("cache manifest mismatch")
        basemap_path = graph_path.with_suffix(".basemap.svg")
        if "basemap_sha256" in metadata and (
            not basemap_path.exists() or metadata["basemap_sha256"] != _hash_file(basemap_path)
        ):
            raise ValueError("basemap manifest mismatch")
        graph = _validate_graph(ox.load_graphml(filepath=graph_path), area)
        relations = json.loads(relations_path.read_text(encoding="utf-8"))
        if not isinstance(relations, list):
            raise ValueError("invalid cached relations")
        return RoadData(graph, tuple(relations), metadata, True,
                        basemap_path if "basemap_sha256" in metadata else None)
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise OSMLoadError("format", "Локальный кэш OSM повреждён; требуется явное обновление") from error


def _load_road_network(
    area: AreaConfig, *, cache_dir: Path = DEFAULT_CACHE_DIR,
) -> RoadData:
    """Прочитать локальный снимок; отсутствие данных не вызывает загрузку."""

    cache_dir = Path(cache_dir)
    request = _request_description(area)
    paths = _current_paths(cache_dir, request)
    cached = _read_cache(area, request, paths)
    if cached is None:
        raise OSMLoadError(
            "missing", "Нет локальных данных OSM для текущей области. "
            "Запустите вручную dowload_all.py при подключённом интернете",
        )
    return cached


def load_road_network(
    area: AreaConfig, *, cache_dir: Path = DEFAULT_CACHE_DIR,
) -> RoadData:
    """Прочитать drive-граф и отношения из файлов проекта без сети."""

    with _LOAD_LOCK:
        return _load_road_network(area, cache_dir=cache_dir)
