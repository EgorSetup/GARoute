"""Карта Leaflet и проверяемые режимы её событий."""

import asyncio
import json
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from random import Random
from typing import Sequence

import networkx as nx
from pyproj import Geod

from nicegui import ui
from nicegui.elements.leaflet.leaflet import Leaflet

from algorithm.genetic.initialization import (
    PopulationResult, generate_initial_population, production_weight_strategy,
)
from algorithm.evaluation.penalties import (
    PenaltyPolicy, calculate_complexity, calculate_penalties, extract_penalty_events,
)
from algorithm.evaluation.fitness import (
    TimeModel, calculate_length, calculate_travel_time, compute_easy_references,
)
from algorithm.evaluation.normalization import compute_scales
from algorithm.models import Route, RouteContext, RouteMetrics
from config import GAROUTE_BBOX, GAROUTE_URBAN_CONTEXT
from data.osm_loader import OSMLoadError, load_road_network
from data.restrictions import apply_access_to_graph, build_forbidden_turns
from data.road_graph import NormalizedRoadData, build_road_data
from data.traffic import assign_edge_levels, build_visual_segments, modeled_default_levels
from interface.controls import (
    UIState, request_condition_change,
    propose_traffic_edit, reset_traffic, select_endpoint,
)
from errors import mark_page_error, osm_error, recover, run_worker, russian_error
from interface.run_state import SavedRun
from algorithm.genetic.evolution import GenerationSnapshot
from visualization.history_view import generation_layers


MAP_MODES = ("view", "A", "B", "traffic")
TRAFFIC_COLORS = (
    "#39a94b", "#72b94a", "#a5c64c", "#d6cc38", "#e5af30",
    "#e68c2e", "#e46428", "#d94127", "#bd332a", "#95262b", "#252a36",
)


def set_map_mode(state: UIState, mode: str) -> bool:
    """Включить ровно один режим карты."""

    if mode not in MAP_MODES:
        return False
    state.map_mode = mode
    if state.refresh_map_controls is not None:
        state.refresh_map_controls()
    return True


@dataclass(slots=True)
class MapHandle:
    """Элемент карты."""

    element: Leaflet


def snap_to_node(coords: tuple[float, float], graph: nx.MultiDiGraph, endpoint: str) -> object | None:
    """Найти ближайшую доступную вершину к клику Leaflet (lat, lon)."""

    lat, lon = coords
    if endpoint not in ("A", "B") or not all(isfinite(value) for value in coords):
        return None
    geod = Geod(ellps="WGS84")
    best: tuple[float, object] | None = None
    for node, attrs in graph.nodes(data=True):
        edges = graph.out_edges(node, keys=True) if endpoint == "A" else graph.in_edges(node, keys=True)
        if not any(graph[u][v][key].get("car_access") is True for u, v, key in edges):
            continue
        distance = geod.inv(lon, lat, float(attrs["x"]), float(attrs["y"]))[2]
        if best is None or distance < best[0]:
            best = (distance, node)
    return None if best is None else best[1]


@lru_cache(maxsize=2)
def _prepare_roads(segment_length: float):
    """Подготовить геометрию и запреты в рабочем потоке вне UI."""

    raw = load_road_network()
    def prepare():
        normalized = build_road_data(raw, urban_context=GAROUTE_URBAN_CONTEXT)
        graph = apply_access_to_graph(normalized)
        turn_rules = build_forbidden_turns(normalized.raw_relations, normalized)
        segments = build_visual_segments(normalized, segment_length)
        defaults = modeled_default_levels(segments, normalized)
        levels = assign_edge_levels(segments, defaults)
        return normalized, graph, turn_rules, segments, defaults, levels

    (normalized, graph, turn_rules,
     segments, defaults, levels) = recover(
        prepare, (ValueError,),
        lambda error: osm_error(error, "format", russian_error("road_data_failed")),
    )
    return raw, normalized, graph, turn_rules, segments, defaults, levels


def _road_geojson(roads: NormalizedRoadData, graph: nx.MultiDiGraph, accessible: bool) -> dict:
    """Собрать один слой Leaflet из всех рёбер нужного статуса."""

    features = [
        {"type": "Feature", "geometry": {"type": "LineString", "coordinates": edge.geometry_lonlat}}
        for edge_id, edge in roads.edges.items()
        if (graph[edge_id[0]][edge_id[1]][edge_id[2]]["car_access"] is True) == accessible
    ]
    return {"type": "FeatureCollection", "features": features}


def route_geometry(route: Route, roads: NormalizedRoadData) -> list[list[float]]:
    """Собрать полилинию особи по исходной направленной геометрии рёбер."""

    coordinates: list[list[float]] = []
    for edge_id in route.edges:
        edge = roads.edges[edge_id]
        points = [[lon, lat] for lon, lat in edge.geometry_lonlat]
        coordinates.extend(points if not coordinates else points[1:])
    return coordinates


def render_population(map_element: Leaflet, population: Sequence[Route],
                      roads: NormalizedRoadData, existing_layers: Sequence[object] = ()) -> list[object]:
    """Заменить, а не накопить, линии P0 по направленным геометриям."""

    for layer in existing_layers:
        map_element.remove_layer(layer)
    palette = ("#d35c23", "#8b5bb1", "#c54875", "#499f5a", "#d1a02c")
    layers: list[object] = []
    for index, route in enumerate(population):
        feature = {"type": "Feature", "geometry": {
            "type": "LineString", "coordinates": route_geometry(route, roads),
        }}
        layer = map_element.generic_layer(name="geoJSON", args=[feature, {
            "style": {"color": palette[index % len(palette)], "weight": 5,
                      "opacity": 0.75, "interactive": False},
        }])
        layers.append(layer)
    return layers


def clear_run_layers(map_element: Leaflet, layers: list[object]) -> None:
    """Удалить предыдущий кадр до показа следующего."""

    for layer in layers:
        map_element.remove_layer(layer)
    layers.clear()


def render_frame(map_element: Leaflet, snapshot: GenerationSnapshot,
                 previous: GenerationSnapshot | None, roads: NormalizedRoadData,
                 existing_layers: list[object]) -> list[object]:
    """Показать фактические маршруты кадра и их сохранённое происхождение."""

    clear_run_layers(map_element, existing_layers)
    for styled in generation_layers(snapshot, previous):
        feature = {"type": "Feature", "geometry": {
            "type": "LineString", "coordinates": route_geometry(styled.route, roads),
        }}
        options = {"color": styled.color, "weight": styled.weight,
                   "opacity": styled.opacity, "interactive": False}
        if styled.dashed:
            options["dashArray"] = "6 5"
        existing_layers.append(map_element.generic_layer(
            name="geoJSON", args=[feature, {"style": options}],
        ))
    return existing_layers


def create_map(state: UIState) -> MapHandle:
    """Показать область, реальные дороги и привязанные к графу точки A/B."""

    with ui.element("div").classes("map-stage"):
        west, south, east, north = GAROUTE_BBOX
        center = ((north + south) / 2, (east + west) / 2)
        map_element = ui.leaflet(center=center, zoom=13).classes("map-canvas")
        tile_layer = map_element.layers[0]
        tile_layer.url_template = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
        tile_layer.options["attribution"] = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
        markers: dict[str, object] = {}
        graph_layers: list[object] = []
        population_layers: list[object] = []
        playback_layers: list[object] = []
        run_layers: list[object] = []
        traffic_layers: list[object] = []

        def set_error(failed: bool) -> None:
            mark_page_error(state, failed)

        def set_route_visibility(layers: list[object]) -> None:
            for layer in layers:
                opacity = layer.args[1]["style"]["opacity"] if state.layer_visibility["routes"] else 0
                layer.run_method("setStyle", {"opacity": opacity})

        def refresh_layers() -> None:
            tile_layer.run_method("setOpacity", 1 if state.layer_visibility["map"] else 0)
            for layer in graph_layers:
                layer.run_method("setStyle", {"opacity": 1 if state.layer_visibility["graph"] else 0})
            for layer in traffic_layers:
                layer.run_method("setStyle", {
                    "opacity": 0.75 if state.layer_visibility["traffic"] else 0,
                })
            for layers in (population_layers, playback_layers, run_layers):
                set_route_visibility(layers)

        state.refresh_layers = refresh_layers

        def refresh_traffic() -> None:
            if traffic_layers:
                levels = json.dumps(state.segment_levels)
                colors = json.dumps(TRAFFIC_COLORS)
                traffic_layers[0].run_method(
                    ":eachLayer",
                    "function(layer){const levels=" + levels + ";const colors=" + colors + ";"
                    "const id=layer.feature.properties.segment_id;"
                    "layer.setStyle({color:colors[(levels[id]||1)-1]});}",
                )
            if state.refresh_traffic_controls is not None:
                state.refresh_traffic_controls()

        state.refresh_traffic = refresh_traffic

        def refresh_run_overlays() -> None:
            clear_run_layers(map_element, run_layers)
            if state.normalized_roads is None or state.displayed_run_id is None:
                return
            for record in state.saved_runs:
                if (not isinstance(record, SavedRun) or record.run_id != state.displayed_run_id
                        or record.outcome.best is None):
                    continue
                feature = {"type": "Feature", "geometry": {
                    "type": "LineString",
                    "coordinates": route_geometry(record.outcome.best.route, state.normalized_roads),
                }}
                run_layers.append(map_element.generic_layer(
                    name="geoJSON", args=[feature, {"style": {
                        "color": "#ffd21f", "weight": 8, "opacity": 1,
                        "interactive": False,
                    }}],
                ))
            set_route_visibility(run_layers)

        state.refresh_run_overlays = refresh_run_overlays

        def show_saved_best(record: SavedRun) -> None:
            # Clear every category of route overlay before drawing the saved
            # run's actual global best, independently of the playback frame.
            clear_run_layers(map_element, population_layers)
            clear_run_layers(map_element, playback_layers)
            clear_run_layers(map_element, run_layers)
            state.displayed_run_id = record.run_id
            if record.outcome.best is None or state.normalized_roads is None:
                return
            feature = {"type": "Feature", "geometry": {
                "type": "LineString",
                "coordinates": route_geometry(record.outcome.best.route, state.normalized_roads),
            }}
            run_layers.append(map_element.generic_layer(
                name="geoJSON", args=[feature, {"style": {
                    "color": "#ffd21f", "weight": 8, "opacity": 1,
                    "interactive": False,
                }}],
            ))
            set_route_visibility(run_layers)

        state.show_saved_best = show_saved_best

        def restore_population_view() -> None:
            state.displayed_run_id = None
            clear_run_layers(map_element, playback_layers)
            refresh_run_overlays()
            clear_run_layers(map_element, population_layers)
            population = state.base_population or state.initial_population
            if isinstance(population, PopulationResult) and state.normalized_roads is not None:
                population_layers.extend(render_population(
                    map_element, population.population, state.normalized_roads,
                ))
                set_route_visibility(population_layers)

        state.restore_population_view = restore_population_view

        def show_generation_frame(snapshot: GenerationSnapshot | None,
                                  previous: GenerationSnapshot | None = None) -> None:
            if snapshot is None or state.normalized_roads is None:
                clear_run_layers(map_element, playback_layers)
                return
            for layer in population_layers:
                map_element.remove_layer(layer)
            population_layers.clear()
            render_frame(map_element, snapshot, previous, state.normalized_roads, playback_layers)
            set_route_visibility(playback_layers)

        state.show_generation_frame = show_generation_frame

        def clear_population() -> None:
            for layer in population_layers:
                map_element.remove_layer(layer)
            population_layers.clear()
            state.initial_population = None
            state.initial_population_preset = None
            state.initial_scales = None
            state.initial_scale_error = None
            state.easy_references = None
            state.easy_reference_error = None
            if state.refresh_normalization is not None:
                state.refresh_normalization()
            if state.refresh_easy is not None:
                state.refresh_easy()
            if state.refresh_run is not None:
                state.refresh_run()

        state.clear_population_layers = clear_population

        def submit_traffic(proposal) -> None:
            result = request_condition_change(state, proposal)
            if result.errors:
                set_error(True)
            else:
                set_error(False)
                if state.endpoint_a is not None and state.endpoint_b is not None:
                    ui.timer(0, show_initial_population, once=True)

        def request_reset() -> None:
            if state.segment_levels != state.base_segment_levels:
                submit_traffic(reset_traffic(state))

        state.request_traffic_reset = request_reset

        def on_traffic_segment(e) -> None:
            if state.map_mode != "traffic":
                return
            segment_id = e.args.get("segment_id")
            action = e.args.get("action")
            if action not in ("increase", "decrease"):
                return
            delta = 1 if action == "increase" else -1
            submit_traffic(propose_traffic_edit(state, segment_id, delta))

        ui.on("garoute-traffic-segment", on_traffic_segment)

        def refresh_marker(endpoint: str) -> None:
            node = state.endpoint_a if endpoint == "A" else state.endpoint_b
            if node is None or state.routing_graph is None:
                return
            attrs = state.routing_graph.nodes[node]
            lat, lon = float(attrs["y"]), float(attrs["x"])
            marker = markers.get(endpoint)
            if marker is None:
                markers[endpoint] = map_element.marker(latlng=(lat, lon), options={"title": endpoint})
            else:
                marker.move(lat, lon)
            if state.refresh_map_controls is not None:
                state.refresh_map_controls()

        state.refresh_markers = lambda: (refresh_marker("A"), refresh_marker("B"))

        if not state.graph_loaded:
            async def load_area() -> None:
                if state.active_run_id is not None or state.graph_loaded or state.graph_loading:
                    return
                state.graph_loading = True
                state.graph_load_failed = False
                state.ui_error = False
                if state.refresh_run is not None:
                    state.refresh_run()
                if state.refresh_map_controls is not None:
                    state.refresh_map_controls()
                def load_failed(_: Exception) -> None:
                    state.graph_loading = False
                    state.graph_load_failed = True
                    if state.refresh_run is not None:
                        state.refresh_run()
                    if state.refresh_map_controls is not None:
                        state.refresh_map_controls()
                prepared = await run_worker(
                    _prepare_roads, state.config.ga.segment_length_m,
                    recover_with=load_failed, expected=(OSMLoadError,),
                )
                if prepared is None:
                    return
                (road_data, normalized, graph, turn_rules,
                 segments, defaults, levels) = prepared
                state.road_data = road_data
                state.normalized_roads = normalized
                state.routing_graph = graph
                state.turn_rules = turn_rules
                state.traffic_segments = segments
                state.base_segment_levels = dict(defaults)
                state.segment_levels = dict(defaults)
                state.traffic_levels = levels
                state.graph_version += 1
                state.graph_loaded = True
                state.graph_loading = False
                state.graph_load_failed = False
                if state.refresh_run is not None:
                    state.refresh_run()
                for accessible in (True, False):
                    layer = _road_geojson(normalized, graph, accessible)
                    if layer["features"]:
                        graph_layers.append(map_element.generic_layer(name="geoJSON", args=[layer, {
                            "style": {"color": "#111111", "weight": 1,
                                      "opacity": 1 if state.layer_visibility["graph"] else 0,
                                      "interactive": False},
                        }]))
                features = [{"type": "Feature", "properties": {"segment_id": visual.segment_id},
                             "geometry": {"type": "LineString", "coordinates": visual.geometry_lonlat}}
                            for visual in segments.segments]
                if features:
                    layer = map_element.generic_layer(name="geoJSON", args=[
                        {"type": "FeatureCollection", "features": features},
                        {"style": {"color": TRAFFIC_COLORS[0], "weight": 2, "opacity": 0.75}},
                    ])
                    traffic_layers.append(layer)
                    layer.run_method(
                        ":eachLayer",
                        "function(segment){for(const [event,action] of "
                        "[['click','increase'],['contextmenu','decrease']]){"
                        "segment.on(event,function(){emitEvent('garoute-traffic-segment',"
                        "{segment_id:segment.feature.properties.segment_id,action:action});});}}",
                    )
                    map_element.run_map_method(
                        ":on", "'zoomend'",
                        "function(){const id=" + json.dumps(layer.id) + ";"
                        "const width=Math.max(0.8,Math.min(3,this.getZoom()-11));"
                        "this.eachLayer(function(candidate){if(candidate.id===id)"
                        "candidate.setStyle({weight:width});});}",
                    )
                    refresh_traffic()
                refresh_layers()
                if state.refresh_map_controls is not None:
                    state.refresh_map_controls()
                if state.refresh_runs is not None:
                    state.refresh_runs()

            state.load_roads = load_area
            ui.timer(0.1, load_area, once=True)

            async def show_initial_population() -> None:
                if state.active_run_id is not None or state.initial_population_running:
                    return
                if (state.routing_graph is None or state.normalized_roads is None
                        or state.endpoint_a is None or state.endpoint_b is None):
                    return
                state.initial_population_running = True
                state.ui_error = False
                if state.refresh_map_controls is not None:
                    state.refresh_map_controls()
                if state.refresh_run is not None:
                    state.refresh_run()

                def finish() -> None:
                    state.initial_population_running = False
                    if state.refresh_map_controls is not None:
                        state.refresh_map_controls()
                    if state.refresh_run is not None:
                        state.refresh_run()

                graph = state.routing_graph
                roads = state.normalized_roads
                start, end = state.endpoint_a, state.endpoint_b
                app_config = state.config
                config = app_config.ga
                context = RouteContext(graph, start, end, state.turn_rules)
                time_model = TimeModel(roads.edges, dict(state.traffic_levels))
                base = state.base_population
                if (not isinstance(base, PopulationResult)
                        or len(base.population) != config.population_size):
                    base = await run_worker(
                        generate_initial_population, context, config, Random(),
                        production_weight_strategy(config.random_weight_strength),
                        recover_with=lambda _: None, expected=(ValueError, OverflowError),
                    )
                    if base is None:
                        set_error(True)
                        finish()
                        return
                    if len(base.population) != config.population_size:
                        set_error(True)
                        finish()
                        return
                    if (state.endpoint_a, state.endpoint_b, state.config) != (start, end, app_config):
                        finish()
                        return
                    state.base_population = base
                result = base
                if (state.endpoint_a, state.endpoint_b, state.config) != (start, end, app_config):
                    finish()
                    return
                scales = None
                scale_error = None
                easy_refs = None
                easy_error = None
                if (len(result.population) == config.population_size
                        and app_config.fitness.penalties is not None):
                    def evaluate_p0():
                        policy = PenaltyPolicy(roads.edges)
                        references = recover(
                            lambda: compute_easy_references(context, time_model),
                            (ValueError, KeyError, OverflowError), lambda _: None,
                        )
                        reference_error = None if references is not None else "Не удалось вычислить эталон длины и времени"

                        def evaluate_metrics():
                            metrics = tuple(RouteMetrics(
                                calculate_length(route, context, time_model),
                                calculate_travel_time(route, context, time_model),
                                calculate_complexity(calculate_penalties(
                                    extract_penalty_events(route, context, policy),
                                    app_config.fitness.penalties,
                                )),
                            ) for route in result.population)
                            return compute_scales(metrics)

                        scales = recover(
                            evaluate_metrics, (ValueError, KeyError, OverflowError), lambda _: None,
                        )
                        scale_error = None if scales is not None else "Не удалось вычислить автоэталоны"
                        return scales, scale_error, references, reference_error
                    scales, scale_error, easy_refs, easy_error = await asyncio.to_thread(evaluate_p0)
                if (state.endpoint_a, state.endpoint_b, state.config) != (start, end, app_config):
                    finish()
                    return
                clear_population()
                state.initial_population = result
                state.base_scales = scales
                state.initial_population_preset = None
                state.initial_scales = scales
                state.initial_scale_error = scale_error
                state.easy_references = easy_refs
                state.easy_reference_error = easy_error
                complete = len(result.population) == config.population_size
                if complete:
                    population_layers.extend(render_population(map_element, result.population, roads))
                    set_route_visibility(population_layers)
                if not complete or scale_error is not None or easy_error is not None:
                    set_error(True)
                if state.refresh_normalization is not None:
                    state.refresh_normalization()
                if state.refresh_easy is not None:
                    state.refresh_easy()
                if state.refresh_run is not None:
                    state.refresh_run()
                finish()

            state.create_p0 = show_initial_population

        async def on_real_map(e) -> None:
            if not state.graph_loaded or state.routing_graph is None or state.map_mode not in ("A", "B"):
                return
            position = e.args.get("latlng")
            if not position:
                return
            coords = (float(position["lat"]), float(position["lng"]))
            if not (south <= coords[0] <= north and west <= coords[1] <= east):
                set_error(True)
                return
            endpoint = state.map_mode
            node = snap_to_node(coords, state.routing_graph, endpoint)
            if node is None:
                set_error(True)
                return
            proposal = select_endpoint(state, endpoint, node)
            result = request_condition_change(state, proposal)
            if result.errors:
                set_error(True)
            else:
                set_error(False)
                refresh_marker(endpoint)
                set_map_mode(state, "view")
                if state.endpoint_a is not None and state.endpoint_b is not None:
                    await show_initial_population()

        map_element.on("map-click", on_real_map)

    return MapHandle(element=map_element)
