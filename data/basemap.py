"""Построение локальной подложки SVG из исходных объектов OSM."""

from html import escape
from math import asinh, atan2, degrees, radians, tan

from config import AreaConfig


def _mercator_y(lat: float) -> float:
    return asinh(tan(radians(max(-85.0, min(85.0, lat)))))


def render_basemap(
    area: AreaConfig,
    nodes: dict[int, tuple[float, float]],
    ways: dict[int, tuple[tuple[int, ...], dict[str, str]]],
) -> str:
    """Нарисовать дороги, здания, воду, парки и названия улиц без сетевых тайлов."""
    width = 2400
    north_y, south_y = _mercator_y(area.north), _mercator_y(area.south)
    height = round(width * (north_y - south_y) / radians(area.east - area.west))

    def point(node_id: int) -> tuple[float, float] | None:
        coords = nodes.get(node_id)
        if coords is None:
            return None
        lon, lat = coords
        return ((lon - area.west) / (area.east - area.west) * width,
                (north_y - _mercator_y(lat)) / (north_y - south_y) * height)

    def path(points: list[tuple[float, float]]) -> str:
        return "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in points)

    fills: list[str] = []
    minor: list[str] = []
    major: list[str] = []
    rails: list[str] = []
    labels: list[str] = []
    named: set[str] = set()
    for node_ids, tags in ways.values():
        points = [point(node_id) for node_id in node_ids]
        if len(points) < 2 or any(p is None for p in points):
            continue
        points = [p for p in points if p is not None]
        geometry = path(points)
        closed = len(points) > 3 and node_ids[0] == node_ids[-1]
        if closed:
            fill = None
            if tags.get("natural") == "water" or tags.get("waterway") == "riverbank":
                fill = "#bfdce8"
            elif tags.get("leisure") in {"park", "garden", "pitch"} or tags.get("landuse") in {"forest", "grass", "meadow", "recreation_ground", "cemetery"}:
                fill = "#cfe4c3"
            elif "building" in tags:
                fill = "#e4ddd2"
            if fill:
                fills.append(f'<path d="{geometry} Z" fill="{fill}" stroke="none"/>')
        if tags.get("railway") in {"rail", "tram"}:
            rails.append(f'<path d="{geometry}" fill="none" stroke="#9b9491" stroke-width="2" stroke-dasharray="5 4"/>')
        road_class = tags.get("highway")
        if not road_class:
            continue
        if road_class in {"primary", "trunk", "motorway", "primary_link", "trunk_link"}:
            size, color, target = 11, "#fff6dc", major
        elif road_class in {"secondary", "tertiary", "secondary_link", "tertiary_link"}:
            size, color, target = 8, "#fffdf4", major
        elif road_class in {"residential", "living_street", "unclassified", "service"}:
            size, color, target = 5, "#ffffff", minor
        else:
            size, color, target = 2, "#f9f9f5", minor
        target.append(f'<path d="{geometry}" fill="none" stroke="#bfc6c3" stroke-width="{size + 2}" stroke-linecap="round" stroke-linejoin="round"/>')
        target.append(f'<path d="{geometry}" fill="none" stroke="{color}" stroke-width="{size}" stroke-linecap="round" stroke-linejoin="round"/>')
        name = tags.get("name")
        if name and name not in named and road_class not in {"footway", "path", "steps"}:
            segments = [(points[i], points[i + 1]) for i in range(len(points) - 1)]
            segment = max(segments, key=lambda pair: (pair[1][0] - pair[0][0]) ** 2 + (pair[1][1] - pair[0][1]) ** 2)
            (x1, y1), (x2, y2) = segment
            if (x2 - x1) ** 2 + (y2 - y1) ** 2 >= 65 ** 2 and len(named) < 180:
                angle = degrees(atan2(y2 - y1, x2 - x1))
                if angle > 90 or angle < -90:
                    angle += 180
                x, y = (x1 + x2) / 2, (y1 + y2) / 2
                labels.append(f'<text x="{x:.1f}" y="{y:.1f}" transform="rotate({angle:.1f} {x:.1f} {y:.1f})" '
                              f'text-anchor="middle" font-size="15" fill="#49575b" '
                              f'stroke="#ffffff" stroke-width="3" paint-order="stroke">{escape(name)}</text>')
                named.add(name)
    body = "".join(fills + rails + minor + major + labels)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<rect width="100%" height="100%" fill="#f2f4ee"/>{body}</svg>')
