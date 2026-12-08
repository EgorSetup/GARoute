"""Статичные слои выбранного сохранённого поколения."""

from dataclasses import dataclass

from algorithm.genetic.evolution import GenerationSnapshot
from algorithm.models import Route


ORIGIN_COLORS = {
    "initial": "#3c7892",
    "elite": "#25834e",
    "crossover": "#2563b9",
    "mutation": "#8b43b5",
    "copy": "#67849a",
    "unknown": "#67849a",
    "retired": "#99a4ad",
    "best": "#d6a422",
}


@dataclass(frozen=True, slots=True)
class StyledRoute:
    route: Route
    origin: str
    color: str
    weight: int
    opacity: float
    dashed: bool = False


def generation_layers(snapshot: GenerationSnapshot,
                      previous: GenerationSnapshot | None = None) -> tuple[StyledRoute, ...]:
    """Показать только реально принятые и выбывшие маршруты выбранного шага."""
    sources = {
        event.child_index: event.origin or "unknown"
        for event in snapshot.events
        if event.accepted is True and event.child_index is not None
    }
    layers: list[StyledRoute] = []
    if previous is not None:
        for event in snapshot.events:
            if (event.kind == "retired" and event.parents
                    and 0 <= event.parents[0] < len(previous.population)):
                route = previous.population[event.parents[0]].route
                layers.append(StyledRoute(route, "retired", ORIGIN_COLORS["retired"], 3, 0.45, True))
    for index, person in enumerate(snapshot.population):
        if index == snapshot.best_index:
            continue
        origin = sources.get(index, "unknown")
        layers.append(StyledRoute(person.route, origin, ORIGIN_COLORS.get(origin, ORIGIN_COLORS["unknown"]), 5, 0.65))
    best = snapshot.population[snapshot.best_index]
    origin = sources.get(snapshot.best_index, "unknown")
    layers.append(StyledRoute(best.route, origin,
                              ORIGIN_COLORS.get(origin, ORIGIN_COLORS["unknown"]), 10, 0.85))
    if best.eligible:
        layers.append(StyledRoute(best.route, "best", ORIGIN_COLORS["best"], 5, 1.0))
    return tuple(layers)
