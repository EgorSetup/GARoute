"""Четыре статичных PNG-графика из сохранённой истории поколений."""

from base64 import b64encode
from dataclasses import dataclass
from io import BytesIO
from statistics import fmean, median
from typing import Callable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nicegui import ui

from algorithm.genetic.evolution import GenerationSnapshot
from algorithm.models import Individual


CHART_TITLES = (
    "Сходимость стоимости J",
    "Разнообразие популяции, %",
    "Распределение качества J",
    "История операций",
)


@dataclass(frozen=True, slots=True)
class CostStatistics:
    generation: int
    best: float | None
    mean: float
    median: float
    worst: float


def cost_statistics(history: Sequence[GenerationSnapshot]) -> tuple[CostStatistics, ...]:
    """Min/mean/median/max J полной сохранённой популяции."""
    return tuple(CostStatistics(
        snapshot.generation,
        min((person.j for person in snapshot.population if person.eligible), default=None),
        fmean(person.j for person in snapshot.population),
        median(person.j for person in snapshot.population),
        max(person.j for person in snapshot.population),
    ) for snapshot in history)


def diversity_percentage(population: Sequence[Individual]) -> float:
    """Среднее попарное расстояние Жаккара направленных EdgeId в процентах."""
    count = len(population)
    if count < 2:
        return 0.0
    edges = tuple(set(person.route.edges) for person in population)
    distance_sum = 0.0
    for first in range(count):
        for second in range(first + 1, count):
            union = edges[first] | edges[second]
            if union:
                distance_sum += 1 - len(edges[first] & edges[second]) / len(union)
    return 100 * distance_sum * 2 / (count * (count - 1))


def _figure(y_label: str):
    fig, axis = plt.subplots(figsize=(7, 2.7), dpi=110)
    fig.patch.set_facecolor("#ffffff")
    axis.set_facecolor("#ffffff")
    axis.set_xlabel("Поколение")
    axis.set_ylabel(y_label)
    axis.grid(alpha=0.2)
    return fig, axis


def _png(fig) -> bytes:
    buffer = BytesIO()
    fig.tight_layout()
    try:
        fig.savefig(buffer, format="png")
        return buffer.getvalue()
    finally:
        plt.close(fig)


def build_convergence_chart(history: Sequence[GenerationSnapshot]) -> bytes:
    fig, axis = _figure("J, безразмерная стоимость")
    stats = cost_statistics(history)
    x = [item.generation for item in stats]
    axis.plot(x, [item.best if item.best is not None else float("nan") for item in stats],
              "o-", label="Лучшая J")
    axis.plot(x, [item.mean for item in stats], "o-", label="Средняя J")
    axis.legend(fontsize=8)
    return _png(fig)


def build_diversity_chart(history: Sequence[GenerationSnapshot]) -> bytes:
    fig, axis = _figure("Расстояние Жаккара, %")
    axis.plot([item.generation for item in history],
              [diversity_percentage(item.population) for item in history], "o-")
    axis.set_ylim(0, 100)
    return _png(fig)


def build_quality_chart(history: Sequence[GenerationSnapshot]) -> bytes:
    fig, axis = _figure("J, безразмерная стоимость")
    stats = cost_statistics(history)
    x = [item.generation for item in stats]
    for name, values in (
        ("Лучшая J", [item.best if item.best is not None else float("nan") for item in stats]),
        ("Медианная J", [item.median for item in stats]),
        ("Худшая J", [item.worst for item in stats]),
    ):
        axis.plot(x, values, "o-", label=name)
    axis.legend(fontsize=8)
    return _png(fig)


def build_operations_chart(history: Sequence[GenerationSnapshot]) -> bytes:
    fig, axis = _figure("Число событий")
    positions = list(range(len(history)))
    series = (
        ("Успешные скрещивания", [item.stats.crossover_changes for item in history]),
        ("Успешные мутации", [item.stats.mutation_changes for item in history]),
        ("Отбраковки", [item.stats.rejected_candidates for item in history]),
    )
    for offset, (name, values) in zip((-0.25, 0, 0.25), series):
        axis.bar([position + offset for position in positions], values, width=0.24, label=name)
    axis.set_xticks(positions, [str(item.generation) for item in history])
    axis.legend(fontsize=7)
    return _png(fig)


BUILDERS = (build_convergence_chart, build_diversity_chart,
            build_quality_chart, build_operations_chart)


def render_charts(history_supplier: Callable[[], Sequence[GenerationSnapshot]]) -> Callable[[], None]:
    """Вставить четыре PNG подряд; перерисовывать только при смене истории."""
    containers = []
    displayed_key: list[tuple[int, int, int] | None] = [None]
    with ui.column().classes("w-full chart-list"):
        for title in CHART_TITLES:
            with ui.card().classes("w-full chart-placeholder"):
                ui.label(title).classes("panel-heading")
                containers.append(ui.column().classes("w-full"))

    def refresh() -> None:
        source = history_supplier()
        key = (id(source), len(source), id(source[-1]) if source else 0)
        if displayed_key[0] == key:
            return
        displayed_key[0] = key
        history = tuple(source)
        for index, container in enumerate(containers):
            container.clear()
            with container:
                if history:
                    png = BUILDERS[index](history)
                    uri = "data:image/png;base64," + b64encode(png).decode("ascii")
                    ui.image(uri).classes("w-full")

    refresh()
    return refresh
