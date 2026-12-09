"""Числа и оси четырёх графиков сверяются с ручными поколениями."""

import pytest

from algorithm.genetic.evolution import GenerationSnapshot, OperationStats
from algorithm.models import Individual, Route, RouteMetrics
from visualization import charts
from visualization.charts import (
    build_convergence_chart, build_diversity_chart, build_operations_chart,
    build_quality_chart, cost_statistics, diversity_percentage, quality_from_cost,
)


def person(cost: float, *edges) -> Individual:
    return Individual(Route(tuple(edges)), cost, RouteMetrics(100, 10, 0))


def snapshot(generation: int, population: tuple[Individual, ...],
             stats: OperationStats | None = None) -> GenerationSnapshot:
    if stats is None:
        stats = OperationStats(0, 0, len(population), 0)
    return GenerationSnapshot(population, 0, stats, (), generation)


def test_cost_statistics() -> None:
    history = (
        snapshot(0, (person(1), person(2), person(3))),
        snapshot(1, (person(1), person(1), person(4), person(10))),
    )
    stats = cost_statistics(history)
    assert (stats[0].best, stats[0].mean) == (1, 2)
    assert (stats[1].best, stats[1].mean) == (1, 4)
    assert quality_from_cost(stats[0].mean) == pytest.approx(1 / 3)
    assert quality_from_cost(stats[1].mean) == pytest.approx(1 / 5)
    convergence = build_convergence_chart(history)
    quality = build_quality_chart(history)
    assert convergence.startswith(b"\x89PNG\r\n\x1a\n")
    assert quality.startswith(b"\x89PNG\r\n\x1a\n")


def test_quality_chart_shows_only_inverted_mean(monkeypatch: pytest.MonkeyPatch) -> None:
    history = (snapshot(0, (person(1), person(3))),
               snapshot(1, (person(1), person(9))))
    original_figure = charts._figure
    axes = []

    def capture_figure(label: str):
        figure, axis = original_figure(label)
        axes.append(axis)
        return figure, axis

    monkeypatch.setattr(charts, "_figure", capture_figure)
    build_quality_chart(history)
    axis = axes[0]
    assert axis.get_ylabel() == "Качество Q (0–1)"
    assert len(axis.lines) == 1
    assert list(axis.lines[0].get_ydata()) == pytest.approx((1 / 3, 1 / 6))
    assert axis.get_ylim() == (0, 1)


def test_ineligible_never_appears_as_best_chart_value() -> None:
    invalid = Individual(Route(()), 0.1, RouteMetrics(100, 10, 0), eligible=False)
    valid = person(2.0)
    stats = cost_statistics((snapshot(0, (invalid, valid)), snapshot(1, (invalid,))))
    assert (stats[0].best, stats[0].mean) == (2.0, 1.05)
    assert stats[1].best is None
    assert build_convergence_chart((snapshot(0, (invalid, valid)),
                                    snapshot(1, (invalid,)))).startswith(b"\x89PNG")


def test_diversity_definition() -> None:
    a, b, c = (1, 2, 0), (2, 3, 0), (3, 4, 0)
    identical = (person(1, a, b), person(2, a, b))
    disjoint = (person(1, a), person(2, c))
    partial = (person(1, a, b), person(2, b, c))
    assert diversity_percentage(identical) == 0
    assert diversity_percentage(disjoint) == 100
    assert diversity_percentage(partial) == pytest.approx(100 * 2 / 3)
    assert diversity_percentage((person(1, a),)) == 0
    assert diversity_percentage((person(1), person(2))) == 0
    chart = build_diversity_chart((snapshot(0, identical), snapshot(1, partial)))
    assert chart.startswith(b"\x89PNG")


def test_operator_counts() -> None:
    stats = OperationStats(2, 3, 2, 7)
    chart = build_operations_chart((snapshot(3, (person(1), person(2)), stats),))
    assert chart.startswith(b"\x89PNG")
    assert (stats.crossover_changes, stats.mutation_changes, stats.rejected_candidates) == (2, 3, 7)


def test_empty_history() -> None:
    assert cost_statistics(()) == ()
