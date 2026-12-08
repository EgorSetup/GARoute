"""Смена поколения и конечный запуск со снимком условий и полной историей."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from math import isfinite
from random import Random
from typing import Callable, Mapping, Sequence

from algorithm.evaluation.fitness import (
    TimeModel, calculate_length, calculate_travel_time, check_easy_constraints,
    all_required_speeds_known, compute_easy_references, evaluate_cost, resolve_preset,
)
from algorithm.evaluation.normalization import NormalizationScales, compute_scales, validate_manual_scales
from algorithm.evaluation.penalties import (
    PenaltyPolicy, calculate_penalties, extract_penalty_events,
)
from algorithm.genetic.crossover import crossover
from algorithm.genetic.initialization import production_weight_strategy, route_signature
from algorithm.genetic.mutation import MutationPolicy, mutate
from algorithm.genetic.selection import ranking_key, tournament_select
from algorithm.genetic.validation import validate_route
from algorithm.models import (
    AppConfig, EasyLimits, EdgeId, EligibilityReport, GAConfig, GenerationEvent,
    Individual, RoadEdge, Route, RouteContext, RouteMetrics,
)
from config import validate_config
from errors import recover


@dataclass(frozen=True, slots=True)
class GenerationContext:
    """Условия оценки и перехода к следующему поколению."""

    routes: RouteContext
    config: GAConfig
    mutation_policy: MutationPolicy
    eligible: Callable[[RouteMetrics], EligibilityReport] | None = None


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Новое поколение и события его построения."""

    population: tuple[Individual, ...]
    events: tuple[GenerationEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class OperationStats:
    """Данные для графика операций и проверки полного поколения."""

    crossover_changes: int
    mutation_changes: int
    accepted: int
    rejected_candidates: int


@dataclass(frozen=True, slots=True)
class GenerationSnapshot:
    """Сохранённая копия популяции и событий поколения."""

    population: tuple[Individual, ...]
    best_index: int
    stats: OperationStats
    events: tuple[GenerationEvent, ...]
    generation: int = 0


@dataclass(frozen=True, slots=True)
class RunInput:
    """Снимок входных данных одного запуска алгоритма."""

    initial_population: tuple[Route, ...]
    config: AppConfig
    routes: RouteContext
    roads: Mapping[EdgeId, RoadEdge]
    traffic_levels: Mapping[EdgeId, int] = field(default_factory=dict)
    auto_scales: NormalizationScales | None = None


@dataclass(frozen=True, slots=True)
class RunResult:
    """Статус запуска, выбранный маршрут и история поколений."""

    status: str
    history: tuple[GenerationSnapshot, ...]
    best: Individual | None
    scales: NormalizationScales | None


def summarize_events(events: Sequence[GenerationEvent]) -> OperationStats:
    """Сосчитать успешные операции и принятых/отклонённых кандидатов."""

    kinds = tuple(events)
    cross = [event for event in kinds if event.kind == "crossover"]
    mutations = [event for event in kinds if event.kind == "mutation"]
    return OperationStats(
        sum(event.changed for event in cross),
        sum(event.changed for event in mutations),
        sum(event.kind == "elite" or event.kind == "admission" and event.accepted is True for event in kinds),
        sum(event.kind == "admission" and event.accepted is False for event in kinds),
    )


def snapshot_generation(
    population: Sequence[Individual], stats: OperationStats,
    events: Sequence[GenerationEvent],
    generation: int = 0,
) -> GenerationSnapshot:
    """Сохранить популяцию и события текущего поколения."""

    if not population:
        raise ValueError("Нельзя сохранить снимок пустой популяции")
    if stats.accepted != len(population):
        raise ValueError("Статистика снимка не соответствует размеру популяции")
    copied: list[Individual] = []
    for person in population:
        metrics = person.metrics
        if metrics is None or any(
            type(value) not in (int, float) or not isfinite(value)
            for value in (person.j, metrics.length_m, metrics.time_s, metrics.complexity)
        ):
            raise ValueError("Для снимка нужны конечные значения J/L/T/C")
        copied.append(Individual(
            Route(tuple(tuple(edge) for edge in person.route.edges)), person.j,
            RouteMetrics(metrics.length_m, metrics.time_s, metrics.complexity),
            person.eligible,
        ))
    copied_events = tuple(GenerationEvent(
        event.kind, tuple(event.parents), event.child_index, event.changed,
        event.accepted, event.origin,
    ) for event in events)
    return GenerationSnapshot(tuple(copied), min(range(len(copied)), key=lambda i: ranking_key(copied[i])),
                              stats, copied_events, generation)


def build_next_generation(
    current: Sequence[Individual],
    run_context: GenerationContext,
    rng: Random,
    evaluate: Callable[[Route], Individual],
) -> GenerationResult:
    """Собрать новое поколение за ограниченное число попыток."""

    config = run_context.config
    routes = run_context.routes
    empty = lambda: GenerationResult(())
    if (
        len(current) != config.population_size
        or type(config.population_size) is not int or config.population_size < 1
        or type(config.elite_count) is not int or not 0 <= config.elite_count <= config.population_size
        or type(config.max_copies) is not int or config.max_copies < 1
        or type(config.attempts_per_slot) is not int or config.attempts_per_slot < 1
        or type(config.tournament_size) is not int or not 1 <= config.tournament_size <= config.population_size
        or config.mutation_method not in ("A", "B")
        or any(type(p) not in (int, float) or not isfinite(p) or not 0 <= p <= 1 for p in (
            config.crossover_probability, config.mutation_probability,
        ))
    ):
        return empty()
    if any(
        not validate_route(individual.route, routes).valid
        or type(individual.j) not in (int, float)
        or not isfinite(individual.j)
        for individual in current
    ):
        return empty()
    if max(Counter(route_signature(individual.route) for individual in current).values()) > config.max_copies:
        return empty()
    elite_pairs = sorted(enumerate(current), key=lambda pair: ranking_key(pair[1]))[:config.elite_count]
    accepted = [individual for _, individual in elite_pairs]
    copies = Counter(route_signature(individual.route) for individual in accepted)
    events = [GenerationEvent("elite", (parent_index,), child_index, accepted=True, origin="elite")
              for child_index, (parent_index, _) in enumerate(elite_pairs)]

    def result(complete: bool = True) -> GenerationResult:
        if not complete:
            return GenerationResult(())
        return GenerationResult(tuple(accepted), tuple(events))

    for _ in range(config.population_size - config.elite_count):
        for _ in range(config.attempts_per_slot):
            first = tournament_select(current, config.tournament_size, rng)
            first_index = next(index for index, person in enumerate(current) if person is first)
            parents = (first_index,)
            candidate = first.route
            crossed_changed = mutation_changed = False
            if rng.random() < config.crossover_probability:
                second = tournament_select(current, config.tournament_size, rng)
                second_index = next(index for index, person in enumerate(current) if person is second)
                parents = (first_index, second_index)
                crossed = crossover(first, second, routes, rng)
                crossed_changed = crossed.changed
                events.append(GenerationEvent("crossover", parents, changed=crossed.changed))
                candidate = crossed.route
            if rng.random() < config.mutation_probability:
                mutation = mutate(
                    config.mutation_method, Individual(candidate, first.j), routes, rng,
                    run_context.mutation_policy,
                )
                mutation_changed = mutation.changed
                events.append(GenerationEvent("mutation", parents, changed=mutation.changed))
                candidate = mutation.route
            report = validate_route(candidate, routes)
            if not report.valid:
                events.append(GenerationEvent("admission", parents, accepted=False))
                continue
            signature = route_signature(candidate)
            if copies[signature] >= config.max_copies:
                events.append(GenerationEvent("admission", parents, accepted=False))
                continue
            evaluated = recover(
                lambda: evaluate(candidate), (ValueError, TypeError, ArithmeticError), lambda _: None,
            )
            if evaluated is None:
                events.append(GenerationEvent("admission", parents, accepted=False))
                continue
            if (
                not isinstance(evaluated, Individual)
                or evaluated.route != candidate
                or type(evaluated.j) not in (int, float)
                or not isfinite(evaluated.j)
            ):
                events.append(GenerationEvent("admission", parents, accepted=False))
                continue
            if run_context.eligible is not None:
                if evaluated.metrics is None:
                    eligibility = EligibilityReport(False)
                else:
                    eligibility = recover(
                        lambda: run_context.eligible(evaluated.metrics),
                        (ValueError, TypeError, ArithmeticError),
                        lambda _: EligibilityReport(False),
                    )
                if not isinstance(eligibility, EligibilityReport):
                    eligibility = EligibilityReport(False)
                evaluated = replace(evaluated, eligible=eligibility.eligible)
            origin = "mutation" if mutation_changed else "crossover" if crossed_changed else "copy"
            events.append(GenerationEvent(
                "admission", parents, len(accepted), changed=crossed_changed or mutation_changed,
                accepted=True, origin=origin,
            ))
            accepted.append(evaluated)
            copies[signature] += 1
            break
        else:
            return result(complete=False)
    elite_indices = {index for index, _ in elite_pairs}
    events.extend(GenerationEvent("retired", (index,), origin="retired")
                  for index in range(len(current)) if index not in elite_indices)
    return result()


def should_stop(history: Sequence[GenerationSnapshot], config: GAConfig) -> bool:
    """Проверить предел поколений и условие остановки по стагнации."""

    if not history:
        return False
    transitions = len(history) - 1
    if transitions >= config.max_generations:
        return True
    if not config.stagnation_enabled:
        return False
    best = ranking_key(history[0].population[history[0].best_index])
    last_improvement = 0
    for index, snapshot in enumerate(history[1:], 1):
        current = ranking_key(snapshot.population[snapshot.best_index])
        if current < best:
            best, last_improvement = current, index
    return transitions - last_improvement >= config.stagnation_window


def run_evolution(run_input: RunInput) -> RunResult:
    """Оценить начальную популяцию и выполнить генетический алгоритм."""

    def failed(history=(), best=None, scales=None) -> RunResult:
        return RunResult("failed", tuple(history), best, scales)

    report = validate_config(run_input.config)
    if not report.ready_for_run:
        return failed()
    config = run_input.config
    ga = config.ga
    fitness = config.fitness
    if any(type(level) is not int or not 1 <= level <= 11
           for level in run_input.traffic_levels.values()):
        return failed()
    history: list[GenerationSnapshot] = []
    best: Individual | None = None
    scales: NormalizationScales | None = None
    def execute():
        nonlocal history, best, scales
        graph = deepcopy(run_input.routes.graph)
        roads = deepcopy(dict(run_input.roads))
        levels = dict(run_input.traffic_levels)
        closed = frozenset(run_input.routes.closed_edges) | frozenset(
            edge_id for edge_id, level in levels.items() if level == 11
        )
        routes = replace(run_input.routes, graph=graph, closed_edges=closed)
        time_model = TimeModel(roads, levels)
        penalties = PenaltyPolicy(roads)
        if not all_required_speeds_known(routes, time_model):
            return failed()
        initial = tuple(Route(tuple(route.edges)) for route in run_input.initial_population)
        if len(initial) != ga.population_size:
            return failed()
        if max(Counter(route_signature(route) for route in initial).values()) > ga.max_copies:
            return failed()

        def measure(route: Route) -> RouteMetrics:
            length = calculate_length(route, routes, time_model)
            time = calculate_travel_time(route, routes, time_model)
            events = extract_penalty_events(route, routes, penalties)
            complexity = calculate_penalties(events, fitness.penalties)
            return RouteMetrics(length, time, complexity)
        initial_metrics = tuple(measure(route) for route in initial)
        easy_references = compute_easy_references(routes, time_model) if fitness.preset == "easy" else None
        easy_limits = EasyLimits(fitness.easy_length_delta, fitness.easy_time_delta)
        eligible = (lambda metrics: check_easy_constraints(metrics, easy_references, easy_limits)) if (
            fitness.preset == "easy") else None

        if fitness.normalization_mode == "auto":
            scales = run_input.auto_scales or compute_scales(initial_metrics)
        else:
            scales = NormalizationScales(
                fitness.time_reference_s, fitness.length_reference_m, fitness.complexity_reference,
            )
        if validate_manual_scales(scales).errors:
            return failed()
        weights = resolve_preset(fitness.preset, fitness.weights)

        def assess(route: Route, metrics: RouteMetrics) -> Individual:
            report = eligible(metrics) if eligible is not None else EligibilityReport(True)
            return Individual(route, evaluate_cost(metrics, weights, scales), metrics,
                              report.eligible)

        def evaluate(route: Route) -> Individual:
            return assess(route, measure(route))
        population = tuple(assess(route, metrics)
                           for route, metrics in zip(initial, initial_metrics))
        events = tuple(GenerationEvent("admission", (), index, accepted=True, origin="initial")
                       for index in range(len(population)))
        history = [snapshot_generation(population, summarize_events(events), events, generation=0)]
        first_best = history[0].population[history[0].best_index]
        best = first_best if first_best.eligible else None
        generation_context = GenerationContext(
            routes, ga, MutationPolicy(production_weight_strategy(ga.random_weight_strength)),
        )
        rng = Random()
        while not should_stop(history, ga):
            step = build_next_generation(population, generation_context, rng, evaluate)
            if not step.population:
                return failed(history, best, scales)
            if len(step.population) != ga.population_size:
                return failed(history, best, scales)
            snapshot = snapshot_generation(step.population, summarize_events(step.events),
                                           step.events, generation=len(history))
            history.append(snapshot)
            population = step.population
            candidate = snapshot.population[snapshot.best_index]
            if candidate.eligible and (best is None or candidate.j < best.j):
                best = candidate
        return RunResult("completed", tuple(history), best, scales)
    return recover(
        execute, (ValueError, TypeError, KeyError, OverflowError),
        lambda _: failed(history, best, scales),
    )
