"""Структуры данных маршрутизации и генетического алгоритма."""

from dataclasses import dataclass
from typing import Hashable, Mapping, TYPE_CHECKING

if TYPE_CHECKING:
    from networkx import MultiDiGraph
    from data.restrictions import TurnRules


EdgeId = tuple[Hashable, Hashable, Hashable]


@dataclass(frozen=True, slots=True)
class RoadEdge:
    """Нормализованное дорожное ребро и его OSM-атрибуты."""

    edge_id: EdgeId
    geometry_lonlat: tuple[tuple[float, float], ...]
    length_m: float
    osm_way_ids: tuple[int, ...]
    raw_attributes: Mapping[str, object]
    speed_kph: float | None


@dataclass(frozen=True, slots=True)
class Route:
    """Последовательность направленных рёбер маршрута."""

    edges: tuple[EdgeId, ...]


@dataclass(frozen=True, slots=True)
class RouteMetrics:
    """Длина, время и сложность маршрута."""

    length_m: float
    time_s: float
    complexity: float


@dataclass(frozen=True, slots=True)
class EasyReferences:
    """Минимальные длина и время для пресета «Лёгкий»."""

    length_min_m: float
    time_min_s: float


@dataclass(frozen=True, slots=True)
class EasyLimits:
    """Допустимое превышение минимальной длины и времени."""

    length_delta: float
    time_delta: float


@dataclass(frozen=True, slots=True)
class EligibilityReport:
    """Результат проверки пригодности маршрута."""

    eligible: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Individual:
    """Маршрут, его стоимость и пригодность."""

    route: Route
    j: float
    metrics: RouteMetrics | None = None
    eligible: bool = True
    eligibility_reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class GenerationEvent:
    """Запись об операции над особью или её приёме."""

    kind: str
    parents: tuple[int, ...] = ()
    child_index: int | None = None
    changed: bool = False
    accepted: bool | None = None
    reasons: tuple[str, ...] = ()
    origin: str | None = None


@dataclass(frozen=True, slots=True)
class OperatorOutcome:
    """Результат работы генетического оператора."""

    route: Route
    attempted: bool
    changed: bool
    rejected_count: int = 0
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class RouteContext:
    """Граф, точки маршрута и правила поворотов для поиска."""

    graph: "MultiDiGraph"
    start: Hashable
    end: Hashable
    turn_rules: "TurnRules"
    closed_edges: frozenset[EdgeId] = frozenset()


@dataclass(frozen=True, slots=True)
class RouteValidationReport:
    """Коды нарушений, найденных при проверке маршрута."""

    codes: tuple[str, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.codes


@dataclass(frozen=True, slots=True)
class GAConfig:
    """Параметры генетического алгоритма."""

    population_size: int = 10
    elite_count: int = 2
    crossover_probability: float = 0.8
    mutation_probability: float = 0.3
    max_generations: int = 50
    max_copies: int = 2
    attempts_per_slot: int = 300
    tournament_size: int = 3
    initial_length_factor: float = 3.0
    min_waypoints: int = 1
    max_waypoints: int = 4
    segment_length_m: float = 500.0
    mutation_method: str = "A"
    random_weight_strength: float | None = 1.0  # Разброс случайного множителя веса ребра.
    stagnation_window: int | None = 10  # Поколения без улучшения до остановки.
    stagnation_enabled: bool = False


@dataclass(frozen=True, slots=True)
class FitnessConfig:
    """Пресет, веса, штрафы и нормализация стоимости."""

    preset: str | None = None
    weights: tuple[float, float, float] | None = None  # Время, длина, сложность.
    penalties: tuple[float, ...] | None = None
    normalization_mode: str | None = None
    time_reference_s: float | None = None
    length_reference_m: float | None = None
    complexity_reference: float | None = None
    easy_length_delta: float | None = None  # Допустимое превышение длины для пресета «Лёгкий».
    easy_time_delta: float | None = None  # Допустимое превышение времени для пресета «Лёгкий».


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Настройки одного расчёта."""

    ga: GAConfig
    fitness: FitnessConfig


@dataclass(frozen=True, slots=True)
class ConditionKey:
    """Ключ общих условий сравниваемых запусков."""

    graph_version: int
    graph_identity: int | None
    endpoints: tuple[Hashable | None, Hashable | None]
    forbidden_turns: frozenset[tuple[EdgeId, EdgeId]]
    traffic_levels: tuple[tuple[EdgeId, int], ...]
    segment_levels: tuple[tuple[str, int], ...]
    ga: GAConfig
    penalties: tuple[float, ...] | None
    normalization: tuple[str | None, float | None, float | None, float | None]
    easy_limits: tuple[float | None, float | None]
    custom_weights: tuple[float, float, float] | None


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Ошибки введённых параметров и недостающие данные."""

    errors: tuple[str, ...] = ()
    unresolved: tuple[str, ...] = ()

    @property
    def is_valid(self) -> bool:
        """Вернуть True, если в параметрах нет ошибок."""

        return not self.errors

    @property
    def ready_for_run(self) -> bool:
        """Проверить, можно ли запускать расчёт."""

        return self.is_valid and not self.unresolved
