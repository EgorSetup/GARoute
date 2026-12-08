"""Стартовая конфигурация и её проверка без зависимости от UI."""

from dataclasses import dataclass
from math import isclose, isfinite
from pyproj import Geod

from algorithm.models import AppConfig, FitnessConfig, GAConfig, ValidationReport


@dataclass(frozen=True, slots=True)
class AreaConfig:
    """Утверждённая прямоугольная область WGS84 и явный шаг расширения."""

    north: float
    south: float
    east: float
    west: float
    expansion_step_m: float = 1000.0
    network_type: str = "drive"

    def __post_init__(self) -> None:
        values = (self.north, self.south, self.east, self.west, self.expansion_step_m)
        if any(type(value) not in (int, float) or not isfinite(value) for value in values):
            raise ValueError("area coordinates and expansion must be finite numbers")
        if not (-90 <= self.south < self.north <= 90 and -180 <= self.west < self.east <= 180):
            raise ValueError("invalid WGS84 area bounds")
        if self.expansion_step_m <= 0 or self.network_type != "drive":
            raise ValueError("area requires positive expansion and drive network")

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Формат OSMnx: west, south, east, north."""

        return (self.west, self.south, self.east, self.north)

    def expanded(self) -> "AreaConfig":
        """Явно добавить около 1 км с каждой стороны; при загрузке не вызывается."""

        geod = Geod(ellps="WGS84")
        west, _, _ = geod.fwd(self.west, self.north, 270, self.expansion_step_m)
        east, _, _ = geod.fwd(self.east, self.north, 90, self.expansion_step_m)
        _, north, _ = geod.fwd(self.west, self.north, 0, self.expansion_step_m)
        _, south, _ = geod.fwd(self.west, self.south, 180, self.expansion_step_m)
        return AreaConfig(north, south, east, west, self.expansion_step_m, self.network_type)


# 2026-11-18: площадь исходной области Q01 увеличена вдвое при том же центре.
GAROUTE_AREA = AreaConfig(north=60.031213, south=59.988787, east=30.427426, west=30.342574)
# Утверждённая область находится внутри Санкт-Петербурга; правило 10.2 ПДД
# применимо только к явно распознанным обычным городским дорогам этой области.
GAROUTE_URBAN_CONTEXT = True
OVERPASS_URL = "https://maps.mail.ru/osm/tools/overpass/api"

# Q02-C RESOLVED / VERIFY: рабочая таблица до сквозной проверки модели.
TRAFFIC_SPEED_FACTORS = {level: (11 - level) / 10 for level in range(1, 11)}

# T/L/C: Q04 VERIFY для Лёгкого; ограничения Q05 остаются отдельным решением.
PRESET_WEIGHTS = {
    "fast": (1.0, 0.0, 0.0),
    "short": (0.0, 1.0, 0.0),
    "easy": (0.15, 0.10, 0.75),
}
EASY_DELTA_DEFAULT = 0.5  # Q05-C RESOLVED / VERIFY
EASY_DELTA_MAX = 2.0


@dataclass(frozen=True, slots=True)
class PenaltyDefinition:
    """Позиция штрафа и статус доступности признака в текущей модели."""

    id: str
    name: str
    evidence_note: str
    feature_available: bool | None = None
    working_points: float | None = None
    maximum_points: float | None = None


_PENALTY_CATALOG = (
    PenaltyDefinition("P02", "Левый поворот", "Касательные разных OSM way на перекрёстке; Q04 VERIFY.", None, 5, 15),
    PenaltyDefinition("P03", "Разворот", "Поворот ≥150° на перекрёстке; Q04 VERIFY.", None, 12, 30),
    PenaltyDefinition("P05", "Нерегулируемый перекрёсток", "Отсутствие светофора не доказывает нерегулируемость; UNKNOWN.", None, 3, 15),
    PenaltyDefinition("P06", "Кольцевой перекрёсток", "Один непрерывный проезд junction=roundabout; Q04 VERIFY.", None, 4, 15),
    PenaltyDefinition("P08", "Приоритет на перекрёстке", "STOP или «Уступи дорогу» с подтверждённым направлением; прежний коэффициент STOP.", None, 5, 20),
    PenaltyDefinition("P10", "Пересечение трамвайных путей", "Узел tram_level_crossing без конфликта уровня; VERIFY.", None, 5, 20),
    PenaltyDefinition("P11", "Железнодорожный переезд", "Узел railway=level_crossing без конфликта уровня.", None, 8, 25),
    PenaltyDefinition("P12", "Многополосный участок", "≥3 полос в направлении движения; за 100 м.", None, 0.5, 5),
    PenaltyDefinition("P13", "Узкая жилая улица", "Жилая дорога с шириной <3,5 м; за 100 м.", None, 2, 10),
    PenaltyDefinition("P14", "Школьная зона", "Один непрерывный участок hazard=school_zone.", None, 5, 20),
)


def penalty_catalog() -> tuple[PenaltyDefinition, ...]:
    """Вернуть актуальный состав штрафов и рабочие числовые пределы."""

    return _PENALTY_CATALOG


def working_penalty_defaults() -> tuple[float, ...]:
    """Рабочие баллы Q04 VERIFY, отдельно от исторически утверждённых чисел."""

    return tuple(item.working_points for item in _PENALTY_CATALOG)


def working_penalty_maxima() -> tuple[float, ...]:
    return tuple(item.maximum_points for item in _PENALTY_CATALOG)


# Настройки по умолчанию в порядке полей вкладки «Настройки».
# 1. Начальная популяция; 2. ГА; 3. Мутация; 4. Стагнация.
DEFAULT_GA_SETTINGS = {
    "population_size": 10,
    "initial_length_factor": 3.0,
    "min_waypoints": 1,
    "max_waypoints": 4,
    "attempts_per_slot": 100,
    "max_copies": 2,
    "random_weight_strength": 1.0,  # Q06-C VERIFY
    "elite_count": 2,
    "crossover_probability": 0.8,
    "tournament_size": 3,
    "mutation_method": "A",
    "mutation_probability": 0.3,
    "stagnation_enabled": False,
    "stagnation_window": 10,  # Q06-C VERIFY
    "max_generations": 50,
    "segment_length_m": 500.0,  # Длина сегмента пробки, без поля в настройках
}

# 5. Fitness; 6. Нормализация; 7. Штрафы.
DEFAULT_FITNESS_SETTINGS = {
    "preset": None,
    "weights": None,
    "easy_length_delta": EASY_DELTA_DEFAULT,
    "easy_time_delta": EASY_DELTA_DEFAULT,
    "normalization_mode": None,
    "time_reference_s": None,
    "length_reference_m": None,
    "complexity_reference": None,
    "penalties": working_penalty_defaults(),
}


def default_config() -> AppConfig:
    """Создать настройки с утверждёнными и явно помеченными VERIFY значениями."""

    return AppConfig(ga=GAConfig(**DEFAULT_GA_SETTINGS),
                     fitness=FitnessConfig(**DEFAULT_FITNESS_SETTINGS))


def _integer_at_least(value: object, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def _finite_number(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _positive_number(value: object) -> bool:
    return _finite_number(value) and value > 0


def _check_ga(config: GAConfig, errors: list[str], unresolved: list[str]) -> None:
    """Проверить размер популяции и параметры операторов."""

    if not _integer_at_least(config.population_size, 1):
        errors.append("population_size должен быть положительным целым")
    if (
        not _integer_at_least(config.elite_count, 0)
        or not _integer_at_least(config.population_size, 1)
        or config.elite_count >= config.population_size
    ):
        errors.append("elite_count должен удовлетворять 0 <= E < N")
    if (
        not _integer_at_least(config.tournament_size, 1)
        or not _integer_at_least(config.population_size, 1)
        or config.tournament_size > config.population_size
    ):
        errors.append("tournament_size должен удовлетворять 1 <= k <= N")

    for name in ("max_generations", "max_copies", "attempts_per_slot", "min_waypoints"):
        if not _integer_at_least(getattr(config, name), 1):
            errors.append(f"{name} должен быть положительным целым")
    if (
        not _integer_at_least(config.min_waypoints, 1)
        or not _integer_at_least(config.max_waypoints, 1)
        or config.max_waypoints < config.min_waypoints
    ):
        errors.append("max_waypoints должен быть не меньше min_waypoints")

    for name in ("crossover_probability", "mutation_probability"):
        value = getattr(config, name)
        if not _finite_number(value) or not 0 <= value <= 1:
            errors.append(f"{name} должен быть конечным числом от 0 до 1")
    for name in ("initial_length_factor", "segment_length_m"):
        if not _positive_number(getattr(config, name)):
            errors.append(f"{name} должен быть положительным конечным числом")
    if config.mutation_method not in ("A", "B"):
        errors.append("mutation_method должен быть A или B")

    if config.random_weight_strength is None:
        unresolved.append("Q06-C: сила случайных поисковых весов не согласована")
    elif not _positive_number(config.random_weight_strength):
        errors.append("random_weight_strength должен быть положительным конечным")
    if config.stagnation_window is None:
        unresolved.append("Q06-C: окно стагнации не согласовано")
    elif not _integer_at_least(config.stagnation_window, 1):
        errors.append("stagnation_window должен быть положительным целым")
    if type(config.stagnation_enabled) is not bool:
        errors.append("stagnation_enabled должен быть логическим значением")


def _check_fitness(config: FitnessConfig, errors: list[str], unresolved: list[str]) -> None:
    """Отделить ошибки введённых значений от отсутствующих решений."""

    if config.preset is None:
        unresolved.append("Пресет не выбран")
    elif config.preset not in ("fast", "short", "easy", "custom"):
        errors.append("preset неизвестен")

    if config.weights is None:
        unresolved.append("Q04-C: веса Fitness не заданы")
    elif len(config.weights) != 3 or any(
        not _finite_number(value) or value < 0 for value in config.weights
    ) or not isclose(sum(config.weights), 1.0, abs_tol=1e-9):
        errors.append("weights: нужны три неотрицательных конечных веса с суммой 1")
    elif config.preset in PRESET_WEIGHTS and any(
        not isclose(actual, fixed, rel_tol=0, abs_tol=1e-9)
        for actual, fixed in zip(config.weights, PRESET_WEIGHTS[config.preset])
    ):
        errors.append("weights: готовый пресет имеет фиксированные веса")

    if config.penalties is None:
        unresolved.append("Штрафы сложности не заданы")
    elif len(config.penalties) != len(_PENALTY_CATALOG) or any(
        not _finite_number(value) or value < 0 for value in config.penalties
    ):
        errors.append("penalties: число значений не соответствует каталогу")
    elif any(value > maximum for value, maximum in zip(config.penalties, working_penalty_maxima())):
        errors.append("penalties: значение превышает рабочий предел Q04 VERIFY")

    if config.normalization_mode is None:
        unresolved.append("Режим нормализации не выбран")
    elif config.normalization_mode not in ("auto", "manual"):
        errors.append("normalization_mode должен быть auto или manual")

    references = ("time_reference_s", "length_reference_m", "complexity_reference")
    for name in references:
        value = getattr(config, name)
        if value is not None and not _positive_number(value):
            errors.append(f"{name} должен быть положительным конечным числом")
        if config.normalization_mode == "manual" and value is None:
            unresolved.append(f"{name}: ручной эталон не задан")

    for name in ("easy_length_delta", "easy_time_delta"):
        value = getattr(config, name)
        if value is not None and (not _finite_number(value) or not 0 <= value <= EASY_DELTA_MAX):
            errors.append(f"{name} должен быть в диапазоне 0–200%")
        if config.preset == "easy" and value is None:
            unresolved.append(f"Q05-C: {name} не согласован")



def validate_config(config: AppConfig) -> ValidationReport:
    """Проверить настройку перед запуском, не подставляя значения за пользователя."""

    errors: list[str] = []
    unresolved: list[str] = []
    _check_ga(config.ga, errors, unresolved)
    _check_fitness(config.fitness, errors, unresolved)
    return ValidationReport(tuple(errors), tuple(unresolved))
