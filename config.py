"""Стартовая конфигурация"""

from dataclasses import dataclass
from math import isclose, isfinite

from algorithm.models import AppConfig, FitnessConfig, GAConfig, ValidationReport


# Фиксированная область дорог WGS84 в порядке OSMnx: west, south, east, north.
GAROUTE_BBOX = (30.342574, 59.988787, 30.427426, 60.031213)
# Утверждённая область находится внутри Санкт-Петербурга; правило 10.2 ПДД
# применимо только к явно распознанным обычным городским дорогам этой области.
GAROUTE_URBAN_CONTEXT = True
OVERPASS_URL = "https://maps.mail.ru/osm/tools/overpass/api"

# Коэффициент скорости для уровней пробок 1–10.
TRAFFIC_SPEED_FACTORS = {level: (11 - level) / 10 for level in range(1, 11)}

# Веса критериев: время, длина и сложность.
PRESET_WEIGHTS = {
    "fast": (1.0, 0.0, 0.0),
    "short": (0.0, 1.0, 0.0),
    "easy": (0.15, 0.10, 0.75),
}
EASY_DELTA_DEFAULT = 0.5  # Допустимое превышение для пресета «Лёгкий».
EASY_DELTA_MAX = 2.0


@dataclass(frozen=True, slots=True)
class PenaltyDefinition:
    """Идентификатор штрафа, название и диапазон баллов."""

    id: str
    name: str
    working_points: float
    maximum_points: float


_PENALTY_CATALOG = (
    PenaltyDefinition("P02", "Левый поворот", 5, 15),
    PenaltyDefinition("P03", "Разворот", 12, 30),
    PenaltyDefinition("P10", "Пересечение трамвайных путей", 5, 20),
    PenaltyDefinition("P11", "Железнодорожный переезд", 8, 25),
    PenaltyDefinition("P12", "Многополосный участок", 0.5, 5),
    PenaltyDefinition("P13", "Узкая жилая улица", 2, 10),
)


def penalty_catalog() -> tuple[PenaltyDefinition, ...]:
    """Вернуть список штрафов, используемых в расчёте."""

    return _PENALTY_CATALOG


def working_penalty_defaults() -> tuple[float, ...]:
    """Вернуть стандартные значения активных штрафов."""

    return tuple(item.working_points for item in _PENALTY_CATALOG)


def working_penalty_maxima() -> tuple[float, ...]:
    """Вернуть верхние пределы активных штрафов."""

    return tuple(item.maximum_points for item in _PENALTY_CATALOG)


# Значения по умолчанию в порядке разделов вкладки «Настройки».
# Начальная популяция, ГА, мутация, стагнация.
DEFAULT_GA_SETTINGS = {
    "population_size": 10,
    "initial_length_factor": 3.0,
    "min_waypoints": 1,
    "max_waypoints": 4,
    "attempts_per_slot": 300,
    "max_copies": 2,
    "random_weight_strength": 1.0,  # Разброс случайного множителя веса ребра.
    "elite_count": 2,
    "crossover_probability": 0.8,
    "tournament_size": 3,
    "mutation_method": "A",
    "mutation_probability": 0.3,
    "stagnation_enabled": False,
    "stagnation_window": 10,  # Поколения без улучшения до остановки.
    "max_generations": 50,
    "segment_length_m": 500.0,  # Длина сегмента пробок в метрах.
}

# Fitness, нормализация, штрафы.
DEFAULT_FITNESS_SETTINGS = {
    "preset": "fast",
    "weights": PRESET_WEIGHTS["fast"],
    "easy_length_delta": EASY_DELTA_DEFAULT,
    "easy_time_delta": EASY_DELTA_DEFAULT,
    "normalization_mode": "auto",
    "time_reference_s": None,
    "length_reference_m": None,
    "complexity_reference": None,
    "penalties": working_penalty_defaults(),
}


def default_config() -> AppConfig:
    """Создать конфигурацию со значениями по умолчанию."""

    return AppConfig(ga=GAConfig(**DEFAULT_GA_SETTINGS),
                     fitness=FitnessConfig(**DEFAULT_FITNESS_SETTINGS))


def _integer_at_least(value: object, minimum: int) -> bool:
    return type(value) is int and value >= minimum


def _finite_number(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _positive_number(value: object) -> bool:
    return _finite_number(value) and value > 0


def _check_ga(config: GAConfig, errors: list[str], unresolved: list[str]) -> None:
    """Проверить параметры генетического алгоритма."""

    population_size_valid = _integer_at_least(config.population_size, 1)
    if not population_size_valid:
        errors.append("Размер популяции должен быть положительным целым числом")
    if (
        not _integer_at_least(config.elite_count, 0)
        or not population_size_valid
        or config.elite_count >= config.population_size
    ):
        errors.append("Число элитных особей должно быть от 0 до N − 1")
    if (
        not _integer_at_least(config.tournament_size, 1)
        or not population_size_valid
        or config.tournament_size > config.population_size
    ):
        errors.append("Размер турнира должен быть от 1 до N")

    min_waypoints_valid = _integer_at_least(config.min_waypoints, 1)
    max_waypoints_valid = _integer_at_least(config.max_waypoints, 1)
    for name, label in (
        ("max_generations", "Число поколений"),
        ("max_copies", "Число копий одного маршрута"),
        ("attempts_per_slot", "Число попыток заполнения места"),
    ):
        if not _integer_at_least(getattr(config, name), 1):
            errors.append(f"{label} должно быть положительным целым числом")
    if not min_waypoints_valid:
        errors.append("Минимальное число промежуточных точек должно быть положительным целым числом")
    if not max_waypoints_valid:
        errors.append("Максимальное число промежуточных точек должно быть положительным целым числом")
    elif min_waypoints_valid and config.max_waypoints < config.min_waypoints:
        errors.append("Максимальное число промежуточных точек должно быть не меньше минимального")

    for name, label in (
        ("crossover_probability", "Вероятность скрещивания"),
        ("mutation_probability", "Вероятность мутации"),
    ):
        value = getattr(config, name)
        if not _finite_number(value) or not 0 <= value <= 1:
            errors.append(f"{label} должна быть конечным числом от 0 до 1")
    for name, label, verb in (
        ("initial_length_factor", "Множитель начальной длины маршрута", "должен"),
        ("segment_length_m", "Длина сегмента", "должна"),
    ):
        if not _positive_number(getattr(config, name)):
            errors.append(f"{label} {verb} быть положительным конечным числом")
    if config.mutation_method not in ("A", "B"):
        errors.append("Метод мутации должен быть A или B")

    if config.random_weight_strength is None:
        unresolved.append("Не задана сила случайных поисковых весов")
    elif not _positive_number(config.random_weight_strength):
        errors.append("Сила случайных поисковых весов должна быть положительной и конечной")
    if config.stagnation_window is None:
        unresolved.append("Не задано окно стагнации")
    elif not _integer_at_least(config.stagnation_window, 1):
        errors.append("Окно стагнации должно быть положительным целым числом")
    if type(config.stagnation_enabled) is not bool:
        errors.append("Флаг остановки по стагнации должен быть логическим значением")


def _check_fitness(config: FitnessConfig, errors: list[str], unresolved: list[str]) -> None:
    """Проверить параметры стоимости и нормализации."""

    if config.preset is None:
        unresolved.append("Пресет не выбран")
    elif config.preset not in ("fast", "short", "easy", "custom"):
        errors.append("Неизвестный пресет функции приспособленности")

    if config.weights is None:
        unresolved.append("Не заданы веса Fitness")
    elif len(config.weights) != 3 or any(
        not _finite_number(value) or value < 0 for value in config.weights
    ) or not isclose(sum(config.weights), 1.0, abs_tol=1e-9):
        errors.append("Нужны три неотрицательных конечных веса с суммой 1")
    elif config.preset in PRESET_WEIGHTS and any(
        not isclose(actual, fixed, rel_tol=0, abs_tol=1e-9)
        for actual, fixed in zip(config.weights, PRESET_WEIGHTS[config.preset])
    ):
        errors.append("У выбранного пресета фиксированные веса")

    if config.penalties is None:
        unresolved.append("Штрафы сложности не заданы")
    elif len(config.penalties) != len(_PENALTY_CATALOG) or any(
        not _finite_number(value) or value < 0 for value in config.penalties
    ):
        errors.append("Число значений штрафов не соответствует каталогу")
    elif any(value > maximum for value, maximum in zip(config.penalties, working_penalty_maxima())):
        errors.append("Значение штрафа превышает допустимый предел")

    if config.normalization_mode is None:
        unresolved.append("Режим нормализации не выбран")
    elif config.normalization_mode not in ("auto", "manual"):
        errors.append("Режим нормализации должен быть автоматическим или ручным")

    references = (
        ("time_reference_s", "Эталон времени"),
        ("length_reference_m", "Эталон длины"),
        ("complexity_reference", "Эталон сложности"),
    )
    for name, label in references:
        value = getattr(config, name)
        if value is not None and not _positive_number(value):
            errors.append(f"{label} должен быть положительным конечным числом")
        if config.normalization_mode == "manual" and value is None:
            unresolved.append(f"Не задан ручной {label.lower()}")

    for name, label in (
        ("easy_length_delta", "Допуск по длине"),
        ("easy_time_delta", "Допуск по времени"),
    ):
        value = getattr(config, name)
        if value is not None and (not _finite_number(value) or not 0 <= value <= EASY_DELTA_MAX):
            errors.append(f"{label} должен быть в диапазоне 0–200%")
        if config.preset == "easy" and value is None:
            unresolved.append(f"{label} не задан для пресета «Лёгкий»")



def validate_config(config: AppConfig) -> ValidationReport:
    """Собрать ошибки и недостающие параметры конфигурации."""

    errors: list[str] = []
    unresolved: list[str] = []
    _check_ga(config.ga, errors, unresolved)
    _check_fitness(config.fitness, errors, unresolved)
    return ValidationReport(tuple(errors), tuple(unresolved))
