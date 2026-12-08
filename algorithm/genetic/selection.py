"""Выбор родителей для следующего поколения."""

from math import isfinite
from random import Random
from typing import Sequence

from algorithm.models import Individual


def ranking_key(individual: Individual) -> tuple[bool, float]:
    """Ключ сортировки по пригодности и стоимости маршрута."""

    return not individual.eligible, individual.j


def tournament_select(
    population: Sequence[Individual], tournament_size: int, rng: Random,
) -> Individual:
    """Выбрать лучшего участника случайного турнира."""

    if type(tournament_size) is not int or not 1 <= tournament_size <= len(population):
        raise ValueError("Размер турнира должен быть от 1 до размера популяции")
    if any(type(individual.j) not in (int, float) or not isfinite(individual.j) for individual in population):
        raise ValueError("Значение J у особи должно быть конечным")
    participants = rng.sample(list(population), tournament_size)
    return min(participants, key=ranking_key)
