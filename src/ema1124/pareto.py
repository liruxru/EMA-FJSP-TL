from __future__ import annotations

import math
import random
from typing import Protocol


class HasObjectives(Protocol):
    @property
    def objectives(self) -> tuple[float, float, float]: ...


def dominates(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return all(x <= y + 1e-10 for x, y in zip(a, b)) and any(x < y - 1e-10 for x, y in zip(a, b))


def fronts(items: list[HasObjectives]) -> list[list[int]]:
    n = len(items)
    beats: list[list[int]] = [[] for _ in range(n)]
    counts = [0] * n
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(items[i].objectives, items[j].objectives):
                beats[i].append(j)
                counts[j] += 1
            elif dominates(items[j].objectives, items[i].objectives):
                beats[j].append(i)
                counts[i] += 1
    result: list[list[int]] = []
    current = [i for i, value in enumerate(counts) if value == 0]
    while current:
        result.append(current)
        following: list[int] = []
        for i in current:
            for j in beats[i]:
                counts[j] -= 1
                if counts[j] == 0:
                    following.append(j)
        current = following
    return result


def crowding(items: list[HasObjectives], front: list[int]) -> dict[int, float]:
    distances = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: math.inf for i in front}
    for axis in range(3):
        ordered = sorted(front, key=lambda i: items[i].objectives[axis])
        low = items[ordered[0]].objectives[axis]
        high = items[ordered[-1]].objectives[axis]
        distances[ordered[0]] = math.inf
        distances[ordered[-1]] = math.inf
        if high <= low:
            continue
        for pos in range(1, len(ordered) - 1):
            if math.isfinite(distances[ordered[pos]]):
                distances[ordered[pos]] += (
                    items[ordered[pos + 1]].objectives[axis] - items[ordered[pos - 1]].objectives[axis]
                ) / (high - low)
    return distances


def select(items: list[HasObjectives], limit: int) -> list[HasObjectives]:
    kept: list[HasObjectives] = []
    for front in fronts(items):
        if len(kept) + len(front) <= limit:
            kept.extend(items[i] for i in front)
        else:
            scores = crowding(items, front)
            order = sorted(front, key=lambda i: (-scores[i], items[i].objectives))
            kept.extend(items[i] for i in order[:limit - len(kept)])
            break
    return kept


def hypervolume(points, reference) -> float:
    pts = [tuple(p) for p in points if all(p[i] < reference[i] for i in range(3))]
    if not pts:
        return 0.0
    levels = sorted({p[2] for p in pts} | {reference[2]})
    total = 0.0
    for i, z in enumerate(levels[:-1]):
        thickness = levels[i + 1] - z
        if thickness <= 0:
            continue
        active = sorted((p for p in pts if p[2] <= z + 1e-12), key=lambda p: p[0])
        area = 0.0
        best_y = reference[1]
        for j, p in enumerate(active):
            if p[1] >= best_y:
                continue
            next_x = active[j + 1][0] if j + 1 < len(active) else reference[0]
            next_x = min(next_x, reference[0])
            if next_x > p[0]:
                area += (next_x - p[0]) * (best_y - p[1])
            best_y = min(best_y, p[1])
        total += area * thickness
    return total


def _scaled(front: list[HasObjectives]) -> list[list[float]]:
    values = [item.objectives for item in front]
    lows = [min(v[k] for v in values) for k in range(3)]
    highs = [max(v[k] for v in values) for k in range(3)]
    spans = [max(highs[k] - lows[k], 1e-9) for k in range(3)]
    return [[(v[k] - lows[k]) / spans[k] for k in range(3)] for v in values]


def select_volume(front: list[HasObjectives], limit: int) -> list[HasObjectives]:
    if len(front) <= limit:
        return list(front)
    scaled = _scaled(front)
    n = len(front)
    volume = [1.0] * n
    for axis in range(3):
        order = sorted(range(n), key=lambda i: scaled[i][axis])
        for position, index in enumerate(order):
            low = scaled[order[position - 1]][axis] if position else 0.0
            high = scaled[order[position + 1]][axis] if position + 1 < n else 1.0
            volume[index] *= max(high - low, 1e-12)
    order = sorted(range(n), key=lambda i: (-volume[i], front[i].objectives))
    return [front[i] for i in order[:limit]]


def select_hv(front: list[HasObjectives], limit: int,
              keep_extremes: bool = True) -> list[HasObjectives]:
    if len(front) <= limit:
        return list(front)
    values = [item.objectives for item in front]
    reference = tuple(max(v[k] for v in values) * 1.05 + 1e-9 for k in range(3))
    protected: set[int] = set()
    if keep_extremes:
        for axis in range(3):
            protected.add(min(range(len(front)), key=lambda i: values[i][axis]))
    kept = list(range(len(front)))
    while len(kept) > limit:
        candidates = [position for position, index in enumerate(kept)
                      if index not in protected]
        if not candidates:
            break
        base = hypervolume([values[i] for i in kept], reference)
        worst_position, worst_loss = None, None
        for position in candidates:
            reduced = [values[i] for j, i in enumerate(kept) if j != position]
            loss = base - hypervolume(reduced, reference)
            if worst_loss is None or loss < worst_loss:
                worst_position, worst_loss = position, loss
        kept.pop(worst_position)
    return [front[i] for i in kept]


def select_reference(items: list[HasObjectives], limit: int, rng: random.Random,
                   divisions: int | None = None) -> list[HasObjectives]:
    if limit <= 0 or not items:
        return []
    if len(items) <= limit:
        return list(items)
    if divisions is not None:
        p = max(1, int(divisions))
    else:
        p = 1
        while (p + 1) * (p + 2) // 2 < limit:
            p += 1
    directions = [(a / p, b / p, (p - a - b) / p)
                  for a in range(p + 1) for b in range(p - a + 1)]
    lows = [min(x.objectives[k] for x in items) for k in range(3)]
    translated = [[max(0.0, item.objectives[k] - lows[k]) for k in range(3)]
                  for item in items]
    extremes = []
    for axis in range(3):
        weights = [1e-6] * 3
        weights[axis] = 1.0
        extremes.append(min(translated, key=lambda vector:
                            max(vector[k] / weights[k] for k in range(3))))
    intercepts = [max(vector[k] for vector in translated) for k in range(3)]

    matrix = [list(row) + [1.0] for row in extremes]
    try:
        for col in range(3):
            pivot = max(range(col, 3), key=lambda row: abs(matrix[row][col]))
            if abs(matrix[pivot][col]) < 1e-10:
                raise ArithmeticError("Degenerate extreme-point hyperplane")
            matrix[col], matrix[pivot] = matrix[pivot], matrix[col]
            scale = matrix[col][col]
            matrix[col] = [value / scale for value in matrix[col]]
            for row in range(3):
                if row != col:
                    factor = matrix[row][col]
                    matrix[row] = [a - factor * b for a, b in zip(matrix[row], matrix[col])]
        inferred = [1.0 / matrix[k][3] for k in range(3)]
        if any(not math.isfinite(value) or value <= 1e-10 for value in inferred):
            raise ArithmeticError("Invalid objective intercept")
        intercepts = inferred
    except (ArithmeticError, ZeroDivisionError):
        pass
    associations: dict[int, tuple[int, float]] = {}
    for i, values in enumerate(translated):
        vector = [values[k] / max(intercepts[k], 1e-12) for k in range(3)]
        distances = []
        for direction in directions:
            norm2 = sum(v * v for v in direction)
            projection = sum(x * y for x, y in zip(vector, direction)) / norm2
            distances.append(math.sqrt(sum((x - projection * y) ** 2
                                           for x, y in zip(vector, direction))))
        associations[i] = min(enumerate(distances), key=lambda pair: pair[1])
    kept_indices: list[int] = []
    for front in fronts(items):
        if len(kept_indices) + len(front) <= limit:
            kept_indices.extend(front)
            continue
        niche = [0] * len(directions)
        for i in kept_indices:
            niche[associations[i][0]] += 1
        remaining = set(front)
        while len(kept_indices) < limit and remaining:
            available = {associations[i][0] for i in remaining}
            smallest = min(niche[h] for h in available)
            direction = rng.choice(sorted(h for h in available if niche[h] == smallest))
            candidates = sorted(i for i in remaining if associations[i][0] == direction)
            chosen = (min(candidates, key=lambda i: (associations[i][1], i))
                      if niche[direction] == 0 else rng.choice(candidates))
            kept_indices.append(chosen)
            remaining.remove(chosen)
            niche[direction] += 1
        break
    return [items[i] for i in kept_indices]


def non_dominated(items: list[HasObjectives]) -> list[HasObjectives]:
    if not items:
        return []
    return [items[i] for i in fronts(items)[0]]
