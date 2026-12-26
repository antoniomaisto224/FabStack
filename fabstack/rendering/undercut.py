"""Drawing of curved etch walls and of trenches that open downwards.

Every column of a curved wall has its own thickness.  Ordering those thicknesses
like separate layers would turn the curve into a straight slope, so the scene is
solved with the flat columns only and the curve is drawn between them.
"""

import numpy as np

from fabstack.rendering.constants import FEATURE_SCALE_EXPONENT

_MIN_CURVE_COLUMNS = 6
_MAX_STEP_COLUMNS = 3


def curved_wall_spans(grid):
    """Return (first, last) column spans whose profile changes step by step."""
    grid = np.asarray(grid)
    if grid.ndim != 2 or grid.shape[1] < _MIN_CURVE_COLUMNS + 2:
        return []
    width = grid.shape[1]
    changed = np.where(np.any(grid[:, 1:] != grid[:, :-1], axis=0))[0] + 1
    edges = [0, *(int(x) for x in changed), width]
    # Neighbouring short runs with the same layers belong together: (start, end, runs).
    groups = []
    layers = None
    for start, end in zip(edges, edges[1:]):
        found = {int(value) for value in grid[:, start]}
        short = end - start <= _MAX_STEP_COLUMNS
        if short and groups and groups[-1][2] and found == layers:
            groups[-1] = (groups[-1][0], end, groups[-1][2] + 1)
        else:
            groups.append((start, end, 1 if short else 0))
        layers = found
    curved = [
        runs >= 4 and end - start >= _MIN_CURVE_COLUMNS for start, end, runs in groups
    ]
    # Where a curve runs on into a window, a few columns are left before the
    # floor. A narrow window has a curve on both sides instead: it is a floor.
    ends = [
        runs > 0 and not curved[index]
        and curved[max(0, index - 1):index + 2].count(True) == 1
        for index, (_start, _end, runs) in enumerate(groups)
    ]
    spans = []
    for (start, end, _runs), is_curved, is_end in zip(groups, curved, ends):
        if not (is_curved or is_end):
            continue
        if spans and spans[-1][1] + 1 == start:
            spans[-1] = (spans[-1][0], end - 1)
        else:
            spans.append((start, end - 1))
    # A curve needs a flat column on both sides to be drawn between.
    return [(first, last) for first, last in spans if first > 0 and last < width - 1]


def without_curved_walls(array, spans):
    """Copy the nearest flat column over each curved column."""
    result = np.array(array, copy=True)
    for first, last in spans:
        middle = (first + last + 1) // 2
        result[..., first:middle] = result[..., first - 1:first]
        result[..., middle:last + 1] = result[..., last + 1:last + 2]
    return result


def flat_scene_sources(sources):
    """The process states with every curved wall replaced by its flat neighbours."""
    result = []
    for source in sources or []:
        source = list(source)
        grid_index = 0 if len(source) < 3 else 1
        shape = np.shape(source[grid_index])
        spans = curved_wall_spans(source[grid_index])
        if spans:
            # The grid and its two role grids share the same columns.
            for index in ((0,) if len(source) < 3 else (1, 3, 5)):
                if index < len(source) and np.shape(source[index]) == shape:
                    source[index] = without_curved_walls(source[index], spans)
            # Spun layers also store how much they fill in each column.
            if len(source) >= 7 and isinstance(source[6], dict):
                source[6] = {
                    role: {
                        key: without_curved_walls(value, spans).tolist()
                        if str(key).endswith("_by_column") and len(value) == shape[-1] else value
                        for key, value in details.items()
                    } if isinstance(details, dict) else details
                    for role, details in source[6].items()
                }
        result.append(tuple(source))
    return result


def _solids(segments, void_index):
    """List a column's solid layers from the bottom up, with their um and rows."""
    layers = []
    seen = {}
    previous = None
    for segment in reversed(segments):
        material = int(segment.get("material", void_index))
        if material == int(void_index):
            if float(segment.get("height_um", 0.0)) > 1e-12:
                previous = None
            continue
        kind = (material, int(segment.get("structural_body_id", 0) or 0))
        if kind != previous:
            seen[kind] = seen.get(kind, 0) + 1
            layers.append({
                "key": (*kind, seen[kind]), "um": 0.0, "rows": 0, "pieces": [],
                "body": bool(segment.get("is_structural_body", False))
                or bool(segment.get("is_substrate_core", False)),
            })
        previous = kind
        layers[-1]["um"] += float(segment.get("height_um", 0.0))
        layers[-1]["rows"] += max(0, int(segment.get("target_rows", 0)))
        layers[-1]["pieces"].append(segment)
    return layers


def _below_top(segments, void_index):
    """Everything from the top layer down, including enclosed empty space."""
    for index, segment in enumerate(segments):
        if int(segment.get("material", void_index)) != int(void_index):
            return segments[index:]
    return []


def _height_um(segments):
    return round(sum(float(segment.get("height_um", 0.0)) for segment in segments), 6)


def _headroom(segments, void_index):
    """Rows of empty space above the top layer."""
    rows = 0
    for segment in segments:
        if int(segment.get("material", void_index)) != int(void_index):
            break
        rows += max(0, int(segment.get("target_rows", 0)))
    return rows


def _set_rows(pieces, rows):
    """Share rows over the pieces of one run, by physical height."""
    total = sum(float(piece.get("height_um", 0.0)) for piece in pieces)
    used = 0
    for index, piece in enumerate(pieces):
        if index == len(pieces) - 1 or total <= 0.0:
            share = rows - used
        else:
            share = min(rows - used, int(round(rows * float(piece["height_um"]) / total)))
        piece["target_rows"] = int(max(0, share))
        used += int(max(0, share))
        if total <= 0.0:
            break


def _curve_rows(solid, references):
    """Rows of a layer, between the flat columns that have the same layer."""
    power = float(FEATURE_SCALE_EXPONENT)
    top_um = max(um for um, _rows in references)

    def position(um):
        # A body is drawn by what was removed, a film by what is left.
        return -max(0.0, top_um - um) ** power if solid["body"] else max(0.0, um) ** power

    points = {}
    for um, rows in references:
        points.setdefault(position(um), rows)
    where = sorted(points)
    return int(round(float(np.interp(position(solid["um"]), where, [points[at] for at in where]))))


def level_open_undersides(columns, void_index):
    """Keep a flipped wafer flat above the trenches that now open downwards."""
    def is_void(segment):
        return int(segment.get("material", void_index)) == int(void_index)

    def below_top(segments):
        return _below_top(segments, void_index)

    height = _height_um

    def rows(segments):
        return sum(max(0, int(segment.get("target_rows", 0))) for segment in segments)

    supported = {}
    for segments in columns:
        stack = below_top(segments)
        if stack and not is_void(stack[-1]):
            supported[height(stack)] = max(supported.get(height(stack), 0), rows(stack))
    for segments in columns:
        stack = below_top(segments)
        if stack and is_void(stack[-1]) and height(stack) in supported:
            missing = supported[height(stack)] - rows(stack)
            stack[-1]["target_rows"] = max(1, int(stack[-1]["target_rows"]) + missing)


def draw_curved_walls(columns, spans, void_index):
    """Give the columns of each curved wall a smooth height, in place."""
    curved = {x for first, last in spans for x in range(first, last + 1)}
    # The tallest flat column of each kind of stack, such as nitride on silicon.
    tallest = {}
    fullest = {}
    for x, segments in enumerate(columns):
        if x in curved or (x and x - 1 not in curved and segments == columns[x - 1]):
            continue
        solids = _solids(segments, void_index)
        for solid in solids:
            # The layer where nothing has been removed from it.
            if solid["um"] > fullest.get(solid["key"], (0.0, 0))[0]:
                fullest[solid["key"]] = (solid["um"], solid["rows"])
        order = tuple(solid["key"] for solid in solids)
        um = sum(solid["um"] for solid in solids)
        if order not in tallest or um > tallest[order][0]:
            tallest[order] = (um, solids, segments)
    for first, last in spans:
        if last + 1 >= len(columns):
            continue
        sides = [_solids(columns[x], void_index) for x in (first - 1, last + 1)]
        flat_top, other_top = (
            _height_um(_below_top(columns[x], void_index)) for x in (first - 1, last + 1)
        )
        flat_top = flat_top if flat_top == other_top else None
        for x in range(first, last + 1):
            segments = columns[x]
            solids = _solids(segments, void_index)
            order = tuple(solid["key"] for solid in solids)
            if order not in tallest:
                continue
            _um, same_solids, full_segments = tallest[order]
            for solid, same in zip(solids, same_solids):
                references = [(same["um"], same["rows"]), fullest[solid["key"]]]
                for side in sides:
                    # The layer may be etched away completely on one side.
                    match = next((s for s in side if s["key"] == solid["key"]), None)
                    references.append((match["um"], match["rows"]) if match else (0.0, 0))
                _set_rows(solid["pieces"], _curve_rows(solid, references))
            total = sum(max(0, int(segment.get("target_rows", 0))) for segment in full_segments)
            headroom = _headroom(full_segments, void_index)

            voids = [
                (i, segment) for i, segment in enumerate(segments)
                if int(segment.get("material", void_index)) == int(void_index)
            ]
            space = total - sum(
                max(0, int(segment.get("target_rows", 0)))
                for segment in segments
                if int(segment.get("material", void_index)) != int(void_index)
            )
            first_solid = next(
                (i for i, segment in enumerate(segments)
                 if int(segment.get("material", void_index)) != int(void_index)),
                len(segments),
            )
            above = [segment for i, segment in voids if i < first_solid]
            below = [segment for i, segment in voids if i > first_solid]
            level = not below and flat_top == _height_um(_below_top(segments, void_index))
            if level and solids and not solids[-1]["body"]:
                # Spun resist fills the curve and stays flat on top.
                missing = space - headroom
                rows = sum(int(piece["target_rows"]) for piece in solids[-1]["pieces"])
                _set_rows(solids[-1]["pieces"], max(1, rows + missing))
                space -= missing
            if below and above:
                _set_rows(above, min(headroom, max(0, space)))
                space -= min(headroom, max(0, space))
            if below or above:
                _set_rows(below or above, max(0, space))


__all__ = [
    "curved_wall_spans",
    "draw_curved_walls",
    "flat_scene_sources",
    "level_open_undersides",
    "without_curved_walls",
]
