"""Measure table grid tracks from an existing MinerU table crop."""

from io import BytesIO

import numpy as np
from PIL import Image


def _run_open_1d(mask, width):
    """Keep only contiguous dark runs of at least `width` samples along axis=1."""
    if width <= 1 or mask.shape[1] < width or mask.shape[0] == 0:
        return mask
    rows, n = mask.shape
    prefix = np.zeros((rows, n + 1), dtype=np.int32)
    np.cumsum(mask, axis=1, out=prefix[:, 1:])
    eroded = (prefix[:, width:] - prefix[:, :-width]) == width
    m = eroded.shape[1]
    eroded_prefix = np.zeros((rows, m + 1), dtype=np.int32)
    np.cumsum(eroded, axis=1, out=eroded_prefix[:, 1:])
    idx = np.arange(n)
    lo = np.maximum(0, idx - width + 1)
    hi = np.minimum(idx + 1, m)
    return (eroded_prefix[:, hi] - eroded_prefix[:, lo]) > 0


def _line_score(pixels, margin_frac=0.04, min_candidate=0.45):
    """Score horizontal dark lines in `pixels`, tolerating slight scan skew."""
    size, span = pixels.shape
    if size < 4 or span < 12:
        return np.zeros(size)
    dark = pixels < 195
    dark[1:] |= dark[:-1].copy()
    n_samples = min(180, span)
    across = np.linspace(margin_frac * span, (1.0 - margin_frac) * span, n_samples, dtype=int)
    along = np.arange(size)[:, None]
    run_width = max(4, min(12, n_samples // 14))
    score = np.zeros(size)
    # Project long continuous strokes at slight tilts so scan skew does not hide a separator,
    # while disconnected text strokes and diagonal pen slashes are filtered out.
    for slope in np.linspace(-0.025, 0.025, 25):
        offset = np.rint((across - span / 2) * slope).astype(int)
        samples = dark[(along + offset).clip(0, size - 1), across]
        # Skip 1D morphological opening on rows whose raw coverage cannot possibly pass any line threshold.
        raw_mean = samples.mean(axis=1)
        active = np.flatnonzero(raw_mean >= min_candidate)
        if not active.size:
            continue
        filtered = _run_open_1d(samples[active], run_width)
        score[active] = np.maximum(score[active], filtered.mean(axis=1))
    return score


def _peaks(score, threshold, lo, hi):
    if hi <= lo:
        return []
    clipped = score.copy()
    clipped[:lo] = 0
    clipped[hi:] = 0
    hits = np.flatnonzero(clipped >= threshold)
    if not hits.size:
        return []
    bands = np.split(hits, np.flatnonzero(np.diff(hits) > 3) + 1)
    return [int(band[np.argmax(clipped[band])]) for band in bands if band.size]


def _consistent_peaks(score, thresholds, lo, hi, expected):
    if expected <= 0:
        return None
    matched = None
    for coverage in thresholds:
        found = _peaks(score, coverage, lo, hi)
        if len(found) != expected:
            return None
        if matched is not None and any(abs(a - b) > 2 for a, b in zip(matched, found)):
            return None
        matched = found
    return matched


def _outer_bounds(score, count):
    """Detect outer table border lines near the crop edges so they are not counted as dividers."""
    size = score.shape[0]
    limit = min(max(8, round(size * 0.035)), max(3, size // (3 * max(count, 2))))
    start_peaks = _peaks(score, 0.60, 0, limit + 1)
    end_peaks = _peaks(score, 0.60, max(0, size - 1 - limit), size)
    start = start_peaks[0] if start_peaks else 0
    end = end_peaks[-1] if end_peaks else size
    if end - start < max(5 * max(count, 1), round(size * 0.80)):
        return 0, size
    return start, end


def _boundary_spans(grid, row_count, column_count):
    if grid is not None and grid.row_count == row_count and grid.column_count == column_count:
        owner = [[None] * column_count for _ in range(row_count)]
        for idx, cell in enumerate(grid.cells):
            for r in range(cell.row, cell.row + cell.rowspan):
                for c in range(cell.column, cell.column + cell.colspan):
                    owner[r][c] = idx
        h_cols = {
            r: tuple(c for c in range(column_count) if owner[r - 1][c] != owner[r][c])
            for r in range(1, row_count)
        }
        v_rows = {
            c: tuple(r for r in range(row_count) if owner[r][c - 1] != owner[r][c])
            for c in range(1, column_count)
        }
        return h_cols, v_rows
    h_cols = {r: tuple(range(column_count)) for r in range(1, row_count)}
    v_rows = {c: tuple(range(row_count)) for c in range(1, column_count)}
    return h_cols, v_rows


def _contiguous_runs(indices):
    if not indices:
        return ()
    runs = []
    start = prev = indices[0]
    for item in indices[1:]:
        if item == prev + 1:
            prev = item
        else:
            runs.append((start, prev + 1))
            start = prev = item
    runs.append((start, prev + 1))
    return tuple(runs)


def _resolve_intervals(indices, other_pos):
    intervals = []
    for start, end in _contiguous_runs(indices):
        if start in other_pos and end in other_pos and other_pos[end] - other_pos[start] >= 12:
            intervals.append((other_pos[start], other_pos[end]))
    return tuple(intervals)


def _match_global(score, size, count, full_indices):
    if count < 2:
        return {}
    border = max(4, round(size * 0.018))
    lo, hi = border, size - border
    # First check if all internal dividers are visible at full-span thresholds.
    all_peaks = _consistent_peaks(score, (0.55, 0.68), lo, hi, count - 1)
    if all_peaks is not None:
        gaps = np.diff([0, *all_peaks, size])
        if gaps.min() >= 4:
            return {idx: pos for idx, pos in enumerate(all_peaks, 1)}
    # Otherwise lock the full-span anchor dividers defined by the HTML grid.
    if full_indices and len(full_indices) < count - 1:
        for pair in ((0.82, 0.74), (0.74, 0.68)):
            anchors = _consistent_peaks(score, pair, lo, hi, len(full_indices))
            if anchors is not None:
                gaps = np.diff([0, *anchors, size])
                if gaps.min() >= 4:
                    return {idx: pos for idx, pos in zip(full_indices, anchors)}
    return {}


def _fill_partial(work, count, axis_pos, other_pos, boundary_spans):
    """Detect partial dividers inside already-locked intervals along the perpendicular axis."""
    if count < 2 or len(axis_pos) >= count + 1:
        return False
    changed = False
    known = sorted(axis_pos)
    for idx_lo, idx_hi in zip(known, known[1:]):
        if idx_hi - idx_lo <= 1:
            continue
        a_lo, a_hi = axis_pos[idx_lo], axis_pos[idx_hi]
        band_size = a_hi - a_lo
        if band_size < 5 * (idx_hi - idx_lo):
            continue
        # Group missing boundaries in this band by their resolved perpendicular pixel intervals.
        groups = {}
        for idx in range(idx_lo + 1, idx_hi):
            intervals = _resolve_intervals(boundary_spans.get(idx, ()), other_pos)
            if intervals:
                groups.setdefault(intervals, []).append(idx)
        candidates = {}
        for intervals, members in groups.items():
            slices = [work[a_lo:a_hi, o_lo:o_hi] for o_lo, o_hi in intervals]
            sub = slices[0] if len(slices) == 1 else np.concatenate(slices, axis=1)
            if sub.shape[1] < 20:
                continue
            sub_score = _line_score(sub)
            margin = max(4, round(band_size * 0.025))
            found = _consistent_peaks(sub_score, (0.58, 0.72), margin, band_size - margin, len(members))
            if found is not None:
                for member, rel_pos in zip(members, found):
                    candidates[member] = a_lo + rel_pos
        if not candidates:
            continue
        # Commit only if strictly monotonic with respect to enclosing bounds and minimum 4px gaps.
        ordered = sorted([(idx_lo, a_lo), *candidates.items(), (idx_hi, a_hi)])
        if all(b_pos - a_pos >= 4 for (_, a_pos), (_, b_pos) in zip(ordered, ordered[1:])):
            for member, pos in candidates.items():
                axis_pos[member] = pos
            changed = True
    return changed


def _axis_anchors(pos_map, count, size):
    if count < 2 or size <= 0 or len(pos_map) <= 2:
        return {}
    ordered = sorted(pos_map.items())
    if ordered[0] != (0, 0) or ordered[-1] != (count, size):
        return {}
    if any(b_pos - a_pos < 4 for (_, a_pos), (_, b_pos) in zip(ordered, ordered[1:])):
        return {}
    return {idx: float(pos / size) for idx, pos in ordered}


def _anchors_to_fractions(anchors, count):
    if count < 2 or len(anchors) != count + 1:
        return ()
    edges = [anchors[i] for i in range(count + 1)]
    return tuple(edges[i + 1] - edges[i] for i in range(count))


def _measure_pixels(pixels, row_count, column_count, grid=None):
    height, width = pixels.shape
    if (row_count < 2 and column_count < 2) or height < 10 or width < 10:
        return {}, {}

    h_raw = _line_score(pixels)
    v_raw = _line_score(pixels.T)
    y0, y1 = _outer_bounds(h_raw, max(row_count, 2))
    x0, x1 = _outer_bounds(v_raw, max(column_count, 2))
    work = pixels[y0:y1, x0:x1]
    work_h, work_w = work.shape

    h_cols, v_rows = _boundary_spans(grid, max(row_count, 1), max(column_count, 1))
    h_full = [r for r in range(1, row_count) if len(h_cols.get(r, ())) == column_count] if row_count >= 2 else []
    v_full = [c for c in range(1, column_count) if len(v_rows.get(c, ())) == row_count] if column_count >= 2 else []

    row_pos = {0: 0, row_count: work_h} if row_count >= 2 else {}
    col_pos = {0: 0, column_count: work_w} if column_count >= 2 else {}

    # Reuse the already-computed full-axis scores (sliced to the outer frame) instead of rescanning.
    if row_count >= 2 and work_h >= 5 * row_count and work_w >= 40:
        row_pos.update(_match_global(h_raw[y0:y1], work_h, row_count, h_full))
    if column_count >= 2 and work_w >= 5 * column_count and work_h >= 40:
        col_pos.update(_match_global(v_raw[x0:x1], work_w, column_count, v_full))

    if grid is not None and row_count >= 2 and column_count >= 2:
        for _ in range(3):
            updated = False
            if _fill_partial(work, row_count, row_pos, col_pos, h_cols):
                updated = True
            if _fill_partial(work.T, column_count, col_pos, row_pos, v_rows):
                updated = True
            if not updated:
                break

    row_anchors = _axis_anchors(row_pos, row_count, work_h)
    col_anchors = _axis_anchors(col_pos, column_count, work_w)
    return row_anchors, col_anchors


def _load_crop_pixels(data, rotation, aspect):
    with Image.open(BytesIO(data)) as image:
        width, height = image.size
        if rotation in (90, 270):
            width, height = height, width
        if not 0.9 * aspect <= width / height <= 1.1 * aspect:
            return None
        image.thumbnail((1280, 1280))
        return np.asarray(image.convert("L").rotate(rotation, expand=True))


def crop_grid_tracks(data, rotation, aspect, row_count, column_count, grid=None):
    """Return `(row_anchors, column_fractions)` using HTML span topology when available.

    `row_anchors` maps locked row boundary indices (including 0 and row_count) to [0, 1] positions;
    it is empty if no internal row boundaries were confidently detected.
    `column_fractions` is populated only when all column boundaries are confidently detected.
    """
    pixels = _load_crop_pixels(data, rotation, aspect)
    if pixels is None:
        return {}, ()
    row_anchors, col_anchors = _measure_pixels(pixels, row_count, column_count, grid=grid)
    return row_anchors, _anchors_to_fractions(col_anchors, column_count)


def crop_tracks(data, rotation, aspect, row_count, column_count, grid=None):
    """Return independent complete row and column fractions for axes that match the HTML."""
    row_anchors, col_fractions = crop_grid_tracks(data, rotation, aspect, row_count, column_count, grid=grid)
    return _anchors_to_fractions(row_anchors, row_count), col_fractions
