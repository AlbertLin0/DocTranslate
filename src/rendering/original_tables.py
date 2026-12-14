"""Keep source table bounds inside the pinned DocVortex ORIGINAL renderer."""

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from math import isfinite
import re

from bs4 import BeautifulSoup
from docvortex.document.pdf.layout import read_layout_geometry
from docvortex.render._internal.common.html_table import (
    MAX_TABLE_COLUMNS, MAX_TABLE_ROWS, MAX_TABLE_SLOTS, HtmlTableError, _parse_span,
)
from docvortex.render._internal.pdf import original, renderer as pdf_renderer, table as pdf_table, table_layout
from docvortex.render._internal.pdf.diagnostics import report_pdf_diagnostic
from docvortex.render._internal.pdf.original import OriginalPdfRenderer
from docvortex.schema import HyperlinkSpan, TableBodyBlock, TextSpan

from table_tracks import crop_grid_tracks


def _pad_trailing_table_cells(html):
    """Represent omitted trailing cells without moving a source cell or changing its span."""
    soup = BeautifulSoup(html, "html.parser")
    roots = [table for table in soup.find_all("table") if table.find_parent("table") is None]
    if len(roots) != 1:
        return None
    root = roots[0]
    rows = [row for row in root.find_all("tr") if row.find_parent("table") is root]
    if not rows or len(rows) > MAX_TABLE_ROWS:
        return None
    occupied = [set() for _ in rows]
    for i, row in enumerate(rows):
        col = 0
        for cell in row.find_all(("td", "th"), recursive=False):
            while col in occupied[i]:
                col += 1
            try:
                row_end = i + _parse_span(cell, "rowspan")
                col_end = col + _parse_span(cell, "colspan")
            except HtmlTableError:
                return None
            if row_end > len(rows) or col_end > MAX_TABLE_COLUMNS:
                return None
            span = set(range(col, col_end))
            for row_slots in occupied[i:row_end]:
                if row_slots & span:
                    return None
                row_slots.update(span)
            col = col_end
    widths = [max(slots, default=-1) + 1 for slots in occupied]
    width = max(widths)
    if width * len(rows) > MAX_TABLE_SLOTS or any(len(slots) != end for slots, end in zip(occupied, widths)):
        return None
    if all(end == width for end in widths):
        return None
    for row, end in zip(rows, widths):
        for _ in range(end, width):
            row.append(soup.new_tag("td"))
    return str(soup)


def _fractions(edges, count):
    if not isinstance(edges, (list, tuple)) or len(edges) != count + 1:
        return ()
    if any(type(edge) not in (int, float) or not isfinite(edge) for edge in edges):
        return ()
    if edges[0] != 0 or edges[-1] != 1 or any(a >= b for a, b in zip(edges, edges[1:])):
        return ()
    return tuple(b - a for a, b in zip(edges, edges[1:]))


_FOOTNOTES = {"table_footnote", "page_footnote", "footer"}
_KEY_CELL = re.compile(
    r"(?:[A-Z]{2,3}\s*|[$€£¥฿]\s*)?[+-]?\d+(?:[.,]\d+)*%?"
    r"|(?=[A-Z0-9/.-]*\d)[A-Z0-9]+(?:[-/][A-Z0-9]+)+"
)


def _ink_region(item):
    rect = item.draw_rect or item.original_rect
    return rect[0], rect[1], rect[2], rect[1] + item.fit.height


def _separate_footnotes(blocks):
    """Move an independently located note below overlapping tables, in source order."""
    visible = [item for item in blocks if item.fit is not None and item.fit.height > 0]
    tables = [_ink_region(item) for item in visible if item.block.type in {"table_body", "table"}]
    if not tables:
        return
    occupied = [_ink_region(item) for item in visible if item.block.type not in _FOOTNOTES]
    notes = sorted((item for item in visible if item.block.type in _FOOTNOTES), key=lambda i: (i.original_rect[1], i.x))
    triggers = list(tables)
    gap = 2.0
    for note in notes:
        left, top, right, bottom = _ink_region(note)
        height = bottom - top
        # Moving a note may also displace a following note in the same column.
        if any(left < r and l < right and top < b + gap and t < bottom for l, t, r, b in triggers):
            start = top
            for _, start_y, _, end_y in sorted((r for r in occupied if left < r[2] and r[0] < right),
                                              key=lambda r: r[1]):
                if end_y + gap <= start:
                    continue
                if start + height + gap <= start_y:
                    break
                start = end_y + gap
            if start + height <= note.page_height and start > top:
                note.draw_rect = (left, start, right, start + height)
                triggers.append(note.draw_rect)
                report_pdf_diagnostic("pdf_footnote_repositioned",
                                      f"block_index={note.block.index}, top_pt={top:.2f} -> {start:.2f}", note.page_idx)
            elif start > top:
                report_pdf_diagnostic("pdf_footnote_clearance_unavailable",
                                      f"block_index={note.block.index}", note.page_idx)
        occupied.append(_ink_region(note))


@dataclass(frozen=True, slots=True)
class _SourceColumns(pdf_table.SpatialTableOptions):
    fractions: tuple = ()


def _distribute_band_slack(row_heights, indices, target_height, blank_set, font_size):
    slack = target_height - sum(row_heights[i] for i in indices)
    if slack <= 0:
        return
    band_blanks = [i for i in indices if i in blank_set]
    band_content = [i for i in indices if i not in blank_set]
    if not band_blanks:
        total = sum(row_heights[i] for i in indices)
        for i in indices:
            row_heights[i] += slack * (row_heights[i] / total if total > 0 else 1.0 / len(indices))
        return
    if not band_content:
        for i in band_blanks:
            row_heights[i] += slack / len(band_blanks)
        return

    # 1. Reserve clearance for wrapped text's last baseline.
    multiline = [i for i in band_content if row_heights[i] > 2 * font_size]
    if multiline:
        clearance = min(0.6 * font_size, slack / len(multiline))
        for i in multiline:
            row_heights[i] += clearance
        slack -= clearance * len(multiline)
    if slack <= 0:
        return

    # 2. Cap blank rows to a realistic single-line row height so they never absorb all slack.
    single_line = sorted(row_heights[i] for i in band_content if row_heights[i] <= 2.4 * font_size + 8.0)
    unit_row = single_line[len(single_line) // 2] if single_line else (1.6 * font_size + 4.0)
    blank_heavy = len(band_blanks) >= len(band_content)
    blank_cap = (1.15 if blank_heavy else 0.90) * unit_row
    blank_needs = [max(0.0, blank_cap - row_heights[i]) for i in band_blanks]
    total_need = sum(blank_needs)
    if total_need > 0:
        used = min(slack, total_need)
        for i, need in zip(band_blanks, blank_needs):
            row_heights[i] += used * need / total_need
        slack -= used
    if slack <= 0:
        return

    # 3. Distribute leftover slack across content rows; in blank-heavy forms scale uniformly after content headroom.
    if blank_heavy:
        content_cap = sum(0.8 * row_heights[i] for i in band_content)
        if content_cap > 0:
            used = min(slack, content_cap)
            total_content = sum(row_heights[i] for i in band_content)
            for i in band_content:
                row_heights[i] += used * row_heights[i] / total_content
            slack -= used
        if slack > 0:
            total_all = sum(row_heights[i] for i in indices)
            for i in indices:
                row_heights[i] += slack * (row_heights[i] / total_all if total_all > 0 else 1.0 / len(indices))
    else:
        total_content = sum(row_heights[i] for i in band_content)
        for i in band_content:
            row_heights[i] += slack * (row_heights[i] / total_content if total_content > 0 else 1.0 / len(band_content))


class _SourceTable(table_layout.SpatialTableContent):
    def __init__(self, flow, row_fractions, blank_rows, column_fractions, row_anchors=None):
        super().__init__(flow.build, flow.fallback, flow.validate, angle=flow.angle, location=flow.location,
                         page_idx=flow.page_idx, trial_key=flow.trial_key, minimum_height=flow.minimum_height)
        self.row_fractions = row_fractions
        self.row_anchors = row_anchors or {}
        self.column_fractions = column_fractions
        self.blank_rows = blank_rows

    def fork(self):
        # DocVortex forks fresh region candidates before each fit. Measured tables remain local to a fit.
        return copy(self)

    def fit(self, width, height):
        super().fit(width, height)
        if self.failure is not None or len(self.tables) != 1:
            return
        table = self.tables[0]
        rotated = self.angle in (90, 270)
        logical_height = (width if rotated else height) / self.scale
        row_heights = list(table._rowHeights)
        slack = logical_height - sum(row_heights)
        locked = False
        blank_set = set(self.blank_rows)
        if slack >= 0:
            target = [logical_height * fraction for fraction in self.row_fractions]
            if target and all(current <= wanted + 1e-7 for current, wanted in zip(row_heights, target)):
                row_heights = target
                locked = True
            elif target:
                deficits = [max(0.0, wanted - current) for current, wanted in zip(row_heights, target)]
                total = sum(deficits)
                if total:
                    row_heights = [current + slack * need / total for current, need in zip(row_heights, deficits)]
            elif self.row_anchors and slack > 0:
                anchor_keys = sorted(self.row_anchors)
                bands = [
                    (a, b, logical_height * (self.row_anchors[b] - self.row_anchors[a]))
                    for a, b in zip(anchor_keys, anchor_keys[1:])
                ]
                band_currents = [sum(row_heights[a:b]) for a, b, _ in bands]
                if all(cur <= wanted + 1e-7 for cur, (_, _, wanted) in zip(band_currents, bands)):
                    for a, b, wanted in bands:
                        _distribute_band_slack(row_heights, range(a, b), wanted, blank_set, self.font_size)
                else:
                    deficits = [max(0.0, wanted - cur) for cur, (_, _, wanted) in zip(band_currents, bands)]
                    total = sum(deficits)
                    if total > 0:
                        for (a, b, _), cur, need in zip(bands, band_currents, deficits):
                            _distribute_band_slack(
                                row_heights, range(a, b), cur + slack * need / total, blank_set, self.font_size
                            )
            elif slack > 0:
                _distribute_band_slack(row_heights, range(len(row_heights)), logical_height, blank_set, self.font_size)
            # With fixed heights ReportLab recomputes row positions but reuses _rowHeights when drawing cells.
            table._argH = table._rowHeights = row_heights
            if table._spanCmds:
                table._spanRects = {}
            _, actual_height = table.wrap(table._width, logical_height)
            self.heights = [actual_height]
            if rotated:
                self.width = actual_height * self.scale
            else:
                self.height = actual_height * self.scale
        rows = (
            "locked" if locked
            else "adjusted" if self.row_fractions
            else "anchored" if self.row_anchors
            else "adaptive"
        )
        columns = "locked" if self.column_fractions else "adaptive"
        report_pdf_diagnostic("pdf_table_tracks", f"rows={rows}, columns={columns}; {self.location}", self.page_idx)


class _OriginalRenderer(OriginalPdfRenderer):
    def _structured_table(self, block, page_idx):
        if isinstance(block.content, str):
            cleaned_html = _sanitize_pdf_text(block.content)
            if cleaned_html != block.content:
                block = block.model_copy(update={"content": cleaned_html})
        try:
            grids = self._table_content(block, block.content).grids(block.content)
        except pdf_table.PdfTableError as exc:
            padded = (_pad_trailing_table_cells(block.content)
                      if str(exc).startswith("Table occupancy is not rectangular") else None)
            if padded is None:
                return super()._structured_table(block, page_idx)
            block = block.model_copy(update={"content": padded})
            grids = self._table_content(block, padded).grids(padded)
            self._diagnostic("pdf_table_trailing_cells", "Represented omitted trailing blank cells", page_idx, block)
        flow = super()._structured_table(block, page_idx)
        if not isinstance(flow, table_layout.SpatialTableContent) or block.bbox is None or len(grids) != 1:
            return flow
        grid = grids[0]
        metadata = self.middle_json.extensions.get("mineru_table_geometry")
        page = metadata.get(str(page_idx)) if isinstance(metadata, dict) else None
        source = page.get(str(block.index)) if isinstance(page, dict) else None
        source = source if isinstance(source, dict) else {}
        rows = _fractions(source.get("row_edges"), grid.row_count)
        row_anchors = {}
        columns = _fractions(source.get("column_edges"), grid.column_count)
        missing = (0 if rows else grid.row_count, 0 if columns else grid.column_count)
        if max(missing) > 1 and (block.image_path or block.image_base64):
            asset = self._try_prepared_block_image(block, page_idx)
            if asset is not None:
                x0, y0, x1, y1 = block.bbox
                page_width, page_height = self.page_sizes[page_idx]
                width = (x1 - x0) * page_width
                height = (y1 - y0) * page_height
                if flow.angle in (90, 270):
                    width, height = height, width
                rotation = source.get("crop_rotation", 0)
                if min(width, height) > 0 and rotation in (0, 90, 180, 270):
                    crop_anchors, crop_columns = crop_grid_tracks(
                        asset.data, rotation, width / height, grid.row_count, grid.column_count, grid=grid
                    )
                    crop_rows = ()
                    if not rows and crop_anchors:
                        if len(crop_anchors) == grid.row_count + 1:
                            edges = [crop_anchors[i] for i in range(grid.row_count + 1)]
                            crop_rows = tuple(edges[i + 1] - edges[i] for i in range(grid.row_count))
                        else:
                            row_anchors = crop_anchors
                    used_cols = crop_columns if not columns else ()
                    measured_rows = len(crop_rows) or (len(row_anchors) - 1 if row_anchors else 0)
                    if measured_rows or used_cols:
                        self._diagnostic("pdf_table_crop_tracks", f"rows={measured_rows}, columns={len(used_cols)}",
                                         page_idx, block)
                    rows = rows or crop_rows
                    columns = columns or used_cols
        occupied = {row for cell in grid.cells if cell.tag.get_text(strip=True) or cell.tag.find(["img", "table"])
                    for row in range(cell.row, cell.row + cell.rowspan)}
        blank_rows = sorted(set(range(grid.row_count)) - occupied)
        if columns:
            def build(width, font_size):
                return self._html_tables(block.content, page_idx=page_idx, block=block,
                                         available_width=width, spatial=_SourceColumns(font_size, columns))
            flow.build = build
        return _SourceTable(flow, rows, blank_rows, columns, row_anchors=row_anchors)

    def _try_prepared_block_image(self, block, page_idx):
        prepared = super()._try_prepared_block_image(block, page_idx)
        if prepared is None and block.image_path and block.image_base64:
            prepared = super()._try_prepared_block_image(block.model_copy(update={"image_path": None}), page_idx)
        if prepared is not None and block.type == "image_body":
            self._diagnostic("pdf_image_ready", "Using MinerU image asset", page_idx, block)
        return prepared


@contextmanager
def _table_constraints():
    # Private integration points in DocVortex 0.7.2, scoped to this isolated ORIGINAL worker.
    native_columns, native_safe_area = pdf_table._content_column_widths, table_layout._safe_area
    native_place_tables = original.place_tables
    native_cell_widths = pdf_table._cell_widths

    def cell_widths(cell, width, style, styles, paragraph, image, depth, spatial, prepared):
        minimum, preferred = native_cell_widths(cell, width, style, styles, paragraph, image, depth, spatial, prepared)
        if spatial is not None and _KEY_CELL.fullmatch(cell.tag.get_text(" ", strip=True)):
            # Keep a small clearance for the PDF fitter's floating-point width calculations.
            minimum = max(minimum, preferred + .1)
        return minimum, preferred

    def content_widths(grid, width, styles, paragraph, image, depth, spatial, prepared):
        if not isinstance(spatial, _SourceColumns) or depth != 1 or len(spatial.fractions) != grid.column_count:
            return native_columns(grid, width, styles, paragraph, image, depth, spatial, prepared)
        # Reuse native cell measurements. A narrow source column makes the official fitter
        # reduce the font size or scale the table uniformly, keeping all column ratios.
        required = width
        for cell in grid.cells:
            fraction = sum(spatial.fractions[cell.column:cell.column + cell.colspan])
            style = styles.table_header if cell.is_header else styles.table_cell
            minimum, _ = pdf_table._cell_widths(cell, width * fraction, style, styles,
                                                paragraph, image, depth, spatial, prepared)
            required = max(required, (max(minimum, spatial.font_size) + 4) / fraction)
        return pdf_table._ColumnPlan([required * ratio for ratio in spatial.fractions], required, required)

    def safe_area(item, blocks, left, right):
        if isinstance(item.block, TableBodyBlock) and any(isinstance(flow, _SourceTable) for flow in item.flowables):
            return item.original_rect
        return native_safe_area(item, blocks, left, right)

    def place_tables(blocks, width, canvas):
        native_place_tables(blocks, width, canvas)
        _separate_footnotes(blocks)

    pdf_table._cell_widths = cell_widths
    pdf_table._content_column_widths = content_widths
    table_layout._safe_area = safe_area
    original.place_tables = place_tables
    try:
        yield
    finally:
        pdf_table._cell_widths = native_cell_widths
        pdf_table._content_column_widths = native_columns
        table_layout._safe_area = native_safe_area
        original.place_tables = native_place_tables


_XML_ILLEGAL_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")


def _sanitize_pdf_text(text):
    if not text:
        return text
    text = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
        .replace("\x85", "\n")
    )
    return _XML_ILLEGAL_CONTROL.sub("", text)


def _normalize_span_newlines(span):
    if isinstance(span, TextSpan):
        cleaned = _sanitize_pdf_text(span.content)
        if cleaned != span.content:
            return span.model_copy(update={"content": cleaned})
        return span
    if isinstance(span, HyperlinkSpan):
        return span.model_copy(update={"content": [_normalize_span_newlines(child) for child in span.content]})
    return span


@contextmanager
def preserve_paragraph_newlines():
    """Preserve explicit `\\n` line breaks across both original and reflow PDF paragraphs."""
    native_paragraph = pdf_renderer._PdfRenderer._paragraph

    def paragraph(self, spans, style, page_idx, block, *, anchor=None, preserve_newlines=True, max_width=None):
        normalized = [_normalize_span_newlines(span) for span in spans]
        return native_paragraph(
            self, normalized, style, page_idx, block,
            anchor=anchor, preserve_newlines=True, max_width=max_width,
        )

    pdf_renderer._PdfRenderer._paragraph = paragraph
    try:
        yield
    finally:
        pdf_renderer._PdfRenderer._paragraph = native_paragraph


def render_original(middle, asset_resolver):
    with preserve_paragraph_newlines(), _table_constraints():
        return _OriginalRenderer(middle, asset_resolver=asset_resolver, document_title=None,
                                 page_sizes=read_layout_geometry(middle)).render()
