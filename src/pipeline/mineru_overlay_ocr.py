"""Map MinerU OCR coordinates from scan copies back onto the original pages."""

from dataclasses import dataclass
import json
from math import isfinite
import re

import cv2
import numpy as np
from PIL import Image
import pymupdf as fitz

from src.rendering.image_overlay import _protected_ink
from src.schemas.bbox import BBox


_THAI = re.compile(r"[ก-ฮ]")
_MIXED = re.compile(r"[A-Za-z0-9\u3400-\u9fff]|\.{2,}")
_SHEET_WIDTH = 900
_SHEET_ROWS = 15
_ROW_HEIGHT = 84


@dataclass(frozen=True)
class _Crop:
    page: int
    rect: tuple[int, int, int, int]
    size: tuple[int, int]
    margin: int = 0

    def on_source(self, bounds, rendered_size):
        left, top, right, bottom = self.rect
        width, height = self.size
        crop_size = (right - left, bottom - top)
        offsets = (left, top)
        scale = (
            (crop_size[0] + 2 * self.margin) / rendered_size[0],
            (crop_size[1] + 2 * self.margin) / rendered_size[1],
        )
        coordinates = [
            value * scale[i % 2] - self.margin for i, value in enumerate(bounds)
        ]
        tolerance = 3
        if ((left > 0 and coordinates[0] < tolerance)
                or (top > 0 and coordinates[1] < tolerance)
                or (right < width and coordinates[2] > crop_size[0] - tolerance)
                or (bottom < height and coordinates[3] > crop_size[1] - tolerance)):
            return None
        return [
            min(1., max(0., (value + offsets[i % 2]) / self.size[i % 2]))
            for i, value in enumerate(coordinates)
        ]


@dataclass(frozen=True)
class _SheetRow:
    crop: _Crop
    rect: tuple[int, int, int, int]

    def on_source(self, box):
        x0, y0, x1, y1 = self.rect
        left, top, right, bottom = box
        if not (y0 <= (top + bottom) / 2 <= y1 and x0 <= (left + right) / 2 <= x1):
            return None
        left_hit, top_hit = max(x0, left), max(y0, top)
        right_hit, bottom_hit = min(x1, right), min(y1, bottom)
        intersection = (right_hit - left_hit) * (bottom_hit - top_hit)
        if intersection < (right - left) * (bottom - top) * .60:
            return None
        a, b, c, d = self.crop.rect
        width, height = self.crop.size
        sx, sy = (c - a) / (x1 - x0), (d - b) / (y1 - y0)
        return ((a + (left_hit - x0) * sx) / width, (b + (top_hit - y0) * sy) / height,
                (a + (right_hit - x0) * sx) / width, (b + (bottom_hit - y0) * sy) / height)


def _deskew(gray, rules):
    height, width = gray.shape
    length = max(120, width // 4)
    lines = cv2.HoughLinesP(rules.astype(np.uint8), 1, np.pi / 720, 90, minLineLength=length, maxLineGap=12)
    if lines is None:
        return None
    vectors = lines.reshape(-1, 4).astype(float)
    dx = vectors[:, 2] - vectors[:, 0]
    dy = vectors[:, 3] - vectors[:, 1]
    horizontal = (dx >= length) & (np.abs(dy) <= dx * .045)
    if horizontal.sum() < 2:
        return None
    angles = np.degrees(np.arctan2(dy[horizontal], dx[horizontal]))
    angle = float(np.median(angles))
    if abs(angle) < .25 or np.median(np.abs(angles - angle)) > .42:
        return None
    return cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.)


def _scan_for_ocr(path):
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    colored, rules = _protected_ink(rgb, gray)
    cleaned = cv2.inpaint(gray, rules.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    paper = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((23, 23), np.uint8))
    ink = (cv2.subtract(paper, cleaned) > 36) & ~colored & ~rules
    transform = _deskew(gray, rules)
    if transform is None:
        return cleaned, ink, None
    size = gray.shape[::-1]
    cleaned = cv2.warpAffine(cleaned, transform, size, borderValue=int(np.median(cleaned)))
    ink = cv2.warpAffine(ink.astype(np.uint8), transform, size, flags=cv2.INTER_NEAREST) != 0
    return cleaned, ink, cv2.invertAffineTransform(transform)


def _write_page(pdf, pixels):
    height, width = pixels.shape
    page = pdf.new_page(width=width * .75, height=height * .75)
    pixmap = fitz.Pixmap(fitz.csGRAY, width, height, pixels.tobytes(), False)
    page.insert_image(page.rect, pixmap=pixmap)


def _ordered_pages(response, page_count):
    try:
        document = next(iter(response["results"].values()))
        output = document["model_output"]
        pages = json.loads(output) if isinstance(output, str) else output
        ordered = {page["page_info"]["page_no"]: page for page in pages}
        if len(pages) != page_count or set(ordered) != set(range(page_count)):
            raise ValueError("OCR 页数不一致")
    except (AttributeError, KeyError, StopIteration, TypeError, ValueError) as exc:
        raise ValueError("内网 MinerU 未返回完整的 OCR 坐标") from exc
    return [ordered[i] for i in range(page_count)]


def _detections(page):
    for detection in page["layout_dets"]:
        if detection.get("label") != "ocr_text":
            continue
        text = detection.get("text", "").strip()
        box = detection.get("bbox", ())
        if text and len(box) == 4 and all(isfinite(value) for value in box):
            yield text, float(detection.get("score", 0)), box


def _page_size(page):
    info = page["page_info"]
    size = info["width"], info["height"]
    if min(size) <= 0:
        raise ValueError("内网 MinerU 返回了无效的 OCR 页面尺寸")
    return size


def _region(text, confidence, box):
    if box is None:
        return None
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return None
    return dict(text=text, confidence=confidence, quad=[[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def _page_regions(pages, crops):
    result = []
    for page, crop in zip(pages, crops):
        size = _page_size(page)
        mapped = [_region(text, score, crop.on_source(box, size)) for text, score, box in _detections(page)]
        result.append([region for region in mapped if region])
    return result


def _read_ocr(response, crops):
    return _page_regions(_ordered_pages(response, len(crops)), crops)


def _box(region):
    first, _, third, _ = region["quad"]
    return BBox.from_sequence((*first, *third))


def _mixed_thai(region):
    text = region["text"]
    return _THAI.search(text) is not None and _MIXED.search(text) is not None


def _glyph_height(ink):
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    width, height, area = stats[1:, 2:].T
    shapes = (area >= 8) & (width >= 2) & (height >= 5) & (height <= ink.shape[0] * .05) & (width < height * 4)
    return max(7, round(float(np.percentile(height[shapes], 70)))) if shapes.any() else 8


def _missing_crops(scans, pages, refine_thai):
    crops = []
    for index, ((gray, ink, _), regions) in enumerate(zip(scans, pages)):
        height, width = ink.shape
        covered = np.zeros_like(ink)
        for region in regions:
            if region["confidence"] < .72 or (refine_thai and _mixed_thai(region)):
                continue
            x0, y0, x1, y1 = _box(region).scale(width, height).as_int_tuple()
            covered[y0:y1, x0:x1] = True
        strong = ink & (gray < np.percentile(gray, 85) - 54)
        glyph = _glyph_height(strong)
        horizontal = max(5, round(glyph * (.49 if refine_thai else .70)) + 2)
        grouping = cv2.dilate(strong.astype(np.uint8), np.ones((max(2, glyph // 5), horizontal), np.uint8))
        _, _, groups, _ = cv2.connectedComponentsWithStats(grouping)
        chosen = []
        for left, top, w, h, _ in groups[1:]:
            if not (glyph * .50 <= h <= glyph * 3.1 and w >= glyph * 1.4):
                continue
            area = np.s_[top:top + h, left:left + w]
            needed = np.count_nonzero(strong[area] & ~covered[area])
            if needed < max(20, np.count_nonzero(strong[area]) * .31):
                continue
            margin = max(4, glyph // 3)
            rect = (max(0, left - margin), max(0, top - margin),
                    min(width, left + w + margin), min(height, top + h + margin))
            chosen.append(_Crop(index, rect, (width, height)))
        crops.extend(sorted(chosen, key=lambda crop: (crop.rect[1], crop.rect[0]))[:150])
    return crops


def _make_sheets(scans, crops, path):
    sheets = []
    with fitz.open() as pdf:
        for start in range(0, len(crops), _SHEET_ROWS):
            batch = crops[start:start + _SHEET_ROWS]
            canvas = np.full((max(650, 62 + len(batch) * _ROW_HEIGHT), _SHEET_WIDTH), 255, dtype=np.uint8)
            rows = []
            for index, crop in enumerate(batch):
                left, top, right, bottom = crop.rect
                pixels = scans[crop.page][0][top:bottom, left:right]
                paper = cv2.morphologyEx(pixels, cv2.MORPH_CLOSE, np.ones((23, 23), np.uint8))
                norm = 255 - np.minimum(255, cv2.subtract(paper, pixels).astype(np.float32) * 1.55).astype(np.uint8)
                scale = min(49 / pixels.shape[0], (_SHEET_WIDTH - 125) / pixels.shape[1])
                w, h = max(1, round(pixels.shape[1] * scale)), max(1, round(pixels.shape[0] * scale))
                x, y = 60, 34 + index * _ROW_HEIGHT
                canvas[y:y + h, x:x + w] = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)
                rows.append(_SheetRow(crop, (x, y, x + w, y + h)))
            _write_page(pdf, canvas)
            sheets.append((tuple(canvas.shape[::-1]), rows))
        pdf.save(path, deflate=True)
    return sheets


def _sheet_regions(pages, sheets):
    additions = []
    for page, (size, rows) in zip(pages, sheets):
        output_size = _page_size(page)
        scale = size[0] / output_size[0], size[1] / output_size[1]
        for text, score, box in _detections(page):
            pixels = [value * scale[i % 2] for i, value in enumerate(box)]
            for row in rows:
                mapped = row.on_source(pixels)
                region = _region(text, score, mapped)
                if region:
                    additions.append((row.crop.page, region))
                    break
    return additions


def _merge_regions(pages, additions, prefer_clean_thai=False):
    positions = [[_box(region) for region in regions] for regions in pages]
    for page, region in additions:
        boxes = positions[page]
        bbox = _box(region)
        conflicts = [i for i, other in enumerate(boxes)
                     if (overlap := bbox.intersection(other)) and overlap.area > .48 * min(bbox.area, other.area)]
        if conflicts:
            if not (prefer_clean_thai and _THAI.search(region["text"]) and not _mixed_thai(region)
                    and region["confidence"] >= .73 and all(_mixed_thai(pages[page][i]) for i in conflicts)):
                continue
            for i in reversed(conflicts):
                del pages[page][i]
                del boxes[i]
        pages[page].append(region)
        boxes.append(bbox)


def _restore_quads(pages, scans):
    for regions, (gray, _, inverse) in zip(pages, scans):
        if inverse is None:
            continue
        size = gray.shape[::-1]
        for region in regions:
            pixels = np.asarray(region["quad"], dtype=np.float64) * size
            original = cv2.transform(pixels[None], inverse)[0] / size
            region["quad"] = np.clip(original, 0, 1).tolist()


def recognize_scans(images, folder, parser, source_lang, protect_chinese):
    scans = [_scan_for_ocr(path) for path in images]
    full = []
    source = folder / "ocr_pages.pdf"
    with fitz.open() as pdf:
        for index, (gray, _, _) in enumerate(scans):
            height, width = gray.shape
            _write_page(pdf, gray)
            full.append(_Crop(index, (0, 0, width, height), (width, height)))
        pdf.save(source, deflate=True)
    pages = _read_ocr(parser.parse_ocr(source, source_lang=source_lang), full)
    missing = _missing_crops(scans, pages, protect_chinese)
    sheets = []
    if missing:
        sheet_file = folder / "ocr_lines.pdf"
        sheets = _make_sheets(scans, missing, sheet_file)
        detections = _ordered_pages(parser.parse_ocr(sheet_file, source_lang=source_lang), len(sheets))
        _merge_regions(pages, _sheet_regions(detections, sheets), protect_chinese)

    references = [[] for _ in pages]
    if protect_chinese:
        reference_input = source
        if sheets:
            reference_input = folder / "ocr_chinese.pdf"
            with fitz.open(source) as doc, fitz.open(sheet_file) as supplement:
                doc.insert_pdf(supplement)
                doc.save(reference_input, deflate=True)
        raw = _ordered_pages(parser.parse_ocr(reference_input, source_lang="zh"), len(full) + len(sheets))
        references = _page_regions(raw[:len(full)], full)
        _merge_regions(references, _sheet_regions(raw[len(full):], sheets))
    _restore_quads(pages, scans)
    _restore_quads(references, scans)
    return pages, references
