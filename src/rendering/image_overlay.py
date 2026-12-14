"""Erase the original ink locally, then composite translated glyphs on the scan."""

from io import BytesIO
from pathlib import Path
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pymupdf as fitz


_BUNDLED_FONT = Path(__file__).resolve().parents[2] / "assets" / "fonts" / "GoNotoCurrent-Regular.ttf"
_SYSTEM_FONT = Path("/Library/Fonts/Arial Unicode.ttf")


def _sanitize_overlay_text(text):
    """Strip control chars and paragraph separators so single-line Pillow/libraqm layout won't fail."""
    cleaned = []
    for ch in text or "":
        code = ord(ch)
        if 0xD800 <= code <= 0xDFFF or ch == "\x00":
            continue
        if ch in ("\r", "\n", "\t", "\u2028", "\u2029", "\x85") or unicodedata.bidirectional(ch) == "B":
            cleaned.append(" ")
        elif unicodedata.category(ch) == "Cc":
            continue
        else:
            cleaned.append(ch)
    return " ".join("".join(cleaned).split())


def _resolve_overlay_font(configured=None, *, system_font=_SYSTEM_FONT, bundled_font=_BUNDLED_FONT):
    if configured:
        return str(configured)
    if system_font.is_file():
        return str(system_font)
    if bundled_font.is_file():
        return str(bundled_font)
    return None


class OverlayFont:
    def __init__(self, configured=None):
        self.path = _resolve_overlay_font(configured)
        self.buffer = None if self.path else fitz.Font("cjk").buffer
        self.fonts = {}
        self._basic_fonts = {}

    def at(self, size, *, basic=False):
        cache = self._basic_fonts if basic else self.fonts
        if size not in cache:
            kwargs = {"layout_engine": ImageFont.Layout.BASIC} if basic and hasattr(ImageFont, "Layout") else {}
            cache[size] = ImageFont.truetype(self.path or BytesIO(self.buffer), size, **kwargs)
        return cache[size]


def _dotted_rules(dark):
    height, width = dark.shape
    _, components, stats, _ = cv2.connectedComponentsWithStats(dark)
    side = max(4, round(min(width, height) * .0045))
    dot_width, dot_height, area = stats[:, 2], stats[:, 3], stats[:, 4]
    compact = ((dot_width >= 2) & (dot_height >= 2) & (dot_width <= side) & (dot_height <= side)
               & (area >= 6) & (dot_width >= dot_height * .65) & (dot_height >= dot_width * .65))
    compact[0] = False
    dots = compact[components].astype(np.uint8)
    joined = cv2.morphologyEx(dots, cv2.MORPH_CLOSE, np.ones((1, max(4, round(width * .004))), np.uint8))
    return cv2.morphologyEx(joined, cv2.MORPH_OPEN, np.ones((1, max(48, round(width * .028))), np.uint8))


def _checkboxes(dark):
    image_height, image_width = dark.shape
    contours, hierarchy = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    result = np.zeros_like(dark)
    if hierarchy is None:
        return result
    for index, contour in enumerate(contours):
        hole = hierarchy[0, index, 2]
        if hole < 0:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if not (max(12, image_width * .008) <= width <= max(28, image_width * .065)
                and max(10, image_height * .008) <= height <= max(28, image_height * .060)
                and .56 <= width / height <= 2.1):
            continue
        polygon = cv2.approxPolyDP(contour, cv2.arcLength(contour, True) * .035, True)
        holes = np.flatnonzero(hierarchy[0, :, 3] == index)
        hole_area = sum(cv2.contourArea(contours[child]) for child in holes)
        if (len(polygon) == 4 and cv2.isContourConvex(polygon)
                and cv2.contourArea(polygon) >= width * height * .76
                and hole_area >= width * height * .39):
            cv2.rectangle(result, (x - 1, y - 1), (x + width, y + height), 255, cv2.FILLED)
    return result


def _protected_ink(pixels, gray, *, protect_leaders=False):
    height, width = gray.shape
    blue, green, red = (pixels[:, :, i].astype(np.int16) for i in (2, 1, 0))
    colored = ((blue > red + 13) & (blue > green + 5)) | ((red > green + 55) & (red > blue + 34))
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 21, 11)
    horizontal = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, max(23, round(width * .035))), np.uint8))
    vertical = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((max(23, round(height * .035)), 1), np.uint8))
    rules = cv2.bitwise_or(horizontal, vertical)
    if protect_leaders:
        rules[_dotted_rules(dark) != 0] = 255
        rules[_checkboxes(dark) != 0] = 255
    # A scan can have slightly sloped rules that a horizontal kernel would miss.
    min_length = max(55, round(min(height, width) * .065))
    lines = cv2.HoughLinesP(dark, 1, np.pi / 360, 42, minLineLength=min_length, maxLineGap=2)
    if lines is not None:
        for x0, y0, x1, y1 in lines.reshape(-1, 4):
            dx, dy = abs(x1 - x0), abs(y1 - y0)
            short, long = min(dx, dy), max(dx, dy)
            # Straight rules are already traced by the directional openings.
            # A second Hough trace can widen short underlines into the old glyphs.
            if short <= .09 * long and (not protect_leaders or short > max(1, long * .003)):
                cv2.line(rules, (x0, y0), (x1, y1), 255, 2)
    rules = cv2.dilate(rules, np.ones((3, 3), np.uint8))
    return colored, rules != 0


def _font_at(fonts, size, *, basic=False):
    if basic:
        try:
            return fonts.at(size, basic=True)
        except TypeError:
            return fonts.at(size)
    return fonts.at(size)


def _measure_text(draw, text, fonts, size, *, basic=False):
    font = _font_at(fonts, size, basic=basic)
    try:
        return font, draw.textbbox((0, 0), text, font=font), basic
    except RuntimeError:
        if basic:
            raise
        fallback = _font_at(fonts, size, basic=True)
        return fallback, draw.textbbox((0, 0), text, font=fallback), True


def _glyphs(text, width, height, y_center, ink_height, fonts, centered, left_anchor):
    text = _sanitize_overlay_text(text)
    if not text:
        return None
    layer = Image.new("L", (width, height))
    draw = ImageDraw.Draw(layer)
    max_ink_height = min(height, max(5, round(ink_height * 1.12)))
    for size in range(round(max_ink_height * 1.25), max(5, round(max_ink_height * .48)) - 1, -1):
        font, (left, top, right, bottom), used_basic = _measure_text(draw, text, fonts, size)
        ink_width, glyph_height = right - left, bottom - top
        if ink_width <= width - left_anchor and 0 < glyph_height <= max_ink_height:
            x = (width - ink_width) // 2 if centered else left_anchor
            y = min(height - glyph_height, max(0, round(y_center - glyph_height / 2)))
            try:
                draw.text((x - left, y - top), text, font=font, fill=255)
            except RuntimeError:
                if used_basic:
                    raise
                font, (left, top, right, bottom), _ = _measure_text(draw, text, fonts, size, basic=True)
                ink_width, glyph_height = right - left, bottom - top
                if not (ink_width <= width - left_anchor and 0 < glyph_height <= max_ink_height):
                    continue
                x = (width - ink_width) // 2 if centered else left_anchor
                y = min(height - glyph_height, max(0, round(y_center - glyph_height / 2)))
                draw.text((x - left, y - top), text, font=font, fill=255)
            return np.asarray(layer)
    return None


def _letter_rows(rectified):
    profile = rectified.sum(axis=1)
    if profile.sum() < 6:
        return None, False
    row_mask = (profile >= max(1, round(profile.max() * .13))).astype(np.uint8)
    row_mask = cv2.morphologyEx(row_mask, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8)).ravel()
    boundaries = np.flatnonzero(np.diff(np.pad(row_mask.astype(np.int8), 1))).reshape(-1, 2)
    intervals = sorted(((int(profile[top:bottom].sum()), top, bottom) for top, bottom in boundaries), reverse=True)
    if not intervals:
        return None, False
    weight, top, bottom = intervals[0]
    if len(intervals) > 1 and intervals[1][0] > weight * .47 and intervals[1][2] - intervals[1][1] >= 3:
        return None, True
    # Retain detached accents and punctuation close to the body of the line.
    for _, start, end in intervals[1:]:
        if start <= bottom + 3 and end >= top - 3:
            top, bottom = min(top, start), max(bottom, end)
    return (top, bottom), False


def _estimate_paper(source, mask, foreground, protected, height):
    available = (~(foreground | protected | mask)).astype(np.float32)
    sigma = max(1.5, min(4.4, height * .24))
    weight = cv2.GaussianBlur(available, (0, 0), sigma)
    channels = cv2.GaussianBlur(source.astype(np.float32) * available[:, :, None], (0, 0), sigma)
    estimate = channels / np.maximum(weight[:, :, None], .001)
    sparse = mask & (weight < .085)
    if sparse.any():
        nearby = cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) != 0
        sample_mask = (mask | (nearby & (protected | foreground))).astype(np.uint8)
        repaired = cv2.inpaint(source, sample_mask, 2, cv2.INPAINT_NS)
        estimate[sparse] = repaired[sparse]
    return np.clip(np.rint(estimate), 0, 255).astype(np.uint8)


def _sample_background(source, mask, foreground, protected):
    available = ~(mask | foreground | protected)
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((11, 11), np.uint8)) != 0
    samples = source[available & ring]
    if len(samples) < 8:
        samples = source[available]
    if len(samples) < 8:
        return None
    return np.rint(np.median(samples, axis=0)).astype(np.uint8)


class ScanOverlay:
    def __init__(self, image, fonts, *, sample_background=False):
        self.source = np.array(image.convert("RGB"))
        self.output = self.source.copy()
        self.gray = cv2.cvtColor(self.source, cv2.COLOR_RGB2GRAY)
        self.colored, self.rules = _protected_ink(self.source, self.gray, protect_leaders=True)
        self.fixed = np.zeros(self.gray.shape, dtype=np.uint8)
        self.owners = np.full(self.gray.shape, -1, dtype=np.int32)
        self.edited = np.zeros(self.gray.shape, dtype=bool)
        self.fonts = fonts
        self.sample_background = sample_background

    def set_regions(self, quadrilaterals):
        page_height, page_width = self.gray.shape
        distance = np.full(self.gray.shape, np.inf, dtype=np.float32)
        for index, quad in enumerate(quadrilaterals):
            corners = (np.asarray(quad) * (page_width, page_height)).astype(np.float32)
            left, top = np.maximum(0, np.floor(corners.min(axis=0)).astype(int))
            right, bottom = np.minimum((page_width, page_height), np.ceil(corners.max(axis=0)).astype(int) + 1)
            if right <= left or bottom <= top:
                continue
            area = np.s_[top:bottom, left:right]
            coverage = np.zeros((bottom - top, right - left), dtype=np.uint8)
            cv2.fillConvexPoly(coverage, np.rint(corners - (left, top)).astype(np.int32), 1)
            center_left = (corners[0] + corners[3]) / 2
            center_right = (corners[1] + corners[2]) / 2
            dx = max(1., float(center_right[0] - center_left[0]))
            slope = (center_right[1] - center_left[1]) / dx
            baseline = center_left[1] + slope * (np.arange(left, right) - center_left[0])
            target = np.abs(np.arange(top, bottom)[:, None] - baseline)
            closer = (coverage != 0) & (target < distance[area])
            distance[area][closer] = target[closer]
            self.owners[area][closer] = index

    def protect_regions(self, quadrilaterals):
        height, width = self.gray.shape
        for quad in quadrilaterals:
            polygon = np.rint(np.asarray(quad) * (width, height)).astype(np.int32)
            cv2.fillConvexPoly(self.fixed, polygon, 1)

    def place(self, quad, text, region_index=None):
        page_height, page_width = self.gray.shape
        corners = np.clip(np.asarray(quad, dtype=np.float32), 0, 1)
        corners *= (page_width, page_height)
        horizontal = (corners[1] - corners[0] + corners[2] - corners[3]) / 2
        vertical = (corners[3] - corners[0] + corners[2] - corners[1]) / 2
        width, height = round(np.linalg.norm(horizontal)), round(np.linalg.norm(vertical))
        if width < 5 or height < 5 or not cv2.isContourConvex(corners):
            return "review_geometry"
        if len(text) > 28 and height < max(10, page_height * .009):
            return "review_fit"
        center = corners[:, 0].mean()
        centered = (width > .15 * page_width and corners[:, 0].min() > .20 * page_width
                    and abs(center - page_width / 2) < .023 * page_width)
        padding = max(4, min(12, height // 3))
        left, top = np.maximum(0, np.floor(corners.min(axis=0)).astype(int) - padding)
        right, bottom = np.minimum((page_width, page_height), np.ceil(corners.max(axis=0)).astype(int) + padding)
        area = np.s_[top:bottom, left:right]
        polygon = (corners - (left, top)).astype(np.float32)
        gray = self.gray[area]
        coverage = np.zeros_like(gray)
        cv2.fillConvexPoly(coverage, np.rint(polygon).astype(np.int32), 255)
        radius = 2 if height >= 14 else 1
        edge_kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
        inside = cv2.dilate(coverage, edge_kernel) != 0

        # Closing estimates the background through narrow strokes even on colored paper.
        kernel_size = min(21, max(5, round(height * .56) | 1))
        backdrop = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8))
        contrast = cv2.subtract(backdrop, gray)
        ink = (coverage != 0) & (contrast >= 14)
        ink_count = np.count_nonzero(ink)
        if ink_count < 6:
            return "review_ink"
        colored_strokes = np.count_nonzero(ink & self.colored[area])
        if colored_strokes > max(7, ink_count * .11):
            return "review_protected_ink"
        protected = self.colored[area] | self.rules[area] | (self.fixed[area] != 0)
        neighboring = np.zeros_like(protected)
        if region_index is not None:
            owners = self.owners[area]
            neighboring = (owners >= 0) & (owners != region_index)
            protected |= neighboring
        lettering = ink & ~protected
        if np.count_nonzero(lettering) < 6:
            return "review_ink"
        if np.percentile(gray[lettering], 12) > 170:
            return "review_faint_ink"
        origin = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        straighten = cv2.getPerspectiveTransform(polygon, origin)
        rectified = cv2.warpPerspective(lettering.astype(np.uint8), straighten, (width, height),
                                        flags=cv2.INTER_NEAREST)
        band, ambiguous = _letter_rows(rectified)
        if band is None:
            return "review_overlap" if ambiguous else "review_ink"
        upper, lower = band
        ink_height = lower - upper
        core = np.zeros((height, width), dtype=np.uint8)
        core[upper + ink_height // 4:lower - ink_height // 4] = 1
        transform = cv2.getPerspectiveTransform(origin, polygon)
        local_size = (right - left, bottom - top)
        body = cv2.warpPerspective(core, transform, local_size, flags=cv2.INTER_NEAREST) != 0
        if np.count_nonzero(ink & body & self.rules[area]) > max(7, np.count_nonzero(ink & body) * .22):
            return "review_protected_ink"
        if len(text) > 32 and ink_height < 7:
            return "review_fit"
        columns = np.where(rectified[upper:lower])[1]
        left_anchor = 0 if centered else max(0, int(np.percentile(columns, 1)) - 1)
        glyphs = _glyphs(text, width, height, (upper + lower) / 2, ink_height, self.fonts, centered, left_anchor)
        if glyphs is None:
            return "review_fit"
        alpha = cv2.warpPerspective(glyphs, transform, local_size)
        visible = alpha > 0
        if not visible.any() or np.count_nonzero(visible & protected) > np.count_nonzero(visible) * .08:
            return "review_protected_ink"
        if (np.count_nonzero(visible & self.edited[area]) > np.count_nonzero(visible) * .02
                or np.count_nonzero(lettering & self.edited[area]) > np.count_nonzero(lettering) * .07):
            return "review_overlap"
        core.fill(0)
        core[max(0, upper - 1):min(height, lower + 1)] = 1
        line = cv2.warpPerspective(core, transform, local_size, flags=cv2.INTER_NEAREST) != 0
        line = cv2.dilate(line.astype(np.uint8), edge_kernel) != 0
        lettering &= line
        erasure = cv2.dilate(lettering.astype(np.uint8), edge_kernel) != 0
        erasure &= inside & ~protected & (contrast >= 3)
        if not erasure.any():
            return "review_ink"
        erasure &= ~self.edited[area]

        destination = self.output[area]
        source = self.source[area]
        if self.sample_background:
            background = _sample_background(source, erasure, contrast >= 11, protected)
            if background is None:
                return "review_background"
            destination[erasure] = background
        else:
            cleaned = _estimate_paper(source, erasure, contrast >= 11, protected, ink_height)
            destination[erasure] = cleaned[erasure]
        visible &= ~protected
        color = np.percentile(self.source[area][lettering], 10, axis=0)
        weight = alpha[visible, None].astype(np.float32) / 255
        destination[visible] = np.rint(destination[visible] * (1 - weight) + color * weight).astype(np.uint8)
        self.edited[area] |= visible | erasure
        return "placed"

    def image(self):
        return Image.fromarray(self.output)
