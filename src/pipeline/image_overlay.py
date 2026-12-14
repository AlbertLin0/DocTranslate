"""Translate scan text using its original pixel coordinates."""

from collections import Counter
from contextlib import ExitStack
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

from PIL import Image, ImageOps
import pymupdf as fitz

from src.config.languages import base_tag
from src.config.settings import settings
from src.pipeline.mineru_overlay_ocr import recognize_scans
from src.rendering.image_overlay import OverlayFont, ScanOverlay, _sanitize_overlay_text
from src.schemas.bbox import BBox
from src.schemas.translation import TranslationBatchRequest, TranslationItem
from src.services.entity_protector import is_non_translatable


_THAI = re.compile(r"[ก-ฮ]")
_HAN = re.compile(r"[\u3400-\u9fff]")
_THAI_COMPANY = re.compile(r"บริษัท.*จำกัด")
_MIXED_THAI = re.compile(r"[A-Za-z0-9#*\[\]•\u3400-\u9fff]|\.{2,}|…")
_NUMBERS = re.compile(r"\d+(?:[.,/-]\d+)*")


def _source_image(path):
    with Image.open(path) as opened:
        original = ImageOps.exif_transpose(opened)
        if "A" in original.getbands() or "transparency" in original.info:
            background = Image.new("RGBA", original.size, "white")
            return Image.alpha_composite(background, original.convert("RGBA")).convert("RGB")
        return original.convert("RGB")


def _stage_pages(source, document, folder):
    if document is None:
        path = folder / "1.png"
        image = _source_image(source)
        image.save(path)
        with fitz.open(path) as raster:
            return [path], [raster[0].rect]
    images, rectangles = [], []
    for page in document:
        path = folder / f"{page.number + 1}.png"
        page.get_pixmap(dpi=180, alpha=False, colorspace=fitz.csRGB).save(path)
        images.append(path)
        rectangles.append(page.rect)
    return images, rectangles


def _bounds(quad):
    x, y = zip(*quad)
    return BBox.from_sequence((min(x), min(y), max(x), max(y)))


def _select_fields(pages, source_lang, target_lang, references):
    items = []
    for index, regions in enumerate(pages):
        chinese = [_bounds(region["quad"]) for region in references[index] if len(_HAN.findall(region["text"])) >= 2]
        for number, region in enumerate(regions):
            text = region["text"].strip()
            thai = bool(_THAI.search(text))
            bbox = _bounds(region["quad"])
            status = "submitted"
            if is_non_translatable(text) or (base_tag(target_lang) == "zh" and _HAN.search(text) and not thai):
                status = "kept_original"
            elif base_tag(target_lang) == "zh" and _THAI_COMPANY.fullmatch(text):
                status = "kept_original"
            elif base_tag(source_lang) == "th" and not thai:
                status = "kept_original"
            elif region["confidence"] < (.29 if thai else .45):
                status = "review_low_confidence"
            elif thai and (len(_THAI.findall(text)) < 3 or _MIXED_THAI.search(text)):
                status = "review_mixed_script"
            elif thai and any((overlap := bbox.intersection(other)) and overlap.area > bbox.area * .16
                              for other in chinese):
                status = "review_existing_chinese"
            region.update(id=f"p{index}_{number}", status=status)
            if status == "submitted":
                items.append(TranslationItem(
                    id=region["id"], page_idx=index, source_text=text,
                    bbox=bbox,
                ))
    return items


def _matched_line_below(region, translated, references):
    source = _bounds(region["quad"])
    translated = "".join(_HAN.findall(translated))
    for reference in references:
        text = "".join(_HAN.findall(reference["text"]))
        if len(text) < 4:
            continue
        other = _bounds(reference["quad"])
        gap = other.y0 - source.y1
        if not (0 <= gap <= source.height and other.x0 >= source.x0 and other.x1 <= source.x1):
            continue
        shared = sum(match.size for match in SequenceMatcher(None, text, translated).get_matching_blocks())
        if shared >= .8 * len(text):
            return True
    return False


def _apply_page(scan, regions, answers, references):
    scan.set_regions(region["quad"] for region in regions)
    scan.protect_regions(region["quad"] for region in regions if region["status"] == "kept_original")
    for index, region in enumerate(regions):
        if region["status"] != "submitted":
            continue
        answer = answers.get(region["id"])
        text = _sanitize_overlay_text(answer.target_text) if answer and answer.target_text else ""
        if not text or text.casefold() == " ".join(region["text"].split()).casefold():
            region["status"] = answer.outcome if answer and answer.outcome not in ("", "translated") else "no_translation"
            continue
        region["translation"] = text
        if Counter(_NUMBERS.findall(region["text"])) != Counter(_NUMBERS.findall(text)):
            region["status"] = "review_numbers"
            continue
        if _THAI.search(region["text"]) and _matched_line_below(region, text, references):
            region["status"] = "kept_bilingual"
            continue
        region["status"] = scan.place(region["quad"], text, region_index=index)


def process_overlay(source, output, parser, translator, source_lang, target_lang, doc_type, debug_dir,
                    direct_ocr=None, glossary=None):
    started = perf_counter()
    fonts = OverlayFont(settings.MINERU_RENDER_FONT)
    with TemporaryDirectory(prefix=".overlay-", dir=output.parent) as temp, ExitStack() as stack:
        folder = Path(temp)
        document = stack.enter_context(fitz.open(source)) if source.suffix.lower() == ".pdf" else None
        images, rectangles = _stage_pages(source, document, folder)
        if direct_ocr is None:
            protect_chinese = base_tag(source_lang) == "th" and base_tag(target_lang) == "zh"
            pages, references = recognize_scans(images, folder, parser, source_lang, protect_chinese)
        else:
            pages = direct_ocr.recognize(images, source_lang)
            references = [[] for _ in pages]
        items = _select_fields(pages, source_lang, target_lang, references)
        parsed = perf_counter()
        request = TranslationBatchRequest(items=items, source_lang=source_lang or "auto",
                                          target_lang=target_lang, doc_type=doc_type, glossary=glossary or [])
        response = translator.translate_batch(request) if items else None
        answers = {item.id: item for item in response.items} if response else {}
        translated = perf_counter()

        reports = []
        with fitz.open() as result:
            for index, (path, rect, regions) in enumerate(zip(images, rectangles, pages)):
                with Image.open(path) as image:
                    scan = ScanOverlay(image, fonts, sample_background=direct_ocr is not None)
                submitted = sum(region["status"] == "submitted" for region in regions)
                _apply_page(scan, regions, answers, references[index])
                counts = Counter(region["status"] for region in regions)
                placed = counts["placed"]
                if document is not None and not placed:
                    result.insert_pdf(document, from_page=index, to_page=index)
                else:
                    page = result.new_page(width=rect.width, height=rect.height)
                    pixels = scan.output
                    pixmap = fitz.Pixmap(fitz.csRGB, pixels.shape[1], pixels.shape[0], pixels.tobytes(), False)
                    page.insert_image(page.rect, pixmap=pixmap)
                if debug_dir:
                    scan.image().save(debug_dir / f"page_{index + 1}_overlay.png")
                reports.append(dict(page=index + 1, parse_status="parsed" if regions else "no_text",
                                    recognized_fields=len(regions), submitted=submitted, translated=placed,
                                    amount_warnings=[], original_source_page=not placed, field_statuses=dict(counts)))
            staged = folder / "translated.pdf"
            result.save(staged, deflate=True)
        staged.replace(output)
    if debug_dir:
        (debug_dir / "overlay_regions.json").write_text(json.dumps(pages, ensure_ascii=False, indent=2), encoding="utf-8")
        (debug_dir / "page_report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")
    timings = dict(ocr=parsed - started, translate=translated - parsed, overlay_render=perf_counter() - translated)
    return reports, timings, response.fallback_translated if response else 0
