"""MinerU → translate text nodes → official PDF."""

from contextlib import nullcontext
from base64 import b64decode
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from src.utils.logger import logger
import pymupdf as fitz

from src.config.settings import settings
from src.pipeline.mineru_document import apply_translations, translation_nodes, unpack_document
from src.pipeline.official_pdf import LAYOUT_MODES as OFFICIAL_LAYOUTS, render_document
from src.schemas.translation import TranslationBatchRequest
from src.services.dedicated_translator import DedicatedTranslatorClient
from src.services.entity_protector import is_non_translatable
from src.services.hy_mt_client import HYMTTranslatorClient, TimeoutFallbackTranslator
from src.services.llm_client import LLMTranslatorClient
from src.services.mineru_client import MinerUClient


OVERLAY_MODES = {"pdf_overlay", "pdf_ocr_overlay"}
LAYOUT_MODES = OFFICIAL_LAYOUTS | OVERLAY_MODES


def _debug_mineru_payload(raw):
    """Prepare MinerU's raw response for debug output without duplicating large base64 images."""
    if not isinstance(raw, dict):
        return raw
    payload = {}
    for key, value in raw.items():
        if key == "images" and isinstance(value, dict):
            payload[key] = {
                name: f"<base64 omitted, {len(v)} chars>" if isinstance(v, str) else v
                for name, v in value.items()
            }
        elif key == "middle_json" and isinstance(value, str):
            try:
                payload[key] = json.loads(value)
            except ValueError:
                payload[key] = value
        elif key == "results" and isinstance(value, dict):
            payload[key] = {name: _debug_mineru_payload(item) for name, item in value.items()}
        else:
            payload[key] = value
    return payload


@dataclass
class TranslationPipelineResult:
    output_path: Path
    page_count: int
    line_count: int
    elapsed_time_sec: float
    debug_dir: Path | None = None
    page_reports: list[dict] | None = None
    secondary_output_path: Path | None = None
    timings: dict | None = None
    fallback_translated: int = 0
    parsed: float = 0
    translated: float = 0
    rendered: float = 0


class TranslationReconstructPipeline:
    def __init__(self, parser_service=None, translator_service=None, direct_ocr=None):
        self.parser = parser_service or MinerUClient()
        self._translator_override = translator_service
        self.direct_ocr = direct_ocr
        if translator_service is not None:
            self.translator = translator_service
        elif settings.TRANSLATION_PROVIDER == "dedicated":
            self.translator = DedicatedTranslatorClient()
            if settings.HY_MT_FALLBACK_ON_TIMEOUT:
                self.translator = TimeoutFallbackTranslator(self.translator, HYMTTranslatorClient())
        elif settings.TRANSLATION_PROVIDER == "llm":
            self.translator = LLMTranslatorClient()
        elif settings.TRANSLATION_PROVIDER == "hy_mt":
            self.translator = HYMTTranslatorClient()
        else:
            raise ValueError(f"未知翻译服务：{settings.TRANSLATION_PROVIDER}")

    def process(self, input_file, output_path=None, target_lang=None, source_lang="auto",
                doc_type="auto", debug=None, mode=None, glossary=None):
        start = perf_counter()
        source = Path(input_file).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        target_lang = target_lang or settings.DEFAULT_TARGET_LANG
        mode = mode or settings.RECONSTRUCT_MODE
        if mode not in LAYOUT_MODES:
            raise ValueError(f"未知 PDF 输出模式：{mode}")
        output = Path(output_path) if output_path else Path(settings.OUTPUT_DIR) / f"{source.stem}_translated_{target_lang}.pdf"
        output = output.resolve()
        if output == source or output.suffix.lower() != ".pdf":
            raise ValueError("输出须为与原件路径不同的 PDF")
        if mode == "pdf_both" and output.with_name(f"{output.stem}_reflow.pdf") == source:
            raise ValueError("阅读版路径与原件冲突")
        output.parent.mkdir(parents=True, exist_ok=True)
        debug_dir = None
        debug = settings.DEBUG if debug is None else debug
        logger.info(debug)
        if debug:
            debug_dir = output.parent / f"debug_{output.stem}"
            logger.info(debug_dir)
            debug_dir.mkdir(exist_ok=True)

        if mode in OVERLAY_MODES:
            from src.pipeline.image_overlay import process_overlay
            from src.services.mineru_direct_ocr import MinerUDirectOCR

            translator = self.translator
            if self._translator_override is None and not isinstance(translator, LLMTranslatorClient):
                translator = LLMTranslatorClient()
            if mode == "pdf_ocr_overlay":
                connection = nullcontext(self.direct_ocr) if self.direct_ocr is not None else MinerUDirectOCR()
            else:
                connection = nullcontext()
            with connection as direct_ocr:
                logger.info("当前请求直接 OCR: %s", direct_ocr)
                reports, timings, fallback = process_overlay(
                    source, output, self.parser, translator, source_lang, target_lang, doc_type, debug_dir,
                    direct_ocr=direct_ocr, glossary=glossary,
                )
            return TranslationPipelineResult(
                output, len(reports), sum(page["translated"] for page in reports),
                perf_counter() - start, debug_dir, reports, None, timings, fallback,
                parsed=timings.get("ocr", 0.0),
                translated=timings.get("translate", 0.0),
                rendered=timings.get("overlay_render", 0.0),
            )

        with TemporaryDirectory(prefix="mineru_input_") as temp:
            pdf = source
            if source.suffix.lower() != ".pdf":
                pdf = Path(temp) / f"{source.stem}.pdf"
                with fitz.open(source) as image:
                    pdf.write_bytes(image.convert_to_pdf())
            with fitz.open(pdf) as document:
                sizes = [(page.rect.width, page.rect.height) for page in document]
            parsed_start = perf_counter()
            raw = self.parser.parse_document(pdf, source_lang=source_lang)
            parsed = perf_counter() - parsed_start
            if debug_dir:
                (debug_dir / "mineru_raw.json").write_text(
                    json.dumps(_debug_mineru_payload(raw), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            middle, assets, turns = unpack_document(raw, sizes)
            if debug_dir:
                (debug_dir / "mineru_middle.json").write_text(
                    json.dumps(middle, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            if debug_dir and assets:
                image_dir = debug_dir / "images"
                for name, encoded in assets.items():
                    relative = Path(name)
                    if relative.is_absolute() or ".." in relative.parts:
                        logger.warning("跳过不安全的 MinerU 图片路径：%s", name)
                        continue
                    destination = image_dir / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    try:
                        destination.write_bytes(b64decode(encoded, validate=True))
                    except (ValueError, TypeError) as exc:
                        logger.warning("无法保存 MinerU 图片 %s：%s", name, exc)
            nodes, tables = translation_nodes(middle)
            items = [node.item for node in nodes if not is_non_translatable(node.item.source_text)]
            request = TranslationBatchRequest(items=items, source_lang=source_lang or "auto",
                                              target_lang=target_lang, doc_type=doc_type, glossary=glossary or [])
            translate_start = perf_counter()

            response = self.translator.translate_batch(request) if items else None
            translated = perf_counter() - translate_start
            answers = {item.id: item for item in response.items} if response else {}
            amount_warnings = {}
            counts = apply_translations(nodes, tables, answers, target_lang=target_lang, amount_warnings=amount_warnings)
            preserve = {page["page_idx"] for page in middle["pages"]
                        if not counts.get(page["page_idx"], {}).get("translated")}
            if debug_dir:
                (debug_dir / "translation_input.json").write_text(request.model_dump_json(), encoding="utf-8")
                (debug_dir / "translation_result.json").write_text(
                    response.model_dump_json() if response else '{"items":[]}', encoding="utf-8",
                )
                (debug_dir / "translated_middle.json").write_text(json.dumps(middle, ensure_ascii=False), encoding="utf-8")
            render_start = perf_counter()
            alternate, _ = render_document(pdf, output, middle, assets, turns, mode, debug_dir, preserve)
            rendered = perf_counter() - render_start

        reports = []
        for page in middle["pages"]:
            idx = page["page_idx"]
            stats = counts.get(idx, {})
            reports.append(dict(page=idx + 1, parse_status="parsed" if page["blocks"] else "no_parsed_blocks",
                                recognized_fields=stats.get("recognized_fields", 0),
                                submitted=stats.get("submitted", 0), translated=stats.get("translated", 0),
                                amount_warnings=amount_warnings.get(idx, []),
                                original_source_page=mode != "pdf_reflow" and idx in preserve,
                                recognition_turn=turns.get(idx, 0), field_statuses=dict(stats)))
        timings = dict(parse=parsed, translate=translated, official_render=rendered)
        if debug_dir:
            (debug_dir / "page_report.json").write_text(json.dumps(reports, ensure_ascii=False), encoding="utf-8")
            (debug_dir / "timing.json").write_text(json.dumps(timings), encoding="utf-8")
        return TranslationPipelineResult(output, len(sizes), sum(r["translated"] for r in reports),
                                         perf_counter() - start, debug_dir, reports, alternate, timings,
                                         response.fallback_translated if response else 0,
                                         parsed, translated, rendered)
