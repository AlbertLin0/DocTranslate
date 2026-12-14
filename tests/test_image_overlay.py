import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import pymupdf as fitz

from src.pipeline.orchestrator import TranslationReconstructPipeline
from src.schemas.translation import TranslationBatchResponse
from src.services.mineru_client import MinerUClient


@unittest.skipUnless(all(importlib.util.find_spec(name) for name in ("cv2", "numpy", "PIL")),
                     "optional overlay dependencies")
class ImageOverlayTests(unittest.TestCase):
    def test_pipeline_places_mineru_ocr_without_changing_scan_decorations(self):
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont

        width, height = 320, 180
        source_image = Image.new("RGB", (width, height), (248, 207, 230))
        draw = ImageDraw.Draw(source_image)
        draw.text((42, 40), "PAYMENT", font=ImageFont.load_default(size=26), fill=(25, 25, 25))
        draw.line((20, 68, 302, 68), fill=(10, 10, 10), width=2)
        draw.ellipse((220, 32, 285, 91), outline=(22, 34, 167), width=3)
        draw.text((42, 118), "300.41", font=ImageFont.load_default(size=21), fill=(25, 25, 25))
        original = np.asarray(source_image)
        parser = Mock()
        parser.parse_ocr.return_value = {"results": {"ocr": {"model_output": [
            {"page_info": {"page_no": 0, "width": width, "height": height}, "layout_dets": [
                dict(label="ocr_text", text="PAYMENT", score=1, bbox=[38, 41, 176, 65]),
                dict(label="ocr_text", text="300.41", score=1, bbox=[38, 112, 128, 144]),
            ]},
        ]}}}
        translator = Mock()
        translator.translate_batch.side_effect = lambda request: TranslationBatchResponse(
            items=[item.model_copy(update=dict(target_text="付款")) for item in request.items],
        )
        pipeline = TranslationReconstructPipeline(parser_service=parser, translator_service=translator)
        with TemporaryDirectory() as temp:
            source = Path(temp) / "scan.png"
            source_image.save(source)
            output = Path(temp) / "scan_zh.pdf"
            result = pipeline.process(source, output, "zh", "en", mode="pdf_overlay")
            self.assertEqual(result.line_count, 1)
            self.assertEqual(result.page_reports[0]["field_statuses"], {"placed": 1, "kept_original": 1})
            with fitz.open(output) as document:
                page = document[0]
                xref = page.get_images()[0][0]
                pixels = fitz.Pixmap(document, xref)
                rendered = np.frombuffer(pixels.samples, dtype=np.uint8).reshape(height, width, 3)
            changed = np.any(original != rendered, axis=2)
            self.assertTrue(changed[40:65, 36:180].any())
            changed[37:67, 35:180] = False
            self.assertFalse(changed.any())
            parser.parse_document.assert_not_called()
            self.assertEqual(parser.parse_ocr.call_count, 1)
            self.assertEqual(parser.parse_ocr.call_args.kwargs["source_lang"], "en")
            self.assertEqual(len(translator.translate_batch.call_args.args[0].items), 1)

    def test_tile_coordinates_use_service_dimensions_and_original_crop_offset(self):
        from src.pipeline.mineru_overlay_ocr import _Crop, _read_ocr

        crop = _Crop(0, (100, 100, 220, 200), (400, 400), margin=10)
        raw = {"results": {"tiles": {"model_output": [
            {"page_info": {"page_no": 0, "width": 280, "height": 240}, "layout_dets": [
                dict(label="table", text="ignored", score=1, bbox=[0, 0, 240, 240]),
                dict(label="ocr_text", text="clipped", score=1, bbox=[21, 60, 100, 100]),
                dict(label="ocr_text", text="TEXT", score=.98, bbox=[40, 60, 100, 100]),
            ]},
        ]}}}
        self.assertEqual(_read_ocr(raw, [crop]), [[
            dict(text="TEXT", confidence=.98, quad=[[.275, .3], [.35, .3], [.35, .35], [.275, .35]]),
        ]])

    def test_mineru_line_box_can_extend_into_the_white_sheet_margin(self):
        from src.pipeline.mineru_overlay_ocr import _Crop, _SheetRow

        row = _SheetRow(_Crop(0, (100, 300, 220, 340), (400, 800)), (60, 117, 207, 166))
        mapped = row.on_source((60, 109, 207, 175))
        self.assertEqual(mapped, (.25, .375, .55, .425))
        self.assertIsNone(row.on_source((60, 63, 207, 210)))

    def test_pure_ocr_mode_samples_paper_and_skips_document_parser(self):
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from src.services.mineru_direct_ocr import _normalize

        source_image = Image.new("RGB", (300, 160), (248, 207, 230))
        draw = ImageDraw.Draw(source_image)
        draw.text((41, 42), "PAYMENT", font=ImageFont.load_default(size=25), fill=(27, 27, 27))
        draw.line((20, 84, 280, 84), fill="black", width=2)
        regions = _normalize({"width": 300, "height": 160, "regions": [
            {"text": "PAYMENT", "score": .99, "quad": [[36, 40], [180, 40], [180, 72], [36, 72]]},
        ]})
        parser = Mock()
        worker = Mock()
        worker.recognize.return_value = [regions]
        translator = Mock()
        translator.translate_batch.side_effect = lambda request: TranslationBatchResponse(
            items=[item.model_copy(update={"target_text": "付款"}) for item in request.items],
        )
        pipeline = TranslationReconstructPipeline(parser, translator, worker)
        with TemporaryDirectory() as temp:
            source = Path(temp) / "input.png"
            output = Path(temp) / "translated.pdf"
            source_image.save(source)
            result = pipeline.process(source, output, "zh", "en", mode="pdf_ocr_overlay")
            self.assertEqual(result.line_count, 1)
            worker.recognize.assert_called_once()
            self.assertEqual(parser.mock_calls, [])
            with fitz.open(output) as pdf:
                scan = fitz.Pixmap(pdf, pdf[0].get_images()[0][0])
                rendered = np.frombuffer(scan.samples, dtype=np.uint8).reshape(160, 300, 3)
            before = np.asarray(source_image)
            self.assertTrue(np.array_equal(before[80:90], rendered[80:90]))
            removed = np.any(before[44:70, 100:150] < (238, 197, 220), axis=2)
            self.assertTrue(removed.any())
            self.assertTrue(np.all(rendered[44:70, 100:150][removed] == (248, 207, 230)))

    def test_checkbox_is_preserved_when_ocr_box_includes_it(self):
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from src.rendering.image_overlay import OverlayFont, ScanOverlay

        source = Image.new("RGB", (340, 150), (249, 220, 235))
        draw = ImageDraw.Draw(source)
        draw.rectangle((26, 49, 47, 68), outline=(18, 18, 18), width=2)
        draw.text((58, 46), "OTHER", font=ImageFont.load_default(size=27), fill=(31, 31, 31))
        scan = ScanOverlay(source, OverlayFont())
        quad = [[.07, .29], [.49, .29], [.49, .49], [.07, .49]]

        self.assertEqual(scan.place(quad, "其他"), "placed")
        before = np.asarray(source)
        self.assertTrue(np.array_equal(before[47:71, 24:50], scan.output[47:71, 24:50]))
        self.assertFalse(np.array_equal(before[48:72, 57:148], scan.output[48:72, 57:148]))

    def test_thai_company_name_is_not_replaced_by_unverified_transliteration(self):
        from src.pipeline.image_overlay import _select_fields

        region = dict(text="บริษัท ตัวอย่าง จำกัด", confidence=.98,
                      quad=[[.2, .3], [.6, .3], [.6, .35], [.2, .35]])
        self.assertEqual(_select_fields([[region]], "th", "zh", [[]]), [])
        self.assertEqual(region["status"], "kept_original")

    def test_overlay_sanitizes_raqm_separators_and_falls_back_to_basic_layout(self):
        from PIL import ImageDraw, ImageFont
        from src.rendering.image_overlay import (
            OverlayFont, _glyphs, _resolve_overlay_font, _sanitize_overlay_text,
        )

        self.assertEqual(_sanitize_overlay_text("付款\r\n金额\u2029\x85\x1c\x00\x0b\ud800"), "付款 金额")
        self.assertEqual(_sanitize_overlay_text(" \x00\r\n "), "")
        resolved = _resolve_overlay_font(None, system_font=Path("/nonexistent/Arial Unicode.ttf"))
        self.assertIsNotNone(resolved)
        self.assertTrue(resolved.endswith("assets/fonts/GoNotoCurrent-Regular.ttf"))

        fonts = OverlayFont()
        calls = []
        real_textbbox = ImageDraw.ImageDraw.textbbox

        def flaky_textbbox(draw_self, xy, text, font=None, *args, **kwargs):
            calls.append(getattr(font, "layout_engine", None))
            if len(calls) == 1:
                raise RuntimeError("raqm_layout() failed.")
            return real_textbbox(draw_self, xy, text, font=font, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "textbbox", flaky_textbbox):
            glyphs = _glyphs("付款\r\n金额\u2029\x00", 180, 48, 24, 22, fonts, False, 4)

        self.assertIsNotNone(glyphs)
        self.assertTrue(glyphs.any())
        self.assertGreaterEqual(len(calls), 2)
        if hasattr(ImageFont, "Layout"):
            self.assertEqual(calls[1], ImageFont.Layout.BASIC)


class MinerUOCRRequestTests(unittest.TestCase):
    def test_request_uses_remote_ocr_with_table_parsing_disabled(self):
        client = MinerUClient(base_url="http://mineru.test")
        client.session.post = Mock()
        client.session.post.return_value.status_code = 200
        with TemporaryDirectory() as temp:
            path = Path(temp) / "ocr.pdf"
            path.write_bytes(b"%PDF-")
            client.parse_ocr(path, source_lang="th")
        data = client.session.post.call_args.kwargs["data"]
        self.assertEqual(data["backend"], "pipeline")
        self.assertEqual(data["parse_method"], "ocr")
        self.assertEqual(data["lang_list"], "th")
        self.assertEqual(data["return_model_output"], "true")
        self.assertEqual(data["return_content_list"], "false")
        self.assertEqual(data["table_enable"], "false")
