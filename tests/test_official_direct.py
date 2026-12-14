import json
from base64 import b64encode
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pymupdf as fitz
import requests

from src.config.settings import settings
from src.pipeline.mineru_document import (
    apply_translations, is_natural_language_code, translation_nodes, unpack_document,
)
from src.pipeline.official_pdf import (
    _renderer_python, _resolve_render_font, _sanitize_middle, render_document,
)
from src.pipeline.orchestrator import TranslationReconstructPipeline
from src.schemas.bbox import BBox
from src.schemas.translation import TranslationBatchRequest, TranslationBatchResponse, TranslationItem
from src.services.dedicated_translator import DedicatedTranslatorClient, identify_source
from src.services.hy_mt_client import TimeoutFallbackTranslator
from src.services.entity_protector import ambiguous_amounts
from src.services.llm_client import LLMTranslatorClient
from src.services.mineru_client import MinerUClient


def block(text, box, kind="text", *, angle=0):
    return {"type": kind, "bbox": box, "angle": angle,
            "lines": [{"spans": [{"type": "text", "content": text}]}]}


def raw_page(blocks, size=(220, 300)):
    return {"version": "3.4.5", "results": {"document": {
        "middle_json": json.dumps({"pdf_info": [{"page_idx": 0, "page_size": size, "preproc_blocks": blocks}]})
    }}}


class DirectPipelineTests(unittest.TestCase):
    def test_legacy_table_body_supplies_page_angle_when_parent_has_none(self):
        bounds = [20, 40, 180, 260]
        body = {"type": "table_body", "bbox": bounds, "angle": 270,
                "lines": [{"spans": [{"type": "table", "html": "<table><tr><td>Fee</td></tr></table>"}]}]}
        table = {"type": "table", "bbox": bounds, "blocks": [body]}
        middle, _, turns = unpack_document(raw_page([table]), [(220, 300)])
        self.assertEqual(turns, {0: 270})
        layout = middle["extensions"]["docvortex_layout"]["pages"][0]
        self.assertEqual((layout["width_pt"], layout["height_pt"]), (300, 220))

    def test_original_fits_an_amount_as_one_token_in_a_narrow_column(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        bounds = [20, 40, 180, 100]
        html = ('<table><tr><td>277.815,36</td><td>Invoice total</td></tr>'
                '<tr><td>0,00</td><td>Discount</td></tr></table>')
        body = {"type": "table_body", "bbox": bounds, "table_geometry": {"column_edges": [0, .18, 1]},
                "lines": [{"spans": [{"type": "table", "html": html}]}]}
        raw = raw_page([dict(type="table", bbox=bounds, blocks=[body])])
        middle, assets, turns = unpack_document(raw, [(220, 300)])
        with tempfile.TemporaryDirectory() as directory, fitz.open() as source:
            original, target = (Path(directory) / n for n in ("original.pdf", "result.pdf"))
            source.new_page(width=220, height=300)
            source.save(original)
            render_document(original, target, middle, assets, turns, "pdf_original")
            with fitz.open(target) as output:
                words = [w[4] for w in output[0].get_text("words")]
                self.assertIn("277.815,36", words)
                self.assertIn("0,00", words)

    def test_original_places_footnotes_below_table_and_marks_ambiguous_amount(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        bounds = [20, 45, 200, 160]
        html = "<table><tr><td>Item</td><td>Bs. 93,415.21 108.361.64</td></tr></table>"
        body = dict(type="table_body", bbox=bounds, lines=[{"spans": [{"type": "table", "html": html}]}])
        footnotes = [block("First footnote", [20, 153, 190, 167], kind="table_footnote"),
                     block("Second footnote", [20, 165, 190, 180], kind="table_footnote")]
        parser = Mock()
        parser.parse_document.return_value = raw_page([dict(type="table", bbox=bounds, blocks=[body, *footnotes])])
        translator = Mock()
        translator.translate_batch.side_effect = lambda request: TranslationBatchResponse(items=[
            item.model_copy(update={"target_text": "品项", "outcome": "translated"})
            for item in request.items if item.source_text == "Item"
        ])
        with tempfile.TemporaryDirectory() as tmp:
            source, target = (Path(tmp) / name for name in ("source.pdf", "result.pdf"))
            with fitz.open() as pdf:
                pdf.new_page(width=220, height=300)
                pdf.save(source)
            result = TranslationReconstructPipeline(parser, translator).process(source, target, debug=True)
            self.assertEqual(result.page_reports[0]["amount_warnings"][0]["value"], "108.361.64")
            self.assertEqual(result.page_reports[0]["field_statuses"]["ambiguous_amounts"], 1)
            raw_debug = json.loads((result.debug_dir / "mineru_raw.json").read_text(encoding="utf-8"))
            middle_debug = json.loads((result.debug_dir / "mineru_middle.json").read_text(encoding="utf-8"))
            translated_debug = json.loads((result.debug_dir / "translated_middle.json").read_text(encoding="utf-8"))
            self.assertIn("pdf_info", raw_debug["results"]["document"]["middle_json"])
            self.assertIn("Item", json.dumps(middle_debug, ensure_ascii=False))
            self.assertNotIn("品项", json.dumps(middle_debug, ensure_ascii=False))
            self.assertIn("品项", json.dumps(translated_debug, ensure_ascii=False))
            diagnostics = json.loads((result.debug_dir / "pdf_original_diagnostics.json").read_text())
            self.assertEqual(sum(d["code"] == "pdf_footnote_repositioned" for d in diagnostics), 2)
            with fitz.open(target) as pdf:
                page = pdf[0]
                first = page.search_for("First footnote")[0]
                second = page.search_for("Second footnote")[0]
                self.assertGreaterEqual(first.y0, bounds[3])
                self.assertGreaterEqual(second.y0, first.y1)
                self.assertIn("108.361.64", page.get_text())
                self.assertIn("金额待核", page.get_text())
                self.assertIn("93,415.21", page.get_text())

    def test_original_renders_inline_image_when_table_omits_trailing_blank_cells(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 24, 12), False)
        pix.clear_with(150)
        html = ('<table><tr><td><img src="images/office.jpg"></td><td>Supplier</td></tr>'
                '<tr><td>Fee</td><td>5,123.00</td><td>F120001</td></tr></table>')
        bounds = [20, 40, 180, 160]
        body = {"type": "table_body", "bbox": bounds,
                "lines": [{"spans": [{"type": "table", "html": html}]}]}
        raw = raw_page([dict(type="table", bbox=bounds, blocks=[body])])
        raw["images"] = {"office.jpg": b64encode(pix.tobytes("jpeg")).decode()}
        middle, assets, turns = unpack_document(raw, [(220, 300)])
        nodes, tables = translation_nodes(middle)
        item = next(node.item for node in nodes if node.item.source_text == "Fee")
        apply_translations(nodes, tables, {item.id: item.model_copy(
            update={"target_text": "服务费", "outcome": "translated"})})
        with tempfile.TemporaryDirectory() as tmp:
            source, target = (Path(tmp) / p for p in ("source.pdf", "result.pdf"))
            with fitz.open() as pdf:
                pdf.new_page(width=220, height=300)
                pdf.save(source)
            _, reports = render_document(source, target, middle, assets, turns, "pdf_original")
            codes = {diagnostic["code"] for diagnostic in reports["original"]}
            self.assertIn("pdf_table_trailing_cells", codes)
            self.assertNotIn("pdf_table_fallback", codes)
            with fitz.open(target) as pdf:
                page = pdf[0]
                images = page.get_image_info()
                self.assertEqual([(i["width"], i["height"]) for i in images], [(24, 12)])
                self.assertIn("服务费", page.get_text())
                self.assertIn("5,123.00", page.get_text())
                self.assertIn("F120001", page.get_text())

    def test_original_uses_measured_tracks_and_draws_mineru_asset(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        html = ('<table><tr><th colspan="2">Header</th></tr>'
                '<tr><td>5,123.00</td><td>F120001</td></tr></table>')
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 30, 15), False)
        pix.clear_with(125)
        stamp = {"type": "image", "bbox": [25, 190, 55, 205],
                 "lines": [{"spans": [{"type": "image", "image_path": "stamp.png"}]}]}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.pdf"
            with fitz.open() as pdf:
                pdf.new_page(width=220, height=300)
                pdf.save(source)
            for valid in (True, False):
                with self.subTest(valid=valid):
                    bounds = [20, 40, 180, 160]
                    body = {"type": "table_body", "bbox": bounds,
                            "table_geometry": {"row_edges": [0, .3, 1] if valid else [0, 1, .3],
                                               "column_edges": [0, .35, 1] if valid else [0, 1]},
                            "lines": [{"spans": [{"type": "table", "html": html}]}]}
                    raw = raw_page([dict(type="table", bbox=bounds, blocks=[body]), stamp])
                    raw["images"] = {"images/stamp.png": b64encode(pix.tobytes("png")).decode()}
                    middle, assets, turns = unpack_document(raw, [(220, 300)])
                    target = Path(tmp) / "result.pdf"
                    _, reports = render_document(source, target, middle, assets, turns, "pdf_original")
                    diagnostics = reports["original"]
                    tracks = next(d["message"] for d in diagnostics if d["code"] == "pdf_table_tracks")
                    state = "locked" if valid else "adaptive"
                    self.assertIn(f"rows={state}, columns={state}", tracks)
                    self.assertTrue(any(d["code"] == "pdf_image_ready" for d in diagnostics))
                    with fitz.open(target) as pdf:
                        page = pdf[0]
                        lines = [segment[1:] for drawing in page.get_drawings()
                                 for segment in drawing["items"] if segment[0] == "l"]
                        x = sorted({round(a.x, 2) for a, b in lines if abs(a.x - b.x) < .01})
                        y = sorted({round(a.y, 2) for a, b in lines if abs(a.y - b.y) < .01})
                        self.assertEqual((x[0], y[0], x[-1], y[-1]), tuple(bounds))
                        self.assertEqual(page.get_text(clip=fitz.Rect(x[0], y[1], x[1], y[2])).strip(), "5,123.00")
                        self.assertEqual(page.get_text(clip=fitz.Rect(x[1], y[1], x[2], y[2])).strip(), "F120001")
                        self.assertEqual(len(page.get_image_info()), 1)
                        if valid:
                            self.assertEqual(x[1], 76.0)
                            self.assertEqual(y[1], 76.0)

    def test_original_only_uses_complete_axes_from_mineru_table_crop(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        bounds = [20, 40, 180, 160]
        html = ('<table><tr><td>Description</td><td>Amount</td></tr>'
                '<tr><td>Service fee</td><td>5,123.00</td></tr></table>')
        span = {"type": "table", "html": html, "image_path": "table.png"}
        body = {"type": "table_body", "bbox": bounds, "lines": [{"spans": [span]}]}
        raw = raw_page([dict(type="table", bbox=bounds, blocks=[body])])
        with tempfile.TemporaryDirectory() as tmp, fitz.open() as result:
            source, target = (Path(tmp) / name for name in ("source.pdf", "result.pdf"))
            result.new_page(width=220, height=300)
            result.save(source)
            with fitz.open() as crop:
                page = crop.new_page(width=160, height=120)
                page.draw_rect(page.rect + (1, 1, -1, -1), width=1)
                page.draw_line((1, 35), (159, 35), width=1)
                page.draw_line((105, 1), (105, 119), width=1)
                for complete in (True, False):
                    with self.subTest(complete=complete):
                        if not complete:
                            page.draw_line((75, 1), (75, 119), width=1)
                        raw["images"] = {"table.png": b64encode(page.get_pixmap(dpi=144).tobytes("png")).decode()}
                        middle, assets, turns = unpack_document(raw, [(220, 300)])
                        _, diagnostics = render_document(source, target, middle, assets, turns, "pdf_original")
                        measured = next(d["message"] for d in diagnostics["original"]
                                        if d["code"] == "pdf_table_crop_tracks")
                        self.assertIn(f"rows=2, columns={2 if complete else 0}", measured)
                        with fitz.open(target) as pdf:
                            self.assertIn("5,123.00", pdf[0].get_text())
                            if complete:
                                cell = fitz.Rect(125, 75, 180, 160)
                                self.assertEqual(pdf[0].get_text(clip=cell).strip(), "5,123.00")

    def test_original_measures_merged_cell_tracks_from_mineru_table_crop(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        bounds = [20, 20, 420, 220]
        html = (
            '<table>'
            '<tr><td>Acct</td><td colspan="2">Detail</td><td>Debit</td><td>Credit</td></tr>'
            '<tr><td>6220-06</td><td colspan="2">Security fee</td><td>188,500.00</td><td>201,695.00</td></tr>'
            '<tr><td colspan="3">Total</td><td>201,695.00</td><td>201,695.00</td></tr>'
            '<tr><td colspan="2"></td><td></td><td colspan="2"></td></tr>'
            '<tr><td colspan="2">Prepared</td><td>Checked</td><td rowspan="2" colspan="2">PZ/1/26</td></tr>'
            '<tr><td colspan="2"></td><td></td></tr>'
            '</table>'
        )
        span = {"type": "table", "html": html, "image_path": "merged.png"}
        body = {"type": "table_body", "bbox": bounds, "lines": [{"spans": [span]}]}
        raw = raw_page([dict(type="table", bbox=bounds, blocks=[body])], size=(440, 240))
        with tempfile.TemporaryDirectory() as tmp, fitz.open() as result:
            source, target = (Path(tmp) / name for name in ("source.pdf", "result.pdf"))
            result.new_page(width=440, height=240)
            result.save(source)
            with fitz.open() as crop:
                page = crop.new_page(width=200, height=100)
                page.draw_rect(fitz.Rect(2, 2, 198, 98), width=1)
                # Full-width horizontal lines: row0=13%, row1=37%, row2=13%, row3(blank)=6%, row4+5=31%
                for y in (15, 51, 64, 70):
                    page.draw_line((2, y), (198, y), width=1)
                # Partial horizontal line (row 4/5) stopped by rowspan="2" on cols 3-4
                page.draw_line((2, 86), (130, 86), width=1)
                # Full-height vertical line (col 3) and partial vertical lines (cols 1, 2, 4)
                page.draw_line((130, 2), (130, 98), width=1)
                page.draw_line((38, 2), (38, 51), width=1)
                page.draw_line((74, 64), (74, 98), width=1)
                page.draw_line((164, 2), (164, 64), width=1)
                raw["images"] = {"merged.png": b64encode(page.get_pixmap(dpi=144).tobytes("png")).decode()}
            middle, assets, turns = unpack_document(raw, [(440, 240)])
            _, diagnostics = render_document(source, target, middle, assets, turns, "pdf_original")
            measured = next(d["message"] for d in diagnostics["original"] if d["code"] == "pdf_table_crop_tracks")
            self.assertIn("rows=6, columns=5", measured)
            with fitz.open(target) as pdf:
                lines = [seg[1:] for drawing in pdf[0].get_drawings() for seg in drawing["items"] if seg[0] == "l"]
                ys = sorted({round(a.y, 1) for a, b in lines if abs(a.y - b.y) < 0.1})
                # Row 1 (body) must be ~37% (~74pt) while Row 3 (thin blank spacer) stays ~6% (~12-16pt)
                row1_height = ys[2] - ys[1]
                row3_height = ys[4] - ys[3]
                self.assertGreater(row1_height, 65.0)
                self.assertLess(row3_height, 18.0)

    def test_original_adaptive_caps_blank_row_height_when_tracks_unavailable(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        bounds = [20, 40, 220, 220]
        html = (
            '<table>'
            '<tr><td>Header</td><td>Amount</td></tr>'
            '<tr><td>Main line item</td><td>1,200.00</td></tr>'
            '<tr><td>Total</td><td>1,200.00</td></tr>'
            '<tr><td></td><td></td></tr>'
            '<tr><td>Signed</td><td>OK</td></tr>'
            '</table>'
        )
        body = {"type": "table_body", "bbox": bounds, "lines": [{"spans": [{"type": "table", "html": html}]}]}
        raw = raw_page([dict(type="table", bbox=bounds, blocks=[body])])
        middle, assets, turns = unpack_document(raw, [(240, 260)])
        with tempfile.TemporaryDirectory() as tmp, fitz.open() as result:
            source, target = (Path(tmp) / name for name in ("source.pdf", "result.pdf"))
            result.new_page(width=240, height=260)
            result.save(source)
            render_document(source, target, middle, assets, turns, "pdf_original")
            with fitz.open(target) as pdf:
                lines = [seg[1:] for drawing in pdf[0].get_drawings() for seg in drawing["items"] if seg[0] == "l"]
                ys = sorted({round(a.y, 1) for a, b in lines if abs(a.y - b.y) < 0.1})
                heights = [b - a for a, b in zip(ys, ys[1:])]
                # Blank row (index 3) must not swallow the table slack and must stay smaller than content rows.
                self.assertEqual(len(heights), 5)
                self.assertLess(heights[3], 25.0)
                self.assertGreater(heights[1], heights[3])

    def test_pdf_preserves_explicit_newlines_in_text_and_table_cells(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        native = {
            "schema": "docvortex.middle", "schema_version": "2.0", "is_full_document": True,
            "metadata": {"file_suffix": "pdf", "producer": {"name": "mineru", "version": "4.2.3"}},
            "extensions": {"docvortex_layout": {"version": 1, "pages": [
                {"page_idx": 0, "width_pt": 260, "height_pt": 300}
            ]}},
            "pages": [{"page_idx": 0, "blocks": [
                {"type": "text", "index": 0, "bbox": [0.05, 0.05, 0.9, 0.35],
                 "content": [{"type": "text", "content": "LineOne\nLineTwo\r\nLineThree"}]},
                {"type": "table", "index": 1, "bbox": [0.05, 0.45, 0.9, 0.75],
                 "content": [{"type": "table_body", "index": 1, "bbox": [0.05, 0.45, 0.9, 0.75],
                              "content": "<table><tr><td>CellA\nCellB</td><td>100</td></tr></table>"}]},
            ]}],
        }
        with tempfile.TemporaryDirectory() as tmp, fitz.open() as src:
            source, target = (Path(tmp) / name for name in ("source.pdf", "result.pdf"))
            src.new_page(width=260, height=300)
            src.save(source)
            alternate, _ = render_document(source, target, native, {}, {}, "pdf_both")
            for rendered in (target, alternate):
                with fitz.open(rendered) as pdf:
                    page = pdf[0]
                    y1 = page.search_for("LineOne")[0].y0
                    y2 = page.search_for("LineTwo")[0].y0
                    y3 = page.search_for("LineThree")[0].y0
                    self.assertLess(y1, y2)
                    self.assertLess(y2, y3)
                    cy1 = page.search_for("CellA")[0].y0
                    cy2 = page.search_for("CellB")[0].y0
                    self.assertLess(cy1, cy2)

    def test_misclassified_swift_code_block_is_translated_and_rendered_as_text(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        swift_text = (
            "Instance Type and Transmission\n"
            "Notification (Transmission) of Original sent to SWIFT (ACK)\n"
            "Network Delivery Status : Network Ack\n"
            "Priority/Delivery : Normal\n"
            "------------------- Message Header -------------------\n"
            "Swift Input : FIN 799 Free Format Message\n"
            "Sender : FJIBHKHHXXX\n"
            "INDUSTRIAL BANK CO., LTD. HONG KONG BRANCH\n"
            "20: Transaction Reference Number\n"
            "112IB25000285-01\n"
            "PLEASE BE ADVISED THAT DOCUMENTS ACCEPTED TO MATURE ON (11.03.2026). "
            "WE WILL REMIT THE NET PROCEEDS ON DUE DATE AS PER YOUR INSTRUCTION.\n"
            "REGARDS\n"
            "TRADE FINANCE DEPT.\n"
            "------------------- Message Trailer -------------------\n"
            "{CHK:E38DF2ACC5A9}\n"
            "PKI Signature: MAC-Equivalent\n"
            "{1:F21FJIBHKHHAXXX3698703047}{4:{177:2509121627}{451:0}{108:SSTF00116459A076}}"
        )
        middle = {
            "schema": "docvortex.middle", "schema_version": "2.0", "is_full_document": True,
            "metadata": {"file_suffix": "pdf", "producer": {"name": "mineru", "version": "4.2.3"}},
            "extensions": {"docvortex_layout": {"version": 1, "pages": [
                {"page_idx": 0, "width_pt": 595, "height_pt": 842}
            ]}},
            "pages": [{"page_idx": 0, "blocks": [
                {"type": "code", "index": 3, "bbox": [0.178, 0.083, 0.896, 0.591],
                 "sub_type": "code", "guess_lang": "txt",
                 "content": [{"type": "code_body", "index": 3, "bbox": [0.178, 0.083, 0.896, 0.591],
                              "content": swift_text}]},
            ]}],
        }
        nodes, tables = translation_nodes(middle)
        self.assertEqual(middle["pages"][0]["blocks"][0]["type"], "text")
        texts = [node.item.source_text for node in nodes]
        self.assertIn("Instance Type and Transmission", texts)
        self.assertIn("Network Delivery Status : Network Ack", texts)
        self.assertIn("TRADE FINANCE DEPT.", texts)
        answers = {
            node.item.id: node.item.model_copy(update={
                "outcome": "translated",
                "target_text": "实例类型与传输" if node.item.source_text == "Instance Type and Transmission"
                else "贸易金融部" if node.item.source_text == "TRADE FINANCE DEPT."
                else node.item.source_text,
            })
            for node in nodes
        }
        apply_translations(nodes, tables, answers)
        with tempfile.TemporaryDirectory() as tmp, fitz.open() as src:
            source, target = (Path(tmp) / name for name in ("source.pdf", "result.pdf"))
            src.new_page(width=595, height=842)
            src.save(source)
            render_document(source, target, middle, {}, {}, "pdf_original")
            with fitz.open(target) as pdf:
                page = pdf[0]
                extracted = page.get_text()
                self.assertIn("实例类型与传输", extracted)
                self.assertIn("贸易金融部", extracted)
                self.assertIn("112IB25000285-01", extracted)
                # Ensure line breaks were preserved between first and later lines
                self.assertLess(page.search_for("实例类型与传输")[0].y0, page.search_for("贸易金融部")[0].y0)

    def test_code_heuristic_distinguishes_natural_language_from_real_code(self):
        # Misclassified natural language blocks (even if guess_lang is mistakenly set to 'swift' or 'yaml')
        self.assertTrue(is_natural_language_code(
            "Network Delivery Status : Network Ack\n"
            "PLEASE BE ADVISED THAT DOCUMENTS ACCEPTED TO MATURE ON (11.03.2026).\n"
            "WE WILL REMIT THE NET PROCEEDS ON DUE DATE.",
            guess_lang="swift",
        ))
        self.assertTrue(is_natural_language_code(
            "บริษัท ซิน หย่วน ต้า รับเบอร์\nเลขที่ RD25112502\nวันที่ 25/11/25",
            guess_lang="txt",
        ))
        # Real programming code must NOT be reclassified
        self.assertFalse(is_natural_language_code("def add(a, b):\n    return a + b", guess_lang="python"))
        self.assertFalse(is_natural_language_code(
            "function greet(name) {\n  const msg = 'Hello ' + name;\n  return msg;\n}", guess_lang="javascript"
        ))
        self.assertFalse(is_natural_language_code('{"status": "ok", "message": "Hello world"}', guess_lang="json"))
        self.assertFalse(is_natural_language_code(
            "SELECT id, full_name FROM customers WHERE status = 'ACTIVE';", guess_lang="sql"
        ))
        self.assertFalse(is_natural_language_code('<div class="note"><p>Hello world</p></div>', guess_lang="html"))
        self.assertFalse(is_natural_language_code("git status\npip install requests", guess_lang="bash"))
        # Inline code rescue vs protection
        doc = {
            "pages": [{"page_idx": 0, "blocks": [
                {"type": "text", "index": 0, "bbox": [0.1, 0.1, 0.9, 0.2], "content": [
                    {"type": "code_inline", "content": "Free Format Message"},
                    {"type": "code_inline", "content": "table_tracks.py"},
                ]}
            ]}]
        }
        nodes, _ = translation_nodes(doc)
        self.assertEqual([n.item.source_text for n in nodes], ["Free Format Message"])
        self.assertEqual(doc["pages"][0]["blocks"][0]["content"][0]["type"], "text")
        self.assertEqual(doc["pages"][0]["blocks"][0]["content"][1]["type"], "code_inline")

    def test_reports_mineru_task_error_without_changing_http_status(self):
        client = MinerUClient("http://mineru.test")
        reply = requests.Response()
        reply.status_code = 409
        reply.url = f"{client.base_url}/file_parse"
        reply._content = b'{"status":"failed","error":"NPU out of memory."}'
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "source.pdf"
            source.write_bytes(b"%PDF-fixture")
            with patch.object(client.session, "post", return_value=reply) as post:
                with self.assertLogs("doc_translate", level="WARNING") as logs:
                    with self.assertRaises(requests.HTTPError) as error:
                        client.parse_document(source)
        post.assert_called_once()
        self.assertIs(error.exception.response, reply)
        self.assertIn("NPU out of memory.", "\n".join(logs.output))

    def test_hybrid_high_includes_assets_in_one_request(self):
        with tempfile.TemporaryDirectory() as d:
            source = Path(d) / "source.pdf"
            source.write_bytes(b"%PDF-fixture")
            client = MinerUClient("http://mineru.test")
            with patch.object(client.session, "post") as post:
                post.return_value.json.return_value = {"schema": "docvortex.middle", "pages": []}
                client.parse_document(source)
        post.assert_called_once()
        form = post.call_args.kwargs["data"]
        self.assertEqual((form["backend"], form["effort"], form["parse_method"], form["return_images"]),
                         ("hybrid-engine", "high", "auto", "true"))

    def test_replace_table_text_keeps_cells_and_row_spans(self):
        html = '<table><tr><td rowspan="2">Fee</td><td>1,200.00</td></tr><tr><td>Fee</td></tr></table>'
        body = {"type": "table_body", "bbox": [20, 45, 195, 145],
                "lines": [{"spans": [{"type": "table", "html": html}]}]}
        middle, _, _ = unpack_document(raw_page([dict(type="table", bbox=[17, 45, 200, 145], blocks=[body])]),
                                       [(220, 300)])
        nodes, tables = translation_nodes(middle)
        items = [n.item for n in nodes]
        answers = {
            items[0].id: items[0].model_copy(update=dict(target_text="服务费", outcome="translated")),
            items[2].id: items[2].model_copy(update=dict(target_text="费用", outcome="translated")),
        }
        reports = apply_translations(nodes, tables, answers)
        exported = middle["pages"][0]["blocks"][0]["content"][0]["content"]
        self.assertEqual(exported, html.replace("Fee", "服务费", 1).replace("Fee", "费用", 1))
        self.assertEqual(reports[0]["protected"], 1)
        self.assertEqual(reports[0]["translated"], 2)

    def test_native_middle_json_keeps_the_official_geometry_and_styles(self):
        native = {
            "schema": "docvortex.middle", "schema_version": "2.0",
            "extensions": {"docvortex_layout": {"version": 1, "pages": [
                {"page_idx": 0, "width_pt": 220, "height_pt": 300}
            ]}},
            "pages": [{"page_idx": 0, "blocks": [
                dict(type="text", index=0, bbox=[.1, .2, .8, .3],
                     content=[dict(type="text", content="Invoice", styles=["bold"])])
            ]}]
        }
        middle, _, turns = unpack_document(native, [(220, 300)])
        nodes, tables = translation_nodes(middle)
        item = nodes[0].item
        apply_translations(nodes, tables, {item.id: item.model_copy(
            update=dict(target_text="发票", outcome="translated"))})
        self.assertEqual(turns, {})
        b = middle["pages"][0]["blocks"][0]
        self.assertEqual(b["bbox"], [.1,.2,.8,.3])
        self.assertEqual(b["content"], [dict(type="text", content="发票", styles=["bold"])])

    def test_default_original_and_opt_in_reflow_use_one_parse_and_translation(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        self.assertEqual(settings.RECONSTRUCT_MODE, "pdf_original")
        for mode in (None, "pdf_both"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                source = Path(d) / "source.pdf"
                output = Path(d) / "result.pdf"
                with fitz.open() as doc:
                    page = doc.new_page(width=220, height=300)
                    page.insert_text((20, 35), "Service fee")
                    page.insert_text((20, 80), "1,200.00")
                    doc.save(source)
                parser = Mock()
                parser.parse_document.return_value = raw_page([
                    block("Service fee", [15, 10, 150, 45]),
                    block("1,200.00", [15, 55, 115, 89]),
                ])
                translator = Mock()
                translator.translate_batch.side_effect = lambda request: TranslationBatchResponse(items=[
                    item.model_copy(update=dict(target_text="服务费", outcome="translated")) for item in request.items
                ])
                result = TranslationReconstructPipeline(parser, translator).process(source, output, mode=mode)
                parser.parse_document.assert_called_once_with(source.resolve(), source_lang="auto")
                translator.translate_batch.assert_called_once()
                self.assertEqual(result.line_count, 1)
                self.assertEqual(result.page_reports[0]["recognized_fields"], 2)
                with fitz.open(output) as doc:
                    self.assertEqual(doc[0].rect, fitz.Rect(0, 0, 220, 300))
                    self.assertIn("服务费", doc[0].get_text())
                    self.assertIn("1,200.00", doc[0].get_text())
                self.assertEqual(bool(result.secondary_output_path), mode == "pdf_both")

    def test_legacy_rotation_is_applied_once_without_reparsing(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as d:
            source, output = (Path(d) / p for p in ("source.pdf", "result.pdf"))
            with fitz.open() as doc:
                doc.new_page(width=220, height=300)
                doc.save(source)
            parser = Mock()
            parser.parse_document.return_value = raw_page([
                block("Invoice", [30, 35, 50, 170], angle=270),
            ])
            translator = Mock()
            translator.translate_batch.side_effect = lambda request: TranslationBatchResponse(items=[
                item.model_copy(update=dict(target_text="发票", outcome="translated")) for item in request.items
            ])
            result = TranslationReconstructPipeline(parser, translator).process(source, output)
            parser.parse_document.assert_called_once()
            with fitz.open(output) as fixed:
                self.assertEqual(fixed[0].rect, fitz.Rect(0, 0, 220, 300))
                self.assertIn("发票", fixed[0].get_text())
            self.assertEqual(result.page_reports[0]["recognition_turn"], 270)

    def test_missing_translation_keeps_the_whole_original_page(self):
        try:
            _renderer_python()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        with tempfile.TemporaryDirectory() as d:
            source, output = (Path(d) / p for p in ("source.pdf", "result.pdf"))
            with fitz.open() as doc:
                doc.new_page(width=220, height=300).insert_text((20, 35), "Source invoice")
                doc.save(source)
            parser = Mock()
            parser.parse_document.return_value = raw_page([block("Invoice", [15, 12, 90, 40])])
            translator = Mock()
            translator.translate_batch.return_value = TranslationBatchResponse()
            result = TranslationReconstructPipeline(parser, translator).process(source, output)
            self.assertEqual(output.read_bytes(), source.read_bytes())
            self.assertTrue(result.page_reports[0]["original_source_page"])


class TranslationTests(unittest.TestCase):
    def test_llm_recovers_original_echoes_by_id_and_protects_values(self):
        fields = ("ORIGINAL", "发票", "Payment F123456 USD 1,200.50", "Port A123456", "ACME LTD",
                  "客户：JOHN SMITH", "供应商：SOME HOLDINGS (NORTH", "JOHN MARC DOE")
        items = [TranslationItem(id=str(i), source_text=text, bbox=BBox.from_sequence([0, 0, 1, 1]))
                 for i, text in enumerate(fields)]
        client = LLMTranslatorClient(cache_enabled=False)
        reviews = [
            dict(id=4, reason="translated", text="约翰·马克·多伊"),
            dict(id=3, reason="translated", text="客户姓名：JOHN SMITH"),
            dict(id=2, reason="translated", text="港口 B123456"),
            dict(id=1, reason="translated", text="付款 ⟦E0⟧"),
            dict(id=0, reason="translated", text="正本"),
        ]
        with patch.multiple("src.services.dedicated_translator.settings", LLM_BATCH_SIZE=12, TRANSLATION_WORKERS=8), \
                patch.object(client, "_request", side_effect=lambda texts, *_: texts), \
                patch.object(client, "_complete", return_value={"results": reviews}) as review:
            result = client.translate_batch(TranslationBatchRequest(source_lang="en", items=items))
        self.assertEqual([i.target_text for i in result.items],
                         ["正本", "发票", "付款 F123456 USD 1,200.50", *fields[3:]])
        self.assertEqual([i.outcome for i in result.items],
                         ["translated", "already_target", "translated", "model_identity", "proper_name_or_address",
                          "already_target", "ocr_unclear", "proper_name_or_address"])
        self.assertEqual(len(review.call_args.args[1]["fields"]), 5)

    def test_llm_review_rejects_duplicate_ids_and_duplicate_amount_tokens(self):
        client = LLMTranslatorClient(cache_enabled=False)
        items = [TranslationItem(id=str(i), source_text=text, source_lang="en", outcome="model_identity",
                                 target_text=text, bbox=BBox.from_sequence([0, 0, 1, 1]))
                 for i, text in enumerate(("Original", "USD 15.50 due"))]
        replies = [dict(id=0, reason="translated", text="正本"), dict(id=0, reason="translated", text="副本"),
                   dict(id=1, reason="translated", text="应付 ⟦E0⟧ ⟦E0⟧")]
        with patch.object(client, "_complete", return_value={"results": replies}):
            result = client.recover_untranslated(TranslationBatchRequest(items=items), TranslationBatchResponse(items=items))
        self.assertEqual(result.items, items)

    def test_llm_review_uses_same_page_context_and_preserves_markers(self):
        fields = ((0, "IV)"), (1, "Invoice total 1,200.50"), (1, "PAID"), (2, "Next page"))
        items = [TranslationItem(id=str(i), page_idx=page, source_text=text, source_lang="en", outcome="model_identity",
                                 target_text=text, bbox=BBox.from_sequence([0, 0, 1, 1]))
                 for i, (page, text) in enumerate(fields)]
        client = LLMTranslatorClient(cache_enabled=False)
        reply = {"results": [dict(id=0, reason="translated", text="已支付")]}
        with patch.object(client, "_complete", return_value=reply) as review:
            result = client.recover_untranslated(TranslationBatchRequest(items=items),
                                                 TranslationBatchResponse(items=[items[0], items[2]]))
        self.assertEqual(result.items[0].outcome, "code_or_unit")
        self.assertEqual(result.items[1].target_text, "已支付")
        self.assertEqual(review.call_args.args[1]["fields"][0]["nearby"], ["Invoice total [value]"])

    def test_timeout_fallback_only_retries_the_timed_out_fields(self):
        box = BBox.from_sequence([0, 0, 1, 1])
        args = [TranslationItem(id=str(index), source_text=text, bbox=box)
                for index, text in enumerate(("Fee", "Payment", "Invoice", "Shipment"))]
        request = TranslationBatchRequest(items=args, source_lang="en", target_lang="zh")
        primary = DedicatedTranslatorClient(cache_enabled=False)
        local = Mock()
        local.languages = {"en", "zh"}
        local.translate_batch.return_value = TranslationBatchResponse(
            items=[args[2].model_copy(update={"outcome": "translated", "target_text": "发票"}),
                   args[3].model_copy(update={"outcome": "model_identity", "target_text": "Shipment"})],
        )

        def reply(texts, *_):
            if texts == ["Invoice"]:
                raise requests.ReadTimeout()
            if texts == ["Payment"]:
                raise ValueError("invalid response")
            return ["费用"]

        with patch.multiple("src.services.dedicated_translator.settings", LLM_BATCH_SIZE=1, TRANSLATION_WORKERS=1), \
                patch.object(primary, "_request", side_effect=reply) as remote:
            result = TimeoutFallbackTranslator(primary, local).translate_batch(request)
        self.assertEqual(remote.call_count, 3)
        self.assertEqual([item.id for item in local.translate_batch.call_args.args[0].items], ["2", "3"])
        self.assertEqual([item.target_text for item in result.items], ["费用", "Payment", "发票", "Shipment"])
        self.assertEqual([item.outcome for item in result.items],
                         ["translated", "service_error", "translated", "model_identity"])
        self.assertEqual(result.fallback_translated, 1)

    def test_ambiguous_values_leave_standard_money_and_calendar_dates_alone(self):
        text = "93,415.21 108.361.64 12.05.2026 108.361,64 1O8,361.64"
        self.assertEqual(dict(ambiguous_amounts(text, table=True)), {"108.361.64": 1, "1O8,361.64": 1})
        self.assertFalse(ambiguous_amounts("Version 1.234.56"))

    def test_source_defaults_follow_script_or_words(self):
        self.assertEqual(identify_source("จำนวนเงินรวม 1,200.00"), "th")
        self.assertEqual(identify_source("Fecha de factura, importe total"), "es")
        self.assertEqual(identify_source("Rechnung für die Lieferung"), "de")

    def test_exact_dedup_keeps_identifiers_with_the_same_field(self):
        box = BBox.from_sequence([0, 0, 1, 1])
        items = [TranslationItem(id=str(i), source_text=text, bbox=box)
                 for i,text in enumerate(("Invoice F123456", "Invoice F123456", "1,200.00"))]
        client = DedicatedTranslatorClient(cache_enabled=False)
        with patch.object(client, "_request", return_value=["发票 ⟦E0⟧"]) as request:
            result = client.translate_batch(TranslationBatchRequest(source_lang="en", items=items))
        request.assert_called_once_with(["Invoice ⟦E0⟧"], "en", "zh", "auto")
        self.assertEqual([i.target_text for i in result.items], ["发票 F123456", "发票 F123456", "1,200.00"])
        self.assertEqual(result.items[2].outcome, "protected")

    def test_invalid_ordered_reply_does_not_fill_a_different_cell(self):
        box = BBox.from_sequence([0, 0, 1, 1])
        request = TranslationBatchRequest(items=[
            TranslationItem(id="a", source_text="Payment", bbox=box),
            TranslationItem(id="b", source_text="Invoice", bbox=box),
        ])
        client = DedicatedTranslatorClient(cache_enabled=False)
        with patch.object(client.session, "post") as response:
            response.return_value.json.return_value = ["不完整"]
            response = client.translate_batch(request)
        self.assertEqual([i.outcome for i in response.items], ["service_error", "service_error"])

    def test_official_pdf_sanitizes_control_chars_and_resolves_bundled_font(self):
        raw_middle = {
            "pages": [{"page_idx": 0, "blocks": [
                {"type": "text", "content": [{"type": "text", "content": "Line1\r\nLine2\u2029\x85\x00\x0b\x1f"}]},
                {"type": "table_body", "content": "<table><tr><td>A\r\nB\x00\x0c</td></tr></table>",
                 "image_base64": "YWJj"},
            ]}],
        }
        cleaned = _sanitize_middle(raw_middle)
        self.assertEqual(cleaned["pages"][0]["blocks"][0]["content"][0]["content"], "Line1\nLine2\n\n")
        self.assertEqual(cleaned["pages"][0]["blocks"][1]["content"], "<table><tr><td>A\nB</td></tr></table>")
        self.assertEqual(cleaned["pages"][0]["blocks"][1]["image_base64"], "YWJj")
        # Input middle dict must not be mutated in place.
        self.assertIn("\x00", raw_middle["pages"][0]["blocks"][0]["content"][0]["content"])

        resolved = _resolve_render_font(None, system_font=Path("/nonexistent/Arial Unicode.ttf"))
        self.assertTrue(resolved.endswith("assets/fonts/GoNotoCurrent-Regular.ttf"))

        try:
            _renderer_python()
        except RuntimeError:
            return
        native = {
            "schema": "docvortex.middle", "schema_version": "2.0", "is_full_document": True,
            "metadata": {"file_suffix": "pdf", "producer": {"name": "mineru", "version": "4.2.3"}},
            "extensions": {"docvortex_layout": {"version": 1, "pages": [
                {"page_idx": 0, "width_pt": 260, "height_pt": 300}
            ]}},
            "pages": [{"page_idx": 0, "blocks": [
                {"type": "text", "index": 0, "bbox": [0.05, 0.05, 0.9, 0.35],
                 "content": [{"type": "text", "content": "CleanA\r\nCleanB\x00\x0b\u2029CleanC"}]},
                {"type": "table", "index": 1, "bbox": [0.05, 0.45, 0.9, 0.75],
                 "content": [{"type": "table_body", "index": 1, "bbox": [0.05, 0.45, 0.9, 0.75],
                              "content": "<table><tr><td>RowA\r\nRowB\x00\x0c</td><td>99</td></tr></table>"}]},
            ]}],
        }
        with tempfile.TemporaryDirectory() as tmp, fitz.open() as src:
            source, target = (Path(tmp) / name for name in ("source.pdf", "result.pdf"))
            src.new_page(width=260, height=300)
            src.save(source)
            render_document(source, target, native, {}, {}, "pdf_original")
            with fitz.open(target) as pdf:
                text = pdf[0].get_text()
                self.assertIn("CleanA", text)
                self.assertIn("CleanB", text)
                self.assertIn("CleanC", text)
                self.assertIn("RowA", text)
                self.assertIn("RowB", text)
