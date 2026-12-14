"""Adapt MinerU's older wire format and replace text in official MiddleJson."""

from collections import Counter
from dataclasses import dataclass
from html import escape
from html.parser import HTMLParser
import json
from math import isfinite
import re

from src.schemas.bbox import BBox
from src.schemas.translation import TranslationItem
from src.config.languages import base_tag
from src.services.entity_protector import ambiguous_amounts, is_non_translatable, mark_review_amounts


def _decode(value):
    return json.loads(value) if isinstance(value, str) else value


def _rotate_box(box, turn):
    x, y, r, b = box
    return {
        90: (y, 1-r, b, 1-x),
        180: (1-r, 1-b, 1-x, 1-y),
        270: (1-b, x, 1-y, r),
    }.get(turn, box)


def _box(bounds, size, turn):
    if not bounds or len(bounds) != 4 or not all(isinstance(n, (int, float)) and isfinite(n) for n in bounds):
        return None
    values = [max(0, min(1, n / size[i % 2])) for i, n in enumerate(bounds)]
    if values[0] < values[2] and values[1] < values[3]:
        return list(_rotate_box(values, turn))
    return None


def _spans(block):
    spans = []
    for line in block.get("lines", ()):
        content = line.get("spans", ())
        text = "".join(s.get("content") or s.get("text") or "" for s in content
                       if s.get("type") in ("text", "inline_equation", "interline_equation"))
        if text.strip():
            spans.append(text.strip())
    return [dict(type="text", content=" ".join(spans))] if spans else []


_VISUALS = {"table", "image", "chart"}
_AUX = {"header", "footer", "page_footnote", "page_number", "aside_text"}


def _legacy_block(block, size, turn):
    kind = block.get("type", "text")
    box = _box(block.get("bbox"), size, turn)
    if box is None:
        return []
    if kind in ("list", "index"):
        return [item for child in block.get("blocks", ()) for item in _legacy_block(child, size, turn)]
    if kind in _VISUALS:
        children = [item for child in block.get("blocks", ()) for item in _legacy_block(child, size, turn)]
        body = next((item for item in children if item["type"] == f"{kind}_body"), None)
        if body is None and block.get("lines"):
            direct = _legacy_block(dict(block, type=f"{kind}_body"), size, turn)
            if direct:
                body = direct[0]
                children.insert(0, body)
        if body:
            return [{"type": kind, "bbox": body["bbox"], "content": children}]
        return [dict(child, type="text") for child in children]
    if kind in ("table_body", "image_body", "chart_body", "interline_equation"):
        spans = [s for line in block.get("lines", ()) for s in line.get("spans", ())]
        content = next((s["html"] for s in spans if s.get("html")), "")
        if kind == "interline_equation":
            kind = "equation"
            content = next((s["content"] for s in spans if s.get("content")), "")
        item = dict(type=kind, bbox=box, content=content)
        path = next((s["image_path"] for s in spans if s.get("image_path")), None)
        if path:
            item["image_path"] = path
        embedded = next((s["image_base64"] for s in spans if s.get("image_base64")), None)
        if embedded:
            item["image_base64"] = embedded
        if kind == "table_body":
            tracks = block.get("table_geometry") or next(
                (s["table_geometry"] for s in spans if s.get("table_geometry")), None)
            if isinstance(tracks, dict):
                item["table_geometry"] = tracks
        return [item] if path or embedded or content or kind == "image_body" else []
    spans = _spans(block)
    if not spans:
        return []
    if kind == "title":
        return [dict(type="paragraph_title", bbox=box, level=max(2, min(6, block.get("level") or 2)), content=spans)]
    if kind not in _AUX and not any(kind == f"{visual}_{suffix}" for visual in _VISUALS
                                    for suffix in ("caption", "footnote")):
        kind = "text"
    return [dict(type=kind, bbox=box, content=spans)]


def _block_angle(block):
    if block.get("angle") is not None:
        return block["angle"]
    kind = block.get("type")
    if kind in ("table", "chart"):
        return next((child.get("angle") for child in block.get("blocks", ())
                     if child.get("type") == f"{kind}_body"), None)
    return None


def _legacy_pages(middle, source_sizes):
    source = {page.get("page_idx", i): page for i, page in enumerate(middle["pdf_info"])}
    pages, geometry, turns, tables = [], [], {}, {}
    for index, (width, height) in enumerate(source_sizes):
        raw = source.get(index, {})
        blocks = list(raw.get("preproc_blocks", raw.get("para_blocks", ())))
        included = {(b.get("type"), tuple(b.get("bbox", ()))) for b in blocks}
        blocks.extend(b for b in raw.get("discarded_blocks", ())
                      if b.get("type") in _AUX and (b.get("type"), tuple(b.get("bbox", ()))) not in included)
        angles = Counter(angle for block in blocks if block.get("type") != "image"
                         and (angle := _block_angle(block)) in (0, 90, 180, 270))
        turn = angles.most_common(1)[0][0] if angles else 0
        if angles and 2 * angles[turn] <= sum(angles.values()):
            turn = 0
        turns[index] = turn
        size = raw.get("page_size") or (width, height)
        output = [item for block in blocks for item in _legacy_block(block, size, turn)]
        next_index = 0
        for item in output:
            item["index"] = next_index
            next_index += 1
            if item["type"] in _VISUALS:
                for child in item["content"]:
                    if child["type"] == f"{item['type']}_body":
                        child["index"] = item["index"]
                        tracks = child.pop("table_geometry", None)
                        if turn and child["type"] == "table_body" and (child.get("image_path") or child.get("image_base64")):
                            tracks = {**(tracks or {}), "crop_rotation": turn}
                        if tracks:
                            tables.setdefault(str(index), {})[str(item["index"])] = tracks
                    else:
                        child["index"] = next_index
                        next_index += 1
            elif tracks := item.pop("table_geometry", None):
                tables.setdefault(str(index), {})[str(item["index"])] = tracks
        if turn in (90, 270):
            width, height = height, width
        pages.append(dict(page_idx=index, blocks=output))
        layout = dict(page_idx=index, width_pt=width, height_pt=height)
        if turn:
            layout["image_rotations"] = {str(b["index"]): -turn % 360 for b in output if b["type"] in {"image", "image_body"}}
        geometry.append(layout)
    return pages, geometry, turns, tables


def unpack_document(raw, source_sizes):
    """Return the official document, MinerU-supplied assets and legacy page orientations."""
    result = next(iter(raw.get("results", {}).values()), raw)
    middle = _decode(result.get("middle_json", result))
    assets = (raw.get("images") or {}) | (result.get("images") or {})
    if middle.get("schema") == "docvortex.middle":
        return middle, assets, {}
    if "pdf_info" not in middle:
        raise ValueError("MinerU 未返回可渲染的 MiddleJson")
    pages, geometry, turns, tables = _legacy_pages(middle, source_sizes)
    extensions = {"docvortex_layout": dict(version=1, pages=geometry)}
    if tables:
        extensions["mineru_table_geometry"] = tables
    return dict(
        schema="docvortex.middle", schema_version="2.0", is_full_document=True,
        metadata=dict(file_suffix="pdf", producer=dict(name="MinerU", version=raw.get("version") or "legacy")),
        extensions=extensions, pages=pages,
    ), assets, turns


class _TableText(HTMLParser):
    """Only replace text inside td/th. Retain all tags and attributes, including spans."""

    def __init__(self, html):
        super().__init__()
        self.parts = []
        self.cells = []
        self.in_cell = False
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.parts.append(self.get_starttag_text())
        if tag in ("td", "th"):
            self.in_cell = True

    def handle_startendtag(self, tag, attrs):
        self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        self.parts.append(f"</{tag}>")
        if tag in ("td", "th"):
            self.in_cell = False

    def handle_data(self, data):
        if self.in_cell and data.strip():
            self.cells.append((len(self.parts), data))
        self.parts.append(escape(data, quote=False))


@dataclass
class _Node:
    item: TranslationItem
    destination: dict | list
    key: str | int

    def replace(self, value):
        source = self.item.source_text
        if isinstance(self.destination, list):
            value = escape(value, quote=False)
        original = self.destination[self.key]
        self.destination[self.key] = original.replace(escape(source, quote=False) if isinstance(self.destination, list)
                                                     else source, value, 1)


_PLAIN_CODE_LANGS = frozenset({"", "txt", "text", "plain", "plaintext", "unknown", "none", "other", "log"})
_NON_ASCII_SCRIPT_RE = re.compile(
    r"[\u0E00-\u0E7F\u3400-\u9FFF\u0400-\u04FF\u0600-\u06FF\uAC00-\uD7AF\u3040-\u30FF\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u00FF]"
)
_CAMEL_CASE_RE = re.compile(r"[a-z][A-Z]")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u00FF_]{2,}")
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][A-Za-z0-9:-]*(?:\s+[^<>]*)?>")
_CODE_LINE_PATTERNS = (
    re.compile(r"^\s*(?:#!|#(?:include|define|ifdef|ifndef|endif|pragma)\b)"),
    re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:def|class|function|fn|func|interface|struct|enum|trait|impl|package|namespace|typedef)\s+[A-Za-z_]\w*"),
    re.compile(r"^\s*(?:import\s+[A-Za-z_{\"'\*]|from\s+[A-Za-z_.]\S*\s+import\b)"),
    re.compile(r"^\s*(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?(?:async\s+)?(?:class|interface|void|int|str|string|bool|boolean|def|func|fn)\b"),
    re.compile(r"^\s*(?:const|let|var)\s+[A-Za-z_]\w*\s*(?::\s*[\w.<>\[\]]+\s*)?="),
    re.compile(r"^\s*(?:if|else\s+if|elif|for|while|switch|catch)\s*\([^)]*\)\s*(?:\{|:|$)"),
    re.compile(r"^\s*(?:elif\s+.+|except(?:\s+[^:]+)?|finally)\s*:\s*$|^\s*\}\s*(?:else|catch|finally)\b"),
    re.compile(r"^\s*(?:return|throw|raise)\s+(?:[^A-Z\n]*;|[a-z_]\w*(?:\s*[(\[.]|\s*$))"),
    re.compile(r"^\s*(?://|/\*|\*/)"),
    re.compile(r"(?:===|!==|==|!=|=>|->|::|&&|\|\||\+=|-=|:=|<<|>>)"),
    re.compile(r"(?:[=(]|->|::|\breturn\b).+;\s*(?://.*)?$"),
    re.compile(r"^\s*[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\s*\(|^\s*[a-z_]\w*\s*=\s*[^=\s]"),
    re.compile(r"(?i)\bSELECT\b.+\bFROM\b|^\s*(?i:INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|CREATE\s+TABLE|ALTER\s+TABLE)\b"),
    re.compile(r"^\s*(?:\$\s*)?(?:sudo|git|npm|yarn|pnpm|pip3?|conda|docker|kubectl|curl|wget|chmod|chown|export|mkdir|rm\s+-|python3?|node)\s+\S"),
)
_INLINE_CODE_SYNTAX_RE = re.compile(r"[_\(\)\[\]\{\};=/\\<>`$@]|::|->|=>|--")


def _natural_words(line: str) -> list[str]:
    words = []
    for token in _WORD_TOKEN_RE.findall(line):
        if "_" in token or _CAMEL_CASE_RE.search(token):
            continue
        words.append(token)
    return words


def is_natural_language_code(text: str, guess_lang: str | None = None) -> bool:
    """Detect natural-language text blocks that MinerU misclassified as `code`."""
    stripped = (text or "").strip()
    if not stripped or is_non_translatable(stripped):
        return False

    # Rule 1a: valid JSON objects/arrays stay code.
    if (stripped[0] == "{" and stripped[-1] == "}") or (stripped[0] == "[" and stripped[-1] == "]"):
        try:
            json.loads(stripped)
            return False
        except ValueError:
            pass

    lines = [line.strip() for line in stripped.replace("\r\n", "\n").replace("\r", "\n").split("\n") if line.strip()]
    total = len(lines)
    if not total:
        return False

    # Rule 1b: HTML/XML markup blocks stay code.
    tag_lines = sum(1 for line in lines if _HTML_TAG_RE.search(line))
    if len(_HTML_TAG_RE.findall(stripped)) >= 2 and tag_lines / total >= 0.4:
        return False

    # Rule 1c: strong programming-syntax guard.
    code_lines = sum(1 for line in lines if any(pattern.search(line) for pattern in _CODE_LINE_PATTERNS))
    code_ratio = code_lines / total
    if (code_lines >= 2 and code_ratio >= 0.25) or (total <= 3 and code_lines >= 1 and code_ratio >= 0.5):
        return False

    # Rule 2 & 3: natural-language evidence vs MinerU's `guess_lang`.
    non_ascii_count = len(_NON_ASCII_SCRIPT_RE.findall(stripped))
    multi_word_lines = 0
    sentence_lines = 0
    for line in lines:
        words = _natural_words(line)
        if len(words) >= 2:
            multi_word_lines += 1
        if len(words) >= 4:
            sentence_lines += 1
    prose_ratio = multi_word_lines / total
    is_plain_lang = (guess_lang or "").strip().lower() in _PLAIN_CODE_LANGS

    if is_plain_lang:
        return (
            (non_ascii_count >= 2 and code_ratio < 0.2)
            or (sentence_lines >= 1 and code_lines == 0)
            or (multi_word_lines >= 2 and prose_ratio >= 0.25)
            or (total <= 3 and multi_word_lines >= 1 and code_lines == 0)
        )
    return code_lines == 0 and (
        non_ascii_count >= 4
        or (sentence_lines >= 1 and multi_word_lines >= 2 and prose_ratio >= 0.45)
    )


def _is_natural_inline_code(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped or is_non_translatable(stripped) or _INLINE_CODE_SYNTAX_RE.search(stripped):
        return False
    if _NON_ASCII_SCRIPT_RE.search(stripped):
        return True
    return len(_natural_words(stripped)) >= 2


def _text_spans_from_lines(content: str) -> list[dict]:
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    spans = []
    for idx, line in enumerate(lines):
        if idx > 0:
            spans.append({"type": "text", "content": "\n"})
        if line:
            spans.append({"type": "text", "content": line})
    return spans or [{"type": "text", "content": content}]


def _normalize_inline_spans(items: list) -> None:
    for child in items:
        if not isinstance(child, dict):
            continue
        child_type = child.get("type")
        content = child.get("content")
        if child_type == "code_inline" and isinstance(content, str) and _is_natural_inline_code(content):
            child["type"] = "text"
        elif isinstance(content, list):
            _normalize_inline_spans(content)


def normalize_misclassified_code_blocks(middle: dict) -> int:
    """Downgrade natural-language `code` / `code_inline` nodes to `text` so they translate and wrap properly."""
    converted = 0
    for page in middle.get("pages", ()):
        blocks = page.get("blocks")
        if not isinstance(blocks, list):
            continue
        updated = []
        for block in blocks:
            if not isinstance(block, dict):
                updated.append(block)
                continue
            block_type = block.get("type")
            content = block.get("content")
            if block_type == "code" and isinstance(content, list):
                body = next(
                    (child for child in content if isinstance(child, dict) and child.get("type") == "code_body"),
                    None,
                )
                if (
                    body is not None
                    and isinstance(body.get("content"), str)
                    and is_natural_language_code(body["content"], block.get("guess_lang"))
                ):
                    converted += 1
                    for child in content:
                        if not isinstance(child, dict):
                            continue
                        if child is body:
                            updated.append({
                                "type": "text",
                                "index": body.get("index", block.get("index")),
                                "bbox": body.get("bbox") or block.get("bbox"),
                                "content": _text_spans_from_lines(body["content"]),
                            })
                        elif isinstance(child.get("content"), list):
                            _normalize_inline_spans(child["content"])
                            updated.append({
                                "type": "text",
                                "index": child.get("index", block.get("index")),
                                "bbox": child.get("bbox") or block.get("bbox"),
                                "content": child["content"],
                            })
                    continue
            elif (
                block_type == "code_body"
                and isinstance(content, str)
                and is_natural_language_code(content, block.get("guess_lang"))
            ):
                converted += 1
                updated.append({
                    "type": "text",
                    "index": block.get("index"),
                    "bbox": block.get("bbox"),
                    "content": _text_spans_from_lines(content),
                })
                continue
            if isinstance(content, list):
                _normalize_inline_spans(content)
            updated.append(block)
        page["blocks"] = updated
    return converted


def translation_nodes(middle):
    """Use stable node IDs, so duplicate text can share a response without sharing a position."""
    normalize_misclassified_code_blocks(middle)
    nodes, tables = [], []
    metadata = middle.get("metadata", {})
    languages = (metadata.get("document") or {}).get("languages") or []
    document_language = metadata.get("language") or (languages[0] if len(languages) == 1 else None)
    for page in middle["pages"]:
        index = page["page_idx"]
        def add(text, parent, key, path, kind, bbox):
            nodes.append(_Node(TranslationItem(
                id=f"p{index}_{path}", page_idx=index, source_text=text.strip(),
                block_type=kind, bbox=BBox.from_sequence(bbox or (0, 0, 1, 1)),
                source_lang=page.get("language") or document_language,
            ), parent, key))
        def visit(node, path, bbox=None, kind="text"):
            node_type = node.get("type")
            content = node.get("content")
            bbox = node.get("bbox") or bbox
            if node_type == "table_body" and isinstance(content, str) and content:
                table = _TableText(content)
                tables.append((node, table))
                for slot, text in table.cells:
                    add(text, table.parts, slot, f"{path}_{slot}", "table", bbox)
            elif node_type == "text" and isinstance(content, str) and content.strip():
                add(content, node, "content", path, kind, bbox)
            elif isinstance(content, list):
                for i, child in enumerate(content):
                    if isinstance(child, dict):
                        visit(child, f"{path}_{i}", bbox, node_type or kind)
        for i, block in enumerate(page["blocks"]):
            visit(block, str(i))
    return nodes, tables


_AMOUNT_REVIEW = {
    "zh": "〔金额待核〕", "es": " [importe por verificar]", "th": " [ตรวจสอบยอดเงิน]",
    "de": " [Betrag prüfen]", "fr": " [montant à vérifier]", "ru": " [проверить сумму]",
    "tr": " [tutarı kontrol edin]", "pl": " [sprawdź kwotę]",
}


def apply_translations(nodes, tables, answers, *, target_lang="zh", amount_warnings=None):
    stats = {}
    for node in nodes:
        item = node.item
        report = stats.setdefault(item.page_idx, Counter())
        report["recognized_fields"] += 1
        value = item.source_text
        ambiguous = ambiguous_amounts(value, table=item.block_type == "table")
        if is_non_translatable(item.source_text):
            report["protected"] += 1
        else:
            report["submitted"] += 1
            answer = answers.get(item.id)
            if answer and answer.outcome == "translated" and answer.target_text:
                if ambiguous and ambiguous != ambiguous_amounts(answer.target_text, table=True):
                    report["protected_value_missing"] += 1
                else:
                    value = answer.target_text
                    report["translated"] += 1
            else:
                report[answer.outcome if answer else "missing_result"] += 1
        if ambiguous:
            report["ambiguous_amounts"] += sum(ambiguous.values())
            if amount_warnings is not None:
                amount_warnings.setdefault(item.page_idx, []).extend(
                    {"field_id": item.id, "value": raw_value, "occurrences": count}
                    for raw_value, count in ambiguous.items()
                )
            value = mark_review_amounts(value, ambiguous, _AMOUNT_REVIEW.get(base_tag(target_lang), " [verify amount]"))
        if value != item.source_text:
            node.replace(value)
    for node, table in tables:
        node["content"] = "".join(table.parts)
    return stats
