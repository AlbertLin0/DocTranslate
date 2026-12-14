"""Export official MinerU PDF directly through its DocVortex runtime."""

from base64 import b64decode
from binascii import Error as Base64Error
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import re
import shutil
import subprocess
import sys

import pymupdf as fitz

from src.config.settings import settings


LAYOUT_MODES = {"pdf_original", "pdf_reflow", "pdf_both"}
_BUNDLED_FONT = Path(__file__).resolve().parents[2] / "assets" / "fonts" / "GoNotoCurrent-Regular.ttf"
_SYSTEM_FONT = Path("/Library/Fonts/Arial Unicode.ttf")
_XML_ILLEGAL_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff\ufffe\uffff]")
_BINARY_KEYS = frozenset({"image_base64", "image_path"})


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


def _sanitize_middle(value):
    if isinstance(value, str):
        return _sanitize_pdf_text(value)
    if isinstance(value, list):
        return [_sanitize_middle(item) for item in value]
    if isinstance(value, dict):
        return {
            key: (item if key in _BINARY_KEYS else _sanitize_middle(item))
            for key, item in value.items()
        }
    return value


def _resolve_render_font(configured=None, *, system_font=_SYSTEM_FONT, bundled_font=_BUNDLED_FONT):
    if configured:
        return str(configured)
    if system_font.is_file():
        return str(system_font)
    if bundled_font.is_file():
        return str(bundled_font)
    return ""


def _renderer_python():
    root = Path(__file__).resolve().parents[2]
    if settings.MINERU_RENDER_PYTHON:
        return Path(settings.MINERU_RENDER_PYTHON).expanduser()
    if find_spec("docvortex"):
        return Path(sys.executable)
    local = root / ".venv-mineru-render" / "bin" / "python"
    if local.is_file():
        return local
    raise RuntimeError("缺少官方 PDF 排版环境，请安装 requirements-mineru-render.txt")


def _save_assets(folder, assets):
    for key, payload in assets.items():
        path = (folder / key).resolve()
        if path.is_relative_to(folder) and isinstance(payload, str) and payload:
            data = payload.split(",", 1)[-1] if payload.startswith("data:") else payload
            try:
                decoded = b64decode(data)
            except (Base64Error, ValueError):
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(decoded)


def _restore_pages(path, source, turns, missing):
    """Restore page orientation for legacy MinerU, or transfer a wholly unparsed source page."""
    with fitz.open(path) as document, fitz.open(source) as original:
        if len(document) != len(original):
            raise ValueError("MinerU 官方原版页数与输入不一致")
        fix = any(turns.values()) or missing
        resize = any(abs(a.rect.width - b.rect.width) > .01 or abs(a.rect.height - b.rect.height) > .01
                     for a, b in zip(document, original))
        if not fix and not resize:
            return
        replacement = path.with_name(f"{path.stem}_pages.pdf")
        for index, page in enumerate(document):
            if turn := turns.get(index, 0):
                page.set_rotation(turn)
                page.remove_rotation()
            if index not in missing:
                rect = original[index].rect
                if (abs(page.rect.width - rect.width) < 1 and abs(page.rect.height - rect.height) < 1
                        and page.rect != rect):
                    page.set_mediabox(fitz.Rect(0, 0, rect.width, rect.height))
        if missing:
            with fitz.open() as joined:
                for index in range(len(original)):
                    base = original if index in missing else document
                    joined.insert_pdf(base, from_page=index, to_page=index)
                joined.save(replacement)
        else:
            document.save(replacement)
    replacement.replace(path)


def render_document(source, output, middle, assets, turns, mode, debug_dir=None, preserve_pages=()):
    """Use official PDF bytes as the product. There is no text-box composition."""
    runtime = _renderer_python()
    worker = Path(__file__).resolve().parents[1] / "rendering" / "mineru_pdf_worker.py"
    font = _resolve_render_font(settings.MINERU_RENDER_FONT)
    layouts = ("original", "reflow") if mode == "pdf_both" else (mode.removeprefix("pdf_"),)
    alternate = output.with_name(f"{output.stem}_reflow.pdf") if mode == "pdf_both" else None
    if alternate and alternate.resolve() == source.resolve():
        raise ValueError("阅读版路径与原件冲突")
    diagnostics = {}
    with TemporaryDirectory(prefix=".mineru_", dir=output.parent) as temp:
        folder = Path(temp).resolve()
        data = folder / "middle.json"
        data.write_text(json.dumps(_sanitize_middle(middle), ensure_ascii=False), encoding="utf-8")
        _save_assets(folder / "assets", assets)
        for layout in layouts:
            path = folder / f"{layout}.pdf"
            missing = set(preserve_pages) | {page["page_idx"] for page in middle["pages"] if not page["blocks"]}
            if layout == "original" and len(missing) == len(middle["pages"]):
                shutil.copyfile(source, path)
                path.replace(output)
                diagnostics[layout] = []
                continue
            result = subprocess.run([str(runtime), str(worker), str(data), str(path), layout, font],
                                    capture_output=True, text=True, timeout=300)
            if result.returncode:
                raise RuntimeError(f"MinerU 官方 {layout} 导出失败\n{result.stderr[-3000:]}")
            report = path.with_suffix(".json")
            diagnostics[layout] = json.loads(report.read_text(encoding="utf-8"))
            if debug_dir:
                (debug_dir / f"pdf_{layout}_diagnostics.json").write_bytes(report.read_bytes())
            if layout == "original":
                _restore_pages(path, source, turns, missing)
            path.replace(alternate if layout == "reflow" and alternate else output)
    return alternate, diagnostics
