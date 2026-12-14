"""Render strict MiddleJson with the official PDF engine in an isolated runtime."""

import json
import sys
from dataclasses import asdict
from pathlib import Path

from docvortex.render import PdfLayout, render_pdf
from docvortex.render._internal.pdf.diagnostics import collect_pdf_diagnostics
from docvortex.schema import MiddleJson


def main():
    source, destination, layout = sys.argv[1:4]
    source, destination = Path(source), Path(destination)
    if len(sys.argv) > 4 and sys.argv[4]:
        from docvortex.render._internal.pdf.styles import UNICODE_FALLBACK_FONT
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont

        pdfmetrics.registerFont(TTFont(UNICODE_FALLBACK_FONT, sys.argv[4]))
    middle = MiddleJson.from_json(source.read_bytes())
    asset_root = source.resolve().parent / "assets"
    by_basename = None

    def read_asset(name):
        nonlocal by_basename
        asset = (asset_root / name).resolve()
        asset.relative_to(asset_root)
        if not asset.is_file():
            if by_basename is None:
                by_basename = {}
                for path in asset_root.rglob("*"):
                    if path.is_file():
                        by_basename.setdefault(path.name, []).append(path)
            matches = by_basename.get(asset.name, ())
            if len(matches) == 1:
                asset = matches[0]
        return asset.read_bytes()

    with collect_pdf_diagnostics() as diagnostics:
        from original_tables import preserve_paragraph_newlines, render_original

        if layout == "original":
            data = render_original(middle, asset_resolver=read_asset)
        else:
            with preserve_paragraph_newlines():
                data = render_pdf(middle, layout=PdfLayout(layout), asset_resolver=read_asset)
    destination.write_bytes(data)
    destination.with_suffix(".json").write_text(
        json.dumps([asdict(item) for item in diagnostics], ensure_ascii=False), encoding="utf-8",
    )


if __name__ == "__main__":
    main()
