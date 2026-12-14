"""Run Tesseract OCR on an image and save text, coordinates, and box visualization."""

import argparse
import json
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw
import pytesseract
from pytesseract import Output


def _resolve_tesseract_cmd(explicit: str | None) -> str:
    if explicit:
        return explicit
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in (
        "/opt/homebrew/bin/tesseract",
        "/usr/local/bin/tesseract",
        str(Path(sys.executable).parent / "tesseract"),
    ):
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError(
        "未找到 tesseract 可执行程序。请先安装（例如 macOS: `brew install tesseract tesseract-lang` "
        "或 conda: `conda install -c conda-forge tesseract`），或通过 --tesseract-cmd 指定路径。"
    )


def _group_lines(words: list[dict], width: int, height: int) -> list[dict]:
    grouped: dict[tuple[int, int, int], list[dict]] = {}
    for word in words:
        key = (word["block_num"], word["par_num"], word["line_num"])
        grouped.setdefault(key, []).append(word)

    lines = []
    for (block_num, par_num, line_num), items in grouped.items():
        x0 = min(item["bbox"][0] for item in items)
        y0 = min(item["bbox"][1] for item in items)
        x1 = max(item["bbox"][2] for item in items)
        y1 = max(item["bbox"][3] for item in items)
        confs = [item["conf"] for item in items if item["conf"] >= 0]
        lines.append(
            {
                "block_num": block_num,
                "par_num": par_num,
                "line_num": line_num,
                "text": " ".join(item["text"] for item in items),
                "conf": round(sum(confs) / len(confs), 2) if confs else -1.0,
                "bbox": [x0, y0, x1, y1],
                "bbox_norm": [
                    round(x0 / width, 4),
                    round(y0 / height, 4),
                    round(x1 / width, 4),
                    round(y1 / height, 4),
                ],
                "word_count": len(items),
            }
        )
    return lines


def _draw_boxes(image: Image.Image, lines: list[dict], words: list[dict], out_path: Path) -> None:
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for line in lines:
        draw.rectangle(line["bbox"], outline=(0, 180, 0), width=2)
    for word in words:
        draw.rectangle(word["bbox"], outline=(220, 40, 40), width=1)
    canvas.save(out_path)


def run_tesseract(
    image_path: Path,
    output_dir: Path,
    *,
    lang: str = "eng",
    psm: int | None = None,
    oem: int | None = None,
    min_conf: float = 0.0,
    tesseract_cmd: str | None = None,
) -> Path:
    pytesseract.pytesseract.tesseract_cmd = _resolve_tesseract_cmd(tesseract_cmd)

    config_parts = []
    if oem is not None:
        config_parts.append(f"--oem {oem}")
    if psm is not None:
        config_parts.append(f"--psm {psm}")
    config = " ".join(config_parts)

    output_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as image:
        width, height = image.size
        text = pytesseract.image_to_string(image, lang=lang, config=config)
        tsv = pytesseract.image_to_data(image, lang=lang, config=config, output_type=Output.STRING)
        raw = pytesseract.image_to_data(image, lang=lang, config=config, output_type=Output.DICT)

        words = []
        total = len(raw.get("text", []))
        for i in range(total):
            token = (raw["text"][i] or "").strip()
            if not token:
                continue
            try:
                conf = float(raw["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if conf < min_conf:
                continue
            left = int(raw["left"][i])
            top = int(raw["top"][i])
            w = int(raw["width"][i])
            h = int(raw["height"][i])
            x1, y1 = left + w, top + h
            words.append(
                {
                    "text": token,
                    "conf": conf,
                    "left": left,
                    "top": top,
                    "width": w,
                    "height": h,
                    "bbox": [left, top, x1, y1],
                    "bbox_norm": [
                        round(left / width, 4),
                        round(top / height, 4),
                        round(x1 / width, 4),
                        round(y1 / height, 4),
                    ],
                    "block_num": int(raw["block_num"][i]),
                    "par_num": int(raw["par_num"][i]),
                    "line_num": int(raw["line_num"][i]),
                    "word_num": int(raw["word_num"][i]),
                }
            )

        lines = _group_lines(words, width, height)
        _draw_boxes(image, lines, words, output_dir / "tesseract_boxes.png")

        osd_text = None
        try:
            osd_text = pytesseract.image_to_osd(image)
        except pytesseract.TesseractError:
            pass

    (output_dir / "tesseract_text.txt").write_text(text, encoding="utf-8")
    (output_dir / "tesseract_raw.tsv").write_text(tsv, encoding="utf-8")
    if osd_text is not None:
        (output_dir / "tesseract_osd.txt").write_text(osd_text, encoding="utf-8")

    payload = {
        "image": str(image_path.resolve()),
        "width": width,
        "height": height,
        "lang": lang,
        "config": config,
        "word_count": len(words),
        "line_count": len(lines),
        "lines": lines,
        "words": words,
        "raw": raw,
    }
    (output_dir / "tesseract_data.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="使用 Tesseract OCR 识别图片并保存文本与定位坐标")
    parser.add_argument("image", type=Path, help="输入图片路径（例如 xxx.png）")
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="输出目录（默认 debug_tesseract_<图片名>）")
    parser.add_argument("-l", "--lang", default="eng", help="Tesseract 语言包，例如 eng、chi_sim+eng、tha+eng")
    parser.add_argument("--psm", type=int, default=None, help="Page Segmentation Mode（例如 3、6、11）")
    parser.add_argument("--oem", type=int, default=None, help="OCR Engine Mode（0-3）")
    parser.add_argument("--min-conf", type=float, default=0.0, help="过滤低于该置信度的词框（默认 0）")
    parser.add_argument("--tesseract-cmd", default=None, help="显式指定 tesseract 可执行文件路径")
    args = parser.parse_args()

    image_path = args.image.resolve()
    if not image_path.is_file():
        print(f"输入图片不存在: {image_path}", file=sys.stderr)
        return 1

    output_dir = (args.output_dir or (image_path.parent / f"debug_tesseract_{image_path.stem}")).resolve()
    try:
        saved = run_tesseract(
            image_path,
            output_dir,
            lang=args.lang,
            psm=args.psm,
            oem=args.oem,
            min_conf=args.min_conf,
            tesseract_cmd=args.tesseract_cmd,
        )
    except (FileNotFoundError, pytesseract.TesseractError) as exc:
        print(f"Tesseract 执行失败: {exc}", file=sys.stderr)
        return 1

    print(f"已保存 Tesseract 输出到: {saved}")
    for name in ("tesseract_text.txt", "tesseract_data.json", "tesseract_raw.tsv", "tesseract_boxes.png", "tesseract_osd.txt"):
        path = saved / name
        if path.is_file():
            print(f"  - {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
