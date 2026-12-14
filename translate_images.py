"""Run the official ORIGINAL route on local images and export same-named images."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import BoundedSemaphore
from time import perf_counter, sleep

import pymupdf as fitz
import requests
from PIL import Image, ImageOps

from src.config.settings import settings
from src.pipeline.orchestrator import TranslationReconstructPipeline
from src.services.llm_client import LLMTranslatorClient
from src.services.mineru_client import MinerUClient
from src.services.translation_cache import RateLimiter


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}


class BatchMinerU(MinerUClient):
    def __init__(self, slots, timeout):
        super().__init__(timeout=timeout)
        self.slots = slots

    def parse_document(self, file, source_lang="auto"):
        for attempt in range(5):
            try:
                with self.slots:
                    return super().parse_document(file, source_lang=source_lang)
            except requests.RequestException as error:
                status = error.response.status_code if error.response is not None else None
                retryable = status in RETRYABLE_STATUS or isinstance(error, (requests.ConnectionError, requests.Timeout))
                if not retryable or attempt == 4:
                    raise
            sleep(1 + attempt)


class BatchDeepSeek(LLMTranslatorClient):
    def __init__(self, slots, limiter):
        super().__init__()
        self.slots = slots
        self.limiter = limiter

    def _complete(self, instruction, payload, *, timeout):
        with self.slots:
            return super()._complete(instruction, payload, timeout=timeout)


def export_one(source, target, pipeline, target_lang, source_lang):
    with TemporaryDirectory(prefix=".translate-", dir=target.parent) as temporary:
        folder = Path(temporary)
        part = folder / target.name
        with Image.open(source) as image:
            image_format = image.format
            parse_source = source
            size = image.size
            if image.getexif().get(274, 1) != 1:
                oriented = ImageOps.exif_transpose(image)
                size = oriented.size
                parse_source = folder / "oriented.png"
                oriented.save(parse_source)
        result = pipeline.process(parse_source, folder / "translated.pdf", target_lang=target_lang,
                                  source_lang=source_lang, mode="pdf_original")
        if result.page_count != 1:
            raise ValueError("图片必须对应单页 PDF")
        if result.page_reports[0]["original_source_page"]:
            copyfile(source, part)
        else:
            with fitz.open(result.output_path) as pdf:
                page = pdf[0]
                width, height = size
                scale = fitz.Matrix((width - .001) / page.rect.width, (height - .001) / page.rect.height)
                bitmap = page.get_pixmap(matrix=scale, colorspace=fitz.csRGB, alpha=False)
                output = Image.frombytes("RGB", (bitmap.width, bitmap.height), bitmap.samples)
                if output.size != size:
                    raise ValueError(f"输出尺寸 {output.size} 与输入尺寸 {size} 不符")
                quality = {"quality": 95, "subsampling": 0} if image_format == "JPEG" else {}
                output.save(part, format=image_format, **quality)
        with Image.open(part) as generated:
            generated.verify()
        part.replace(target)
    return result.line_count


def main():
    parser = argparse.ArgumentParser(description="批量翻译图片并以原文件名导出")
    parser.add_argument("-i", "--input", type=Path, required=True, help="一张图片或图片目录")
    parser.add_argument("-o", "--output-dir", type=Path, required=True, help="输出目录")
    parser.add_argument("-t", "--target-lang", default=settings.DEFAULT_TARGET_LANG)
    parser.add_argument("-s", "--source-lang", default="auto")
    parser.add_argument("--parse-workers", type=int, default=2, help="MinerU 请求并发数")
    parser.add_argument("--parse-timeout", type=int, default=90, help="MinerU 单请求读取超时，单位秒")
    args = parser.parse_args()

    source = args.input.resolve()
    output = args.output_dir.resolve()
    paths = sorted(source.iterdir()) if source.is_dir() else [source]
    files = [p for p in paths if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    if not files:
        parser.error("未找到 JPG、PNG 或 WebP 图片")
    if any((output / p.name).resolve() == p.resolve() for p in files):
        parser.error("输出目录必须与原图目录不同")
    if min(args.parse_workers, args.parse_timeout) < 1:
        parser.error("解析并发数及超时须大于零")

    output.mkdir(parents=True, exist_ok=True)
    parse_slots = BoundedSemaphore(args.parse_workers)
    translation_slots = BoundedSemaphore(settings.TRANSLATION_WORKERS)
    limiter = RateLimiter(settings.LLM_MAX_QPS)

    def run(path):
        pipeline = TranslationReconstructPipeline(
            BatchMinerU(parse_slots, args.parse_timeout),
            BatchDeepSeek(translation_slots, limiter),
        )
        return export_one(path, output / path.name, pipeline, args.target_lang, args.source_lang)

    started = perf_counter()
    errors = 0
    with ThreadPoolExecutor(max_workers=max(5, args.parse_workers)) as executor:
        futures = {executor.submit(run, path): path for path in files}
        for future in as_completed(futures):
            path = futures[future]
            try:
                count = future.result()
            except (OSError, RuntimeError, ValueError, requests.RequestException) as error:
                errors += 1
                print(f"失败  {path.name}  {error}", flush=True)
            else:
                print(f"完成  {path.name}  写入译文 {count} 项", flush=True)
    elapsed = perf_counter() - started
    print(f"完成 {len(files) - errors}/{len(files)} 张，总耗时 {elapsed:.2f} 秒")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
