"""Command line interface for translated PDF output."""

import argparse
from pathlib import Path

from src.config.settings import settings
from src.pipeline.orchestrator import LAYOUT_MODES, TranslationReconstructPipeline
from src.utils.logger import logger


def build_parser():
    parser = argparse.ArgumentParser(prog="doc-translate", description="将 PDF 或图片翻译为 PDF")
    parser.add_argument("-i", "--input", type=Path, required=True, help="输入 PDF 或图片")
    parser.add_argument("-o", "--output", type=Path, help="输出 PDF")
    parser.add_argument("-t", "--target-lang", default=settings.DEFAULT_TARGET_LANG)
    parser.add_argument("-s", "--source-lang", default="auto", help="源语种，默认自动")
    parser.add_argument("--doc-type", default="auto", choices=("auto", "invoice", "receipt", "contract", "general"))
    parser.add_argument("--mode", choices=sorted(LAYOUT_MODES), help="默认 pdf_original")
    parser.add_argument("--debug", action="store_true", default=None, help="保存逐页和逐字段诊断")
    parser.add_argument("--mineru-url", help="覆盖内网 MinerU 服务地址")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--translation-provider", choices=("dedicated", "llm", "hy_mt"))
    model.add_argument("--translation-url", help="使用指定的本地专用翻译接口")
    model.add_argument("--llm-url", help="使用指定的本地 OpenAI 兼容模型接口")
    parser.add_argument("--translation-workers", type=int, choices=range(1, 33), metavar="1-32")
    parser.add_argument("--fallback-hy-mt", action="store_true", help="专用翻译接口超时后用本机 HY-MT 补译")
    return parser


def main():
    args = build_parser().parse_args()
    if args.mineru_url:
        settings.MINERU_BASE_URL = args.mineru_url
    if args.translation_provider:
        settings.TRANSLATION_PROVIDER = args.translation_provider
    if args.fallback_hy_mt:
        settings.HY_MT_FALLBACK_ON_TIMEOUT = True
    if args.translation_url:
        settings.TRANSLATION_URL = args.translation_url
        settings.TRANSLATION_PROVIDER = "dedicated"
    if args.llm_url:
        settings.LLM_BASE_URL = args.llm_url
        settings.TRANSLATION_PROVIDER = "llm"
    if args.translation_workers:
        settings.TRANSLATION_WORKERS = args.translation_workers
    try:
        result = TranslationReconstructPipeline().process(
            args.input, args.output, args.target_lang, args.source_lang, args.doc_type, args.debug, args.mode,
        )
    except Exception as exc:
        logger.error("处理失败：%s", exc)
        raise SystemExit(2) from exc
    print(f"译文 PDF {result.output_path}")
    if result.secondary_output_path:
        print(f"阅读版 {result.secondary_output_path}")
    action = "原图上回填" if "overlay_render" in result.timings else "结构中写入"
    print(f"{result.page_count} 页，{action}译文 {result.line_count} 项，端到端 {result.elapsed_time_sec:.2f} 秒")
    if result.fallback_translated:
        print(f"HY-MT 超时回退补译 {result.fallback_translated} 项")
    for page in result.page_reports:
        for issue in page["amount_warnings"]:
            print(f"第 {page['page']} 页金额待核 {issue['value']}（{issue['field_id']}）")
    for name, elapsed in result.timings.items():
        print(f"{name} {elapsed:.2f} 秒")
    if result.debug_dir:
        print(f"诊断 {result.debug_dir}")


if __name__ == "__main__":
    main()
