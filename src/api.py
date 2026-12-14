"""FastAPI 微服务接口。"""
from __future__ import annotations
import shutil
import tempfile
import json
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from src.config.settings import settings
from src.pipeline.orchestrator import LAYOUT_MODES, TranslationReconstructPipeline
from src.services.llm_client import LLMTranslatorClient
from src.utils.logger import logger

app = FastAPI(
    title="文档扫描件原位翻译与版面重建服务",
    version="1.0.0",
    description="支持合同、发票、小票等扫描图像与 PDF 的版面保持式原位翻译重建服务。"
)

# 允许前端页面（file:// 或其他端口/域名）跨域调用本接口。
# expose_headers 让 JS 能读取自定义响应头中的译文字段、页数等统计信息。
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Translated-Fields",
        "X-Parsed-Pages",
        "X-Fallback-Translated-Fields",
        "X-Ambiguous-Amounts",
        "X-Elapsed-Time",
        "X-Parse-Time",
        "X-Translate-Time",
        "X-Render-Time",
    ],
)

_pipeline: Optional[TranslationReconstructPipeline] = None


def get_pipeline(llm_base_url: Optional[str] = None,
                 llm_api_key: Optional[str] = None,
                 llm_model: Optional[str] = None) -> TranslationReconstructPipeline:
    if llm_base_url or llm_api_key or llm_model:
        translator = LLMTranslatorClient(
            base_url=llm_base_url, api_key=llm_api_key, model=llm_model,
        )
        return TranslationReconstructPipeline(translator_service=translator)
    global _pipeline
    if _pipeline is None:
        _pipeline = TranslationReconstructPipeline()
    return _pipeline


@app.get("/health")
def health_check():
    urls = {"dedicated": settings.TRANSLATION_URL, "llm": settings.LLM_BASE_URL}
    return {
        "status": "ok",
        "mineru_url": settings.MINERU_BASE_URL,
        "translation_provider": settings.TRANSLATION_PROVIDER,
        "translation_url": urls.get(settings.TRANSLATION_PROVIDER),
        "hy_mt_fallback_on_timeout": settings.TRANSLATION_PROVIDER == "dedicated" and settings.HY_MT_FALLBACK_ON_TIMEOUT,
    }


@app.post("/api/v1/translate")
async def translate_document(
    file: UploadFile = File(..., description="上传待翻译的文档（PDF/图片）"),
    target_lang: str = Form("zh", description="目标语言代码，默认 zh"),
    source_lang: str = Form("auto", description="源语言代码"),
    doc_type: str = Form("auto", description="可选文档领域提示，默认 auto（自动适配）"),
    mode: Optional[str] = Form(None, description="PDF 输出模式：pdf_original / pdf_reflow / pdf_both / pdf_overlay / pdf_ocr_overlay"),
    llm_base_url: Optional[str] = Form(None, description="可选：覆盖 LLM_BASE_URL"),
    llm_api_key: Optional[str] = Form(None, description="可选：覆盖 LLM_API_KEY"),
    llm_model: Optional[str] = Form(None, description="可选：覆盖 LLM_MODEL"),
    glossary: Optional[str] = Form(None, description="术语 JSON 数组"),
    return_file: bool = Form(True, description="是否直接以文件二进制流返回")
):
    """上传文件并执行原位翻译与版面重建。"""
    temp_dir = Path(tempfile.mkdtemp(prefix="trans_api_"))
    if mode and mode not in LAYOUT_MODES:
        raise HTTPException(status_code=400, detail="未知 PDF 输出模式")
    in_path = temp_dir / Path(file.filename or "document.pdf").name
    out_path = temp_dir / f"translated_{in_path.stem}.pdf"

    try:
        with open(in_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        pipeline = get_pipeline(llm_base_url, llm_api_key, llm_model)
        try:
            logger.info("当前请求术语表: %s", glossary)
            glossary_terms = json.loads(glossary) if glossary else []
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="术语数据格式无效") from exc
        if not isinstance(glossary_terms, list) or len(glossary_terms) > 10000:
            raise HTTPException(status_code=400, detail="术语数据格式无效或数量超限")
        logger.info("当前请求术语表 (%d 条): %s", len(glossary_terms), json.dumps(glossary_terms, ensure_ascii=False))
        res = pipeline.process(
            input_file=in_path,
            output_path=out_path,
            target_lang=target_lang,
            source_lang=source_lang,
            doc_type=doc_type,
            debug=True,
            mode=mode,
            glossary=glossary_terms,
        )# 

        if return_file:
            headers = {
                "X-Elapsed-Time": f"{res.elapsed_time_sec:.2f}",
                "X-Parse-Time": f"{res.parsed:.2f}",
                "X-Translate-Time": f"{res.translated:.2f}",
                "X-Render-Time": f"{res.rendered:.2f}",
            }
            if res.page_reports:
                headers.update({
                    "X-Translated-Fields": str(res.line_count),
                    "X-Parsed-Pages": str(sum(page["parse_status"] == "parsed" for page in res.page_reports)),
                    "X-Fallback-Translated-Fields": str(res.fallback_translated),
                    "X-Ambiguous-Amounts": str(sum(page["field_statuses"].get("ambiguous_amounts", 0)
                                                   for page in res.page_reports)),
                })
            return FileResponse(
                path=str(out_path),
                filename=out_path.name,
                media_type="application/pdf",
                headers=headers,
            )
        else:
            return JSONResponse({
                "code": 200,
                "message": "success",
                "page_count": res.page_count,
                "line_count": res.line_count,
                "fallback_translated": res.fallback_translated,
                "page_reports": res.page_reports,
                "elapsed_time_sec": round(res.elapsed_time_sec, 2),
                "timings": res.timings,
                "output_path": str(res.output_path),
                "secondary_output_path": str(res.secondary_output_path) if res.secondary_output_path else None,
            })

    except Exception as e:
        logger.exception("API 处理失败: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
