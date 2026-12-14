"""Offline HY-MT1.5 translation with the app's shared batching and value protection."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
from time import perf_counter

from src.config.languages import base_tag
from src.config.settings import settings
from src.schemas.translation import TranslationBatchResponse
from src.services.dedicated_translator import BatchTranslator
from src.utils.logger import logger


_LANGUAGES = {
    "zh": "简体中文", "en": "英语", "es": "西班牙语", "th": "泰语", "de": "德语",
    "fr": "法语", "ru": "俄语", "tr": "土耳其语", "pl": "波兰语", "pt": "葡萄牙语",
    "ja": "日语", "ko": "韩语", "ar": "阿拉伯语", "it": "意大利语", "vi": "越南语",
    "ms": "马来语", "id": "印度尼西亚语", "tl": "菲律宾语", "hi": "印地语", "cs": "捷克语",
    "nl": "荷兰语", "km": "高棉语", "my": "缅甸语", "fa": "波斯语", "gu": "古吉拉特语",
    "ur": "乌尔都语", "te": "泰卢固语", "mr": "马拉地语", "he": "希伯来语", "bn": "孟加拉语",
    "ta": "泰米尔语", "uk": "乌克兰语", "bo": "藏语", "kk": "哈萨克语", "mn": "蒙古语",
    "ug": "维吾尔语", "yue": "粤语",
}
_DEFAULT_WEIGHTS = Path(__file__).resolve().parents[2] / "assets" / "models" / "hy-mt1.5-1.8b-4bit"
_ENTITY_MARKER = re.compile(r"⟦E(\d+)⟧")
_MLX_WORKER = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hy-mt")


class HYMTTranslatorClient(BatchTranslator):
    languages = frozenset(_LANGUAGES)

    def __init__(self, model_dir=None, *, cache_enabled=None):
        self.model_dir = Path(model_dir or settings.HY_MT_MODEL_DIR or _DEFAULT_WEIGHTS).expanduser().resolve()
        self.runtime = None
        super().__init__(f"hy-mt:1.5:{self.model_dir}", cache_enabled=cache_enabled)

    def _run_batches(self, translate, batches, workers):
        # MLX generation and its stream must stay on one thread, including across API requests.
        return _MLX_WORKER.submit(lambda: list(map(translate, batches))).result()

    def _load(self):
        if not (self.model_dir / "config.json").is_file() or not any(self.model_dir.glob("*.safetensors")):
            raise RuntimeError("HY-MT 本地权重不完整，请检查 HY_MT_MODEL_DIR")
        try:
            from mlx_lm import batch_generate, load
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:
            raise RuntimeError("HY-MT 需要 Apple Silicon 和 requirements-hy-mt.txt 中的依赖") from exc
        try:
            model, tokenizer = load(str(self.model_dir))
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"无法加载本机 HY-MT 权重：{self.model_dir}") from exc
        self.runtime = model, tokenizer, batch_generate, make_sampler(temp=0)

    def _request(self, texts, src, dst, doc_type="auto"):
        if self.runtime is None:
            self._load()
        model, tokenizer, batch_generate, sampler = self.runtime
        target = _LANGUAGES[base_tag(dst)]
        domain = "财务单据" if doc_type in {"invoice", "receipt"} else "文档"
        instruction = (f"将以下{domain}文字翻译为{target}，保留金额、编号、日期、公司名和方括号占位符，"
                       "遇到疑似拼写错误保留原文，只输出译文。")
        prompts = []
        for text in texts:
            text = _ENTITY_MARKER.sub(r"[E\1]", text)
            messages = [{"role": "user", "content": f"{instruction}\n\n{text}"}]
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
        results = batch_generate(model, tokenizer, prompts, max_tokens=768, sampler=sampler)
        return [text.strip() for text in results.texts]


class TimeoutFallbackTranslator:
    def __init__(self, primary, local):
        self.primary = primary
        self.local = local

    def translate_batch(self, request):
        started = perf_counter()
        source = base_tag(request.source_lang)
        supported = base_tag(request.target_lang) in self.local.languages and (
            source == "auto" or source in self.local.languages
        )
        response = self.primary.translate_batch(request, stop_on_timeout=supported)
        if not supported:
            return response
        timed_out = [item for item in response.items if item.outcome in {"service_timeout", "skipped_after_timeout"}]
        timed_out = [item for item in timed_out if base_tag(item.source_lang) in self.local.languages]
        if not timed_out:
            return response
        try:
            local = self.local.translate_batch(request.model_copy(update={"items": timed_out}))
        except RuntimeError as exc:
            logger.warning("HY-MT 超时回退无法启动：%s", exc)
            return response
        replacements = {item.id: item for item in local.items}
        translated = sum(item.outcome == "translated" for item in replacements.values())
        logger.info("HY-MT 回退：%d 项待补译，成功 %d 项", len(timed_out), translated)
        return TranslationBatchResponse(
            items=[replacements.get(item.id, item) for item in response.items],
            model=f"{response.model} + {local.model}",
            cost_time_ms=(perf_counter() - started) * 1000,
            fallback_translated=translated,
        )
