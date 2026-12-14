"""Client for the configured local translation model."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import re
from threading import Event
from time import perf_counter

import requests

from src.config.languages import TRANSLATION_LANGUAGES, base_tag, translation_tag
from src.config.settings import settings
from src.schemas.translation import TranslationBatchResponse
from src.services.entity_protector import (
    detach_trailing_value,
    is_non_translatable,
    mask_entities,
    missing_financial_values,
    unmask_entities,
)
from src.services.translation_cache import RateLimiter, TranslationCache
from src.utils.logger import logger


_SCRIPT = {
    "th": re.compile(r"[ก-ฮ]"),
    "zh": re.compile(r"[\u3400-\u9fff]"),
    "ru": re.compile(r"[А-Яа-яЁё]"),
    "ja": re.compile(r"[ぁ-ヺ]"),
    "ko": re.compile(r"[가-힣]"),
}
_LATIN_WORDS = {
    "en": frozenset("the and of from with by shall payment invoice delivery quantity".split()),
    "es": frozenset("el los las del para con que y factura importe fecha cantidad".split()),
    "de": frozenset("der die das und mit zur für vom rechnung betrag lieferung".split()),
    "fr": frozenset("les des une avec pour aux et du facture montant livraison".split()),
    "tr": frozenset("ve ile için bir bu fatura tutar tarih ödeme miktar".split()),
    "pl": frozenset("oraz dla jest przez przy nie faktura kwota płatność ilość".split()),
}
_WORD = re.compile(r"[^\W\d_]+")
_REFUSAL = re.compile(r"无法(?:为您|进行)?翻译|无内容可翻译|(?:unable to|can(?:not|'t)) translate", re.I)


def identify_source(text, hint=None):
    """Use script, MinerU's language hint, and common Latin words without a classifier model."""
    if not text:
        return hint or "auto"
    scripts = {code: len(regex.findall(text)) for code, regex in _SCRIPT.items()}
    script = max(scripts, key=scripts.get)
    if scripts[script] >= 2 and scripts[script] * 3 >= sum(c.isalpha() for c in text):
        return script
    words = set(_WORD.findall(text.casefold()))
    counts = sorted(((len(words & terms), code) for code, terms in _LATIN_WORDS.items()), reverse=True)
    if counts[0][0] and counts[0][0] > counts[1][0]:
        return counts[0][1]
    return hint if hint and base_tag(hint) in TRANSLATION_LANGUAGES else "auto"


def _same(first, second):
    return " ".join(first.split()).rstrip("。. ") == " ".join(second.split()).rstrip("。. ")


class BatchTranslator:
    languages = TRANSLATION_LANGUAGES

    def __init__(self, model, *, cache_enabled=None):
        self.model = model
        self.cache = TranslationCache(
            settings.LLM_CACHE_DB,
            settings.LLM_CACHE_ENABLED if cache_enabled is None else cache_enabled,
        )
        self.last_stats = {}

    def _run_batches(self, translate, batches, workers):
        with ThreadPoolExecutor(max_workers=workers or settings.TRANSLATION_WORKERS) as pool:
            yield from pool.map(translate, batches)

    def translate_batch(self, request, *, workers=None, stop_on_timeout=False):
        started = perf_counter()
        dst, explicit = translation_tag(request.target_lang), translation_tag(request.source_lang)
        if base_tag(dst) not in self.languages or (explicit != "auto" and base_tag(explicit) not in self.languages):
            raise ValueError("当前翻译模型不支持请求的语种")
        page_text = defaultdict(list)
        for item in request.items:
            if not is_non_translatable(item.source_text):
                page_text[item.page_idx].append(item.source_text)
        page_hints = {index: identify_source(" ".join(texts)) for index, texts in page_text.items()}
        keys, completed, by_language = {}, {}, defaultdict(list)
        pending = {}
        cache_hits = 0
        for item in request.items:
            text = item.source_text
            src = explicit if explicit != "auto" else identify_source(
                text, item.source_lang or page_hints.get(item.page_idx),
            )
            if src == "auto":
                src = "en"
            key = (src, text)
            keys[item.id] = key
            if key in completed or key in pending:
                continue
            if base_tag(src) not in self.languages:
                completed[key] = (text, "unsupported_language")
                continue
            if is_non_translatable(text):
                completed[key] = (text, "protected")
                continue
            cached = self.cache.get(self.model, src, dst, request.doc_type, text)
            if cached is not None:
                completed[key] = (cached, "translated")
                cache_hits += 1
                continue
            body, suffix = detach_trailing_value(text)
            masked, entities = mask_entities(body)
            pending[key] = (masked, entities, suffix)
            by_language[src, len(masked) > 240].append(key)

        batches = []
        for (src, long_text), group in by_language.items():
            limit = min(settings.LLM_BATCH_SIZE, 4) if src == "th" or long_text else settings.LLM_BATCH_SIZE
            batch, length = [], 0
            for key in group:
                size = len(pending[key][0])
                if batch and (len(batch) >= limit or length + size > 1200):
                    batches.append(batch)
                    batch, length = [], 0
                batch.append(key)
                length += size
            if batch:
                batches.append(batch)

        timed_out = Event() if stop_on_timeout else None

        def translate(batch):
            if timed_out is not None and timed_out.is_set():
                return {key: (key[1], "skipped_after_timeout") for key in batch}
            src = batch[0][0]
            try:
                values = self._request([pending[key][0] for key in batch], src, dst, request.doc_type)
            except (requests.RequestException, ValueError) as exc:
                status = exc.response.status_code if isinstance(exc, requests.HTTPError) and exc.response is not None else None
                timeout = isinstance(exc, requests.Timeout) or status in (408, 504)
                if timeout and timed_out is not None:
                    timed_out.set()
                logger.warning("翻译批次未完成 (%s，%d 条)", type(exc).__name__, len(batch))
                return {key: (key[1], "service_timeout" if timeout else "service_error") for key in batch}
            results = {}
            for key, value in zip(batch, values):
                source = key[1]
                if not isinstance(value, str) or not value.strip():
                    results[key] = (source, "missing_result")
                    continue
                if _REFUSAL.search(value) and not _REFUSAL.search(source):
                    results[key] = (source, "model_refusal")
                    continue
                _, entities, suffix = pending[key]
                target, restored = unmask_entities(value.strip(), entities)
                if not restored and missing_financial_values(target, entities):
                    results[key] = (source, "protected_value_missing")
                    continue
                if suffix:
                    target = target.rstrip("。") + suffix
                if _same(source, target):
                    results[key] = (source, "model_identity")
                else:
                    results[key] = (target, "translated")
                    if restored:
                        self.cache.set(self.model, src, dst, request.doc_type, source, target)
            return results

        if batches:
            for result in self._run_batches(translate, batches, workers):
                completed.update(result)
        items = []
        for item in request.items:
            key = keys[item.id]
            target, outcome = completed[key]
            items.append(item.model_copy(update=dict(target_text=target, outcome=outcome, source_lang=key[0])))
        elapsed = (perf_counter() - started) * 1000
        self.last_stats = dict(items=len(items), unique_items=len(completed), api_calls=len(batches),
                               cache_hits=cache_hits, elapsed_ms=elapsed, outcomes=dict(Counter(i.outcome for i in items)))
        return TranslationBatchResponse(items=items, model=self.model, cost_time_ms=elapsed)


class DedicatedTranslatorClient(BatchTranslator):
    def __init__(self, url=None, *, cache_enabled=None):
        self.url = url or settings.TRANSLATION_URL
        self.session = requests.Session()
        self.session.mount(self.url, requests.adapters.HTTPAdapter(pool_maxsize=settings.TRANSLATION_WORKERS))
        self.limiter = RateLimiter(settings.LLM_MAX_QPS)
        super().__init__(f"dedicated:v7:{self.url}", cache_enabled=cache_enabled)

    def _request(self, texts, src, dst, doc_type="auto"):
        self.limiter.wait()
        response = self.session.post(
            self.url, json={"source_text": texts, "source_language": src, "target_language": dst, "do_sample": False},
            timeout=(5, settings.LLM_TIMEOUT),
        )
        response.raise_for_status()
        result = response.json()
        if settings.TRANSLATION_RESPONSE_FIELD:
            for key in settings.TRANSLATION_RESPONSE_FIELD.split("."):
                result = result.get(key) if isinstance(result, dict) else None
        else:
            for _ in range(3):
                if not isinstance(result, dict):
                    break
                result = next((result[k] for k in (
                    "translated_text", "translated_texts", "target_text", "target_texts",
                    "translations", "translation", "data", "result",
                ) if k in result), None)
        if isinstance(result, str) and len(texts) == 1:
            result = [result]
        if not isinstance(result, list) or len(result) != len(texts):
            raise ValueError("翻译接口未按输入顺序返回完整数组")
        return result
