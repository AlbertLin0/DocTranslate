"""识别独立值，并为混排文本中的数值、日期和编号提供占位符。"""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Tuple

# 纯货币代码和型号/单号（如 USD, INV-JGSG-065, 755-IV6905-028, A12345）
_CURRENCY_CODES = frozenset("USD EUR CNY RMB THB GBP JPY HKD SGD VEF VES BS.".split())
_ALPHANUM_CODE_RE = re.compile(
    r"^[A-Z0-9]{1,6}(?:[-/._][A-Z0-9]{1,12})+$|^[A-Za-z]{1,3}\d{4,}[A-Za-z0-9]*$", re.IGNORECASE,
)
# 带简短货币前缀的纯金额（如 "Bs. 75.031,96", "US$ 120.00", "RMB 500"）
_CURRENCY_AMOUNT_RE = re.compile(
    r"(?:US\$|HK\$|NT\$|S\$|Bs\.?|Rs\.?|Rp\.?|RM|THB|USD|EUR|CNY|RMB|GBP|JPY|VEF)"
    r"\s*[+-]?\d+(?:[.,\s]\d+)*(?:\s*/\s*(?:KG|MT|PCS))?",
    re.IGNORECASE,
)
_THAI_DATE_RE = re.compile(r"^\d{1,2}[-/ ]+[ก-ฮ.]+[-/ ]+\d{2,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$")
# Scanned identifiers can contain a few misread letters from the page script.
_DIGIT_LED_CODE_RE = re.compile(r"^\d{4,}(?:[^\W\d_]{1,3}\d+)+$")
_THAI_PREFIX_CODE_RE = re.compile(r"[ก-ฮ]{1,3}\d{3,}[A-Za-z0-9/-]*")
# Common decimal and grouping formats. Keep the complete spelling in the output.
_DECIMAL = r"(?:\d{1,3}(?:,\d{3})+\.\d+|\d{1,3}(?:\.\d{3})+,\d+|\d+[.,]\d+)"
_CURRENCY = r"(?:[$€£¥฿]|USD|EUR|CNY|RMB|THB|GBP|JPY|HKD|SGD|VEF|Bs\.?)"
_TRAILING_AMOUNT = re.compile(rf"(?:\s+|(?<=[^\x00-\x7f]))(?:{_CURRENCY}\s*)?[+-]?{_DECIMAL}$", re.I)
_NUMERIC_REFERENCE = r"\d+(?:[./-]\d+){2,}"
_TRAILING_REFERENCE = re.compile(rf"(?:\s+#?|#){_NUMERIC_REFERENCE}$")
_PRICE_CALCULATION = re.compile(rf"(?:\d+(?:[.,]\d+)?|[.,]\d+)\s*[x×]\s*(?:{_CURRENCY}\s*)?{_DECIMAL}", re.I)
_MEASUREMENT = re.compile(
    rf"(?:{_DECIMAL}|\d+)\s*(?:MT|KG|MG|G|LB|OZ|ML|L|CM|MM|PCS)"
    rf"(?:\s*\(\s*(?:\+/-|±)\s*(?:{_DECIMAL}|\d+)\s*%\s*\))?", re.I,
)
_UNCERTAIN_AMOUNT = re.compile(
    r"(?:[$€£¥฿]|B[sSεϵ]\.?)?\s*[+-]?[\dOoQqIl]+(?:[.,][\dOoQqIl]+)+",
)
_FINANCIAL_ID = re.compile(r"(?=[A-Za-z0-9._/-]*[A-Za-z])(?=(?:[^\d]*\d){4})[A-Za-z0-9]+(?:[-/._][A-Za-z0-9]+)*")
_CURRENCY_TOKEN = r"(?i:(?<!\w)(?:Bs\.|US\$|HK\$|NT\$|USD|EUR|CNY|RMB|THB|GBP|JPY|HKD|SGD|VEF|VES)(?!\w)|[$€£¥฿])"
_AMBIGUOUS_GROUPING = r"(?<![\w.,/-])\d{1,3}(?P<amount_sep>[.,])(?:\d{3}(?P=amount_sep))+\d{1,2}(?![\w/-]|[.,]\d)"
_AMBIGUOUS_GLYPHS = r"(?<![\w.,/-])(?=[\dOoQqIl.,]*[OoQqIl])[\dOoQqIl]+(?:[.,][\dOoQqIl]+)+(?![\w/-]|[.,]\d)"
_AMBIGUOUS_VALUE = re.compile(rf"(?:{_AMBIGUOUS_GROUPING}|{_AMBIGUOUS_GLYPHS})")
_HAS_CURRENCY = re.compile(_CURRENCY_TOKEN)

# 需要在句内用占位符保护的实体（按优先级从长到短匹配）
_ENTITY_PATTERNS = [
    rf"(?<!\w){_THAI_PREFIX_CODE_RE.pattern}(?!\w)",
    # Email / URL
    r"https?://\S+|www\.\S+|\b[\w.+-]+@[\w-]+\.[\w.-]+\b",
    _AMBIGUOUS_GROUPING, _AMBIGUOUS_GLYPHS,
    # Take a currency amount before the more general letter-and-digit identifiers.
    r"(?<![A-Za-z])(?:USD|EUR|CNY|RMB|THB|GBP|JPY|HKD|SGD|VEF)\s*[+-]?\d+(?:[.,]\d+)*(?![A-Za-z0-9]|[.,]\d)",
    # 带连字符/斜杠的复杂单号/发票号/合同号（至少包含一个数字）
    r"\b(?=[A-Z0-9\-/._]*\d)[A-Z]{1,6}[-/._][A-Z0-9\-/._]{2,}\b",
    r"\b\d{2,}[-/][A-Z0-9\-/]{2,}\b",
    r"(?<![A-Za-z0-9])(?=[A-Z0-9-]*\d)[A-Z]{1,6}\d{2,}[A-Z0-9]*(?:[-/][A-Z0-9]+)*(?![A-Za-z0-9])",
    # 日期格式：2025-07-01, 01/07/2025, 31.12.2025
    r"\b\d{1,4}[./-]\d{1,2}[./-]\d{1,4}\b",
    # 金额与数字（含千分位、小数点、百分比、货币符号）
    rf"(?<![\d.,])(?:{_CURRENCY}\s*)?[+-]?{_DECIMAL}%?(?![\d.,]\d)",
    r"(?:[$€£¥฿]\s*)?\d{1,3}(?:,\d{3})+%?",
    r"(?:[$€£¥฿]\s*)?\d+(?:\.\d+)?%",
    r"[$€£¥฿]\s*\d+(?:\.\d+)?",
    _CURRENCY_TOKEN,
    # 独立长数字串（账号、税号、电话、邮编、数量）
    r"(?<![A-Za-z0-9])\d+(?![A-Za-z0-9])",
]
_COMBINED_ENTITY_RE = re.compile("|".join(f"(?:{p})" for p in _ENTITY_PATTERNS))

# 匹配占位符（兼容 LLM 可能微调空格或括号的变体）
_PLACEHOLDER_TOKEN_RE = re.compile(r"(?:⟦|\[\[?)\s*E(\d+)\s*(?:⟧|\]\]?)")


def is_non_translatable(text: str) -> bool:
    """Only skip blank text and standalone values such as amounts or identifiers."""
    stripped = (text or "").strip()
    return (
        not any(c.isalpha() for c in stripped)
        or stripped.upper() in _CURRENCY_CODES
        or any(pattern.fullmatch(stripped) for pattern in (
            _CURRENCY_AMOUNT_RE, _THAI_DATE_RE, _DIGIT_LED_CODE_RE, _THAI_PREFIX_CODE_RE, _PRICE_CALCULATION, _MEASUREMENT,
        ))
        or (any(c.isdigit() for c in stripped) and bool(_ALPHANUM_CODE_RE.fullmatch(stripped)))
        or (sum(c.isdigit() for c in stripped) >= 3 and bool(_UNCERTAIN_AMOUNT.fullmatch(stripped)))
    )


def detach_trailing_value(text: str) -> tuple[str, str]:
    """Keep an amount, date, or separated reference at the end of a label verbatim."""
    match = _TRAILING_REFERENCE.search(text) or _TRAILING_AMOUNT.search(text)
    if match and any(c.isalpha() for c in text[:match.start()]):
        return text[:match.start()], match.group()
    return text, ""


def ambiguous_amounts(text: str, *, table=False):
    """Keep suspicious amount spellings for review without inferring a decimal separator."""
    if not table and not _HAS_CURRENCY.search(text):
        return Counter()
    return Counter(match.group() for match in _AMBIGUOUS_VALUE.finditer(text)
                   if sum(char.isdecimal() for char in match.group()) >= 3)


def mark_review_amounts(text, values, marker):
    return _AMBIGUOUS_VALUE.sub(lambda m: m.group() + marker if m.group() in values else m.group(), text)


def missing_financial_values(target: str, mapping: Dict[str, str]) -> bool:
    """Detect a lost amount or reference without rejecting other changed wording."""
    amounts = re.compile(rf"(?:{_CURRENCY}\s*)?[+-]?{_DECIMAL}", re.I)
    values = Counter(
        value for value in mapping.values()
        if amounts.fullmatch(value.rstrip("%")) or re.fullmatch(r"\d+%", value) or _FINANCIAL_ID.fullmatch(value)
        or _AMBIGUOUS_VALUE.fullmatch(value) or _HAS_CURRENCY.fullmatch(value)
        or re.fullmatch(_NUMERIC_REFERENCE, value)
        or (value.isdecimal() and (len(value) >= 6 or len(value) >= 4 and value.startswith("0")))
    )
    return any(
        len(re.findall(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9]|[.,]\d)", target)) < count
        for value, count in values.items()
    )


def mask_entities(text: str) -> Tuple[str, Dict[str, str]]:
    """
    将文本中的数值、金额、日期、编号替换为 ⟦E0⟧, ⟦E1⟧... 占位符。
    返回 (替换后文本, {占位符: 原文实体})。
    """
    if not text:
        return text, {}

    mapping: Dict[str, str] = {}
    counter = 0

    def _replace(match: re.Match) -> str:
        nonlocal counter
        token = f"⟦E{counter}⟧"
        mapping[token] = match.group(0)
        counter += 1
        return token

    masked = _COMBINED_ENTITY_RE.sub(_replace, text)
    return masked, mapping


def unmask_entities(text: str, mapping: Dict[str, str]) -> Tuple[str, bool]:
    """
    将译文中的占位符无损还原为原始数值/编号。
    返回 (还原后文本, 是否全部占位符均成功还原)。
    """
    if not mapping:
        return text, True

    restored = text
    used = set()

    # 1. 精确替换
    for token, original in mapping.items():
        if token in restored:
            restored = restored.replace(token, original)
            used.add(token)

    # 2. 容错替换（处理 LLM 把 ⟦E0⟧ 写成 [E0] 或 ⟦ E0 ⟧ 的情况）
    if len(used) < len(mapping):
        def _fuzzy_replace(match: re.Match) -> str:
            idx = match.group(1)
            key = f"⟦E{idx}⟧"
            if key in mapping:
                used.add(key)
                return mapping[key]
            return match.group(0)

        restored = _PLACEHOLDER_TOKEN_RE.sub(_fuzzy_replace, restored)

    all_restored = len(used) == len(mapping)
    return restored, all_restored
