"""MinerU language hints, display names, and font probes."""

# BCP-47 base tag: display name, MinerU recognizer, font probe.
LANGUAGES = {
    "zh": ("中文", "ch", "合同发票金额"),
    "en": ("English", "en", "Invoice"),
    "es": ("Español", "latin", "Ññáéíóú¿"),
    "th": ("ไทย", "th", "ใบกำกับภาษี"),
    "de": ("Deutsch", "latin", "ßÄÖÜ"),
    "fr": ("Français", "latin", "çœéà"),
    "ru": ("Русский", "east_slavic", "Счёт"),
    "tr": ("Türkçe", "latin", "ĞğİıŞş"),
    "pl": ("Polski", "latin", "ąęłńśźż"),
}

TRANSLATION_LANGUAGES = frozenset(
    "af sq ar hy az eu be bn bs bg my ca zh hr cs da nl en et fi fr de el gu he hi hu "
    "id it ja kn ko lv lt ms ml mr no fa pl pt pa ro ru sk sl es sw sv ta te th tr uk vi".split()
)


def translation_tag(tag):
    """Map regional tags onto the translation service's advertised codes."""
    normalized = (tag or "auto").replace("_", "-").lower()
    return {"en-us": "en-US", "en-gb": "en-GB", "de-de": "de-DE"}.get(
        normalized, base_tag(normalized)
    )


def base_tag(tag):
    return (tag or "auto").lower().replace("_", "-").split("-")[0]

