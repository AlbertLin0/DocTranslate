"""Replay one translation request with the selected local model."""

import argparse
import json
from pathlib import Path

from src.config.settings import settings
from src.schemas.translation import TranslationBatchRequest
from src.services.dedicated_translator import DedicatedTranslatorClient
from src.services.llm_client import LLMTranslatorClient


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request", type=Path)
    args = parser.parse_args()
    request = TranslationBatchRequest.model_validate_json(args.request.read_text(encoding="utf-8"))
    client_type = LLMTranslatorClient if settings.TRANSLATION_PROVIDER == "llm" else DedicatedTranslatorClient
    runs = []
    for workers in (1, 2, 3):
        client = client_type(cache_enabled=False)
        client.translate_batch(request, workers=workers)
        runs.append(client.last_stats | {"workers": workers})
    print(json.dumps(runs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
