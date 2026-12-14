"""Run MinerU OCR models inside the intranet worker without the layout pipeline."""

import base64
import json
import sys


def main():
    wire = sys.stdout.buffer
    sys.stdout = sys.stderr

    def reply(message):
        wire.write(b"mineru-ocr\t" + json.dumps(message, ensure_ascii=False).encode("utf-8") + b"\n")
        wire.flush()

    try:
        import cv2
        import numpy as np
        import torch
        from mineru.model.ocr.pytorch_paddle import PytorchPaddleOCR
        from mineru.utils.ocr_language import normalize_ocr_model_lang

        cv2.setNumThreads(2)
        torch.set_num_threads(4)
    except Exception as exc:
        reply({"error": f"{type(exc).__name__}: {exc}"})
        return

    engines = {}
    reply({"ready": True})
    for line in sys.stdin.buffer:
        try:
            request = json.loads(line)
            language = normalize_ocr_model_lang(request["lang"])
            data = base64.b64decode(request["image"], validate=True)
            pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if pixels is None:
                raise ValueError("无法解码 OCR 输入")
            if language not in engines:
                engines[language] = PytorchPaddleOCR(
                    lang=language, enable_merge_det_boxes=False, det_limit_side_len=1920,
                    det_limit_type="max", det_db_box_thresh=.45, det_db_unclip_ratio=1.45,
                )
            with torch.inference_mode():
                lines = engines[language].ocr(pixels, det=True, rec=True)[0] or []
            reply({"width": pixels.shape[1], "height": pixels.shape[0], "regions": [
                {"quad": quad, "text": text, "score": float(score)}
                for quad, (text, score) in lines if text.strip()
            ]})
        except Exception as exc:
            reply({"error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
