"""Drive MinerU's text detection and recognition over an intranet SSH session."""

import base64
import json
import math
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
from threading import Thread

from src.config.languages import LANGUAGES, base_tag
from src.config.settings import settings


_MARKER = b"mineru-ocr\t"
_ADDITIONAL_LANGUAGES = {"ar": "arabic", "fa": "arabic", "ur": "arabic", "ko": "korean",
                         "el": "el", "hi": "devanagari", "uk": "east_slavic"}


def _normalize(response):
    width, height = response["width"], response["height"]
    if width <= 0 or height <= 0:
        raise RuntimeError("内网纯 OCR 返回了无效图像尺寸")
    regions = []
    for item in response["regions"]:
        confidence = float(item["score"])
        quad = item["quad"]
        if len(quad) != 4 or not math.isfinite(confidence):
            continue
        if not all(len(point) == 2 and all(math.isfinite(value) for value in point) for point in quad):
            continue
        # MinerU rotates tall text crops counterclockwise before recognition.
        if math.dist(quad[0], quad[3]) >= 1.5 * math.dist(quad[0], quad[1]):
            quad = quad[1:] + quad[:1]
        mapped = [[min(1., max(0., x / width)), min(1., max(0., y / height))] for x, y in quad]
        if len({tuple(point) for point in mapped}) < 4:
            continue
        regions.append(dict(text=item["text"], confidence=confidence, quad=mapped))
    return regions


class MinerUDirectOCR:
    def __init__(self, host=None, container=None):
        self.host = host or settings.MINERU_OCR_SSH_HOST
        self.container = container or settings.MINERU_OCR_CONTAINER
        self.process = None
        self.replies = Queue()

    def __enter__(self):
        if not self.host or not self.container:
            raise RuntimeError("请配置 MINERU_OCR_SSH_HOST 和 MINERU_OCR_CONTAINER")
        source = Path(__file__).with_name("mineru_ocr_worker.py").read_text(encoding="utf-8")
        command = shlex.join([
            "docker", "exec", "-i", "-e", "MINERU_DEVICE_MODE=cpu",
            "-e", "OMP_NUM_THREADS=4", "-e", "MKL_NUM_THREADS=4",
            self.container, "python", "-u", "-c", source,
        ])
        self.replies = Queue()
        self.process = subprocess.Popen(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
             "-o", "ServerAliveInterval=15", "--", self.host, command],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        Thread(target=self._receive, args=(self.process.stdout, self.replies), daemon=True).start()
        try:
            if not self._reply().get("ready"):
                raise RuntimeError("内网纯 OCR 未完成启动")
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, traceback):
        process = self.process
        self.process = None
        if process is None:
            return
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()

    @staticmethod
    def _receive(stdout, replies):
        try:
            for line in stdout:
                if line.startswith(_MARKER):
                    replies.put(line[len(_MARKER):])
        finally:
            replies.put(None)

    def _reply(self):
        try:
            line = self.replies.get(timeout=settings.MINERU_TIMEOUT)
        except Empty as exc:
            self.__exit__(None, None, None)
            raise RuntimeError("内网纯 OCR 响应超时") from exc
        if line is None:
            self.__exit__(None, None, None)
            raise RuntimeError("内网纯 OCR 连接已关闭")
        reply = json.loads(line)
        if reply.get("error"):
            raise RuntimeError(f"内网纯 OCR 失败：{reply['error']}")
        return reply

    def recognize(self, images, source_lang):
        if self.process is None:
            raise RuntimeError("内网纯 OCR 连接尚未启动")
        source = base_tag(source_lang)
        language = _ADDITIONAL_LANGUAGES.get(source) or LANGUAGES.get(source, ("", "ch"))[1]
        pages = []
        for path in images:
            message = {"lang": language, "image": base64.b64encode(path.read_bytes()).decode("ascii")}
            try:
                self.process.stdin.write(json.dumps(message).encode("ascii") + b"\n")
                self.process.stdin.flush()
            except BrokenPipeError as exc:
                self.__exit__(None, None, None)
                raise RuntimeError("内网纯 OCR 连接已断开") from exc
            pages.append(_normalize(self._reply()))
        return pages
