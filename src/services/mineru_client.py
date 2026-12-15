"""Request document structure or positioned OCR text from MinerU."""

from base64 import b64encode
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from time import monotonic, sleep
from typing import NoReturn
from urllib.parse import quote, urlsplit
from zipfile import BadZipFile, ZipFile

import requests

from src.config.languages import LANGUAGES, base_tag
from src.config.settings import settings
from src.utils.logger import logger


class MinerUClient:
    def __init__(self, base_url=None, api_key=None, timeout=None, api_mode=None):
        self.base_url = (base_url or settings.MINERU_BASE_URL).rstrip("/")
        self.api_key = api_key or settings.MINERU_API_KEY
        self.timeout = timeout or settings.MINERU_TIMEOUT
        self.api_mode = api_mode or settings.MINERU_API_MODE
        if self.api_mode not in {"legacy", "v1_file_parse", "v1_tasks"}:
            raise ValueError(f"未知 MinerU API 模式：{self.api_mode}")
        self.session = requests.Session()

    def parse_document(self, file, source_lang="auto"):
        if self.api_mode == "v1_tasks":
            return self._file_parse_tasks(file)
        if self.api_mode == "v1_file_parse":
            logger.info("MinerU 4.x file-parse API 模式，忽略 source_lang=%s", source_lang)
            return self._file_parse_v1(file)
        data = {
            "backend": settings.MINERU_SCAN_BACKEND,
            "effort": settings.MINERU_SCAN_EFFORT,
            "parse_method": "auto",
            "table_enable": "true",
            "formula_enable": "false",
            "image_analysis": "false",
            "return_md": "false",
            "return_middle_json": "true",
            "return_images": "true",
            "response_format_zip": "false",
        }
        return self._file_parse(file, source_lang, data)

    def parse_ocr(self, file, source_lang="auto"):
        if self.api_mode in {"v1_file_parse", "v1_tasks"}:
            raise RuntimeError(
                "MinerU 4.x API 不再返回 model_output，"
                "当前 OCR overlay 模式需要 legacy 接口或独立 OCR 服务"
            )
        data = {
            "backend": "pipeline",
            "parse_method": "ocr",
            "table_enable": "false",
            "formula_enable": "false",
            "image_analysis": "false",
            "return_md": "false",
            "return_middle_json": "false",
            "return_model_output": "true",
            "return_content_list": "false",
            "return_images": "false",
            "response_format_zip": "false",
        }
        return self._file_parse(file, source_lang, data)

    def _headers(self):
        if not self.api_key:
            return {}
        return {"Authorization": f"Bearer {self.api_key}", "x-api-key": self.api_key}

    def _same_origin_headers(self, url):
        configured = urlsplit(self.base_url)
        requested = urlsplit(url)
        if (requested.scheme, requested.hostname, requested.port) != (
            configured.scheme, configured.hostname, configured.port
        ):
            raise ValueError("MinerU 4.x 返回了与配置服务不同源的状态或结果 URL")
        return self._headers()

    def _v1_auth_headers(self):
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def _is_same_origin(self, url):
        configured = urlsplit(self.base_url)
        requested = urlsplit(url)
        return (requested.scheme, requested.hostname, requested.port) == (
            configured.scheme, configured.hostname, configured.port
        )

    def _v1_headers_for_url(self, url):
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("MinerU 4.x 返回了无效的上传或结果 URL")
        return self._v1_auth_headers() if self._is_same_origin(url) else {}

    @staticmethod
    def _response_error(response) -> NoReturn:
        try:
            detail = response.json()
        except ValueError:
            detail = response.text[:500]
        raise requests.HTTPError(
            f"MinerU HTTP {response.status_code}: {detail}", response=response
        )

    @staticmethod
    def _status_body(response):
        try:
            body = response.json()
        except ValueError as exc:
            raise RuntimeError("MinerU 4.x 返回了无效的任务状态 JSON") from exc
        if not isinstance(body, dict):
            raise RuntimeError("MinerU 4.x 任务状态不是 JSON 对象")
        return body

    def _file_parse_v1(self, file):
        source = Path(file)
        url = f"{self.base_url}/v1/file_parse"
        data = {
            "tier": settings.MINERU_V1_TIER,
            "ocr_mode": "auto",
            "wait_timeout": str(min(self.timeout, 3600)),
            "output_formats": "default",
        }
        logger.info("MinerU 4.x file-parse：%s，tier=%s", source.name, data["tier"])
        with source.open("rb") as handle:
            response = self.session.post(
                url, data=data, headers=self._headers(),
                files={"file": (source.name, handle, "application/pdf")},
                timeout=(5, self.timeout + 5), allow_redirects=False,
            )

        if response.status_code == 200:
            archive = response.content
        elif response.status_code == 202:
            state = self._status_body(response)
            status_url = state.get("status_url")
            if not isinstance(status_url, str) or not status_url:
                raise RuntimeError("MinerU 4.x 202 响应缺少 status_url")
            archive = self._poll_v1_result(status_url)
        else:
            self._response_error(response)

        return self._decode_v1_archive(archive)

    def _file_parse_tasks(self, file):
        source = Path(file)
        size = source.stat().st_size
        url = f"{self.base_url}/v1/tasks"
        manifest = {
            "files": [{"file_name": source.name, "bytes": size}],
            "tier": settings.MINERU_V1_TIER,
            "ocr_mode": "auto",
            "output_formats": ["default"],
        }
        logger.info("MinerU 4.x Tasks 解析：%s，tier=%s", source.name, manifest["tier"])
        response = self.session.post(
            url, json=manifest, headers=self._v1_auth_headers(),
            timeout=(5, self.timeout), allow_redirects=False,
        )
        logger.info("MinerU 4.x Tasks 创建响应：HTTP %s", response.status_code)
        if response.status_code not in {200, 202}:
            self._response_error(response)

        receipt = self._status_body(response)
        logger.info("MinerU 4.x Tasks 创建响应：%s", receipt)
        task_id = receipt.get("task_id")
        files = receipt.get("files")
        if not isinstance(task_id, str) or not task_id or not isinstance(files, list) or len(files) != 1:
            raise RuntimeError("MinerU 4.x Tasks 创建响应缺少 task_id 或单文件回执")
        file_id = files[0].get("file_id") if isinstance(files[0], dict) else None
        if not isinstance(file_id, str) or not file_id:
            raise RuntimeError("MinerU 4.x Tasks 创建响应缺少 file_id")

        file_receipt = files[0]
        upload = file_receipt.get("upload")
        if file_receipt.get("status") == "waiting-file" and upload is not None:
            self._upload_v1_file(source, size, upload)
        return self._poll_v1_task(task_id, file_id)

    def _upload_v1_file(self, source, size, upload):
        if not isinstance(upload, dict):
            raise RuntimeError("MinerU 4.x Tasks 上传信息格式无效")
        upload_url = upload.get("url")
        upload_headers = upload.get("headers") or {}
        if not isinstance(upload_url, str) or not isinstance(upload_headers, dict):
            raise RuntimeError("MinerU 4.x Tasks 上传信息缺少 URL 或 headers")
        if any(not isinstance(key, str) or not isinstance(value, str)
               for key, value in upload_headers.items()):
            raise RuntimeError("MinerU 4.x Tasks 上传 headers 必须是字符串键值")

        headers = dict(upload_headers)
        auth_headers = self._v1_headers_for_url(upload_url)
        existing = {key.lower() for key in headers}
        headers.update({key: value for key, value in auth_headers.items()
                        if key.lower() not in existing})
        if "content-length" not in {key.lower() for key in headers}:
            headers["Content-Length"] = str(size)

        with source.open("rb") as handle:
            response = self.session.put(
                upload_url, data=handle, headers=headers,
                timeout=(5, self.timeout), allow_redirects=False,
            )
        if not 200 <= response.status_code < 300:
            self._response_error(response)

    def _poll_v1_task(self, task_id, file_id):
        task_url = f"{self.base_url}/v1/tasks/{quote(task_id, safe='')}"
        deadline = monotonic() + self.timeout
        while monotonic() < deadline:
            response = self.session.get(
                task_url, headers=self._v1_auth_headers(),
                timeout=(5, min(30, self.timeout)), allow_redirects=False,
            )
            if response.status_code != 200:
                self._response_error(response)
            task = self._status_body(response)
            files = task.get("files")
            if not isinstance(files, list):
                raise RuntimeError("MinerU 4.x Tasks 状态响应缺少 files")
            result = next(
                (item for item in files if isinstance(item, dict) and item.get("file_id") == file_id),
                None,
            )
            if result is None:
                raise RuntimeError(f"MinerU 4.x Tasks 状态响应缺少文件 {file_id}")

            status = result.get("status")
            if status == "completed":
                result_url = result.get("result_url")
                if not isinstance(result_url, str) or not result_url:
                    raise RuntimeError("MinerU 4.x 文件已完成，但响应缺少 result_url")
                download = self.session.get(
                    result_url, headers=self._v1_headers_for_url(result_url),
                    timeout=(5, self.timeout), allow_redirects=False,
                )
                if download.status_code != 200:
                    self._response_error(download)
                return self._decode_v1_archive(download.content)
            if status in {"failed", "canceled"} or task.get("status") in {"failed", "canceled"}:
                raise RuntimeError(f"MinerU 4.x 文件解析失败：{result.get('error') or task.get('error') or result}")
            if status not in {"waiting-file", "pending", "running"}:
                raise RuntimeError(f"MinerU 4.x 返回了未知文件状态：{status!r}")
            sleep(min(1, max(0, deadline - monotonic())))
        raise TimeoutError(f"等待 MinerU 4.x Tasks 任务超时（{self.timeout} 秒）")

    def _poll_v1_result(self, status_url):
        headers = self._same_origin_headers(status_url)
        deadline = monotonic() + self.timeout
        while monotonic() < deadline:
            response = self.session.get(
                status_url, headers=headers, timeout=(5, min(30, self.timeout)),
                allow_redirects=False,
            )
            if response.status_code != 200:
                self._response_error(response)
            state = self._status_body(response)
            status = state.get("status")
            if status == "completed":
                result_url = state.get("result_url")
                if not isinstance(result_url, str) or not result_url:
                    raise RuntimeError("MinerU 4.x 任务已完成，但响应缺少 result_url")
                result = self.session.get(
                    result_url, headers=self._same_origin_headers(result_url),
                    timeout=(5, self.timeout), allow_redirects=False,
                )
                if result.status_code != 200:
                    self._response_error(result)
                return result.content
            if status in {"failed", "canceled", "submission_unknown"}:
                raise RuntimeError(f"MinerU 4.x 解析任务失败：{state.get('error') or state}")
            if status not in {
                "prepared", "submitting", "waiting-file", "pending", "running"
            }:
                raise RuntimeError(f"MinerU 4.x 返回了未知任务状态：{status!r}")
            sleep(min(2, max(0, deadline - monotonic())))
        raise TimeoutError(f"等待 MinerU 4.x 解析任务超时（{self.timeout} 秒）")

    @staticmethod
    def _decode_v1_archive(payload):
        try:
            with ZipFile(BytesIO(payload)) as archive:
                middle_files = [
                    name for name in archive.namelist()
                    if PurePosixPath(name).name == "middle_json.json"
                ]
                if len(middle_files) != 1:
                    raise ValueError(
                        f"ZIP 中应有一个 middle_json.json，实际找到 {len(middle_files)} 个"
                    )
                middle = json.loads(archive.read(middle_files[0]))
                logger.info("MinerU 4.x Middle JSON 解析：%s", middle)
                if not isinstance(middle, dict):
                    raise ValueError("middle_json.json 不是 JSON 对象")
                images = {}
                for name in archive.namelist():
                    if name.endswith("/"):
                        continue
                    parts = PurePosixPath(name).parts
                    try:
                        image_dir = max(i for i, part in enumerate(parts) if part.lower() == "images")
                    except ValueError:
                        continue
                    relative = PurePosixPath(*parts[image_dir:]).as_posix()
                    images[relative] = b64encode(archive.read(name)).decode("ascii")
                logger.info("MinerU 4.x ZIP 解析完成：Middle JSON=%s，图像资源=%d", middle_files[0], len(images))
        except BadZipFile as exc:
            raise ValueError("MinerU 4.x 成功响应不是有效的 ZIP 附件") from exc
        return {"middle_json": middle, "images": images}

    def _file_parse(self, file, source_lang, data):
        source = Path(file)
        data["lang_list"] = LANGUAGES.get(base_tag(source_lang), ("", "ch"))[1]
        headers = self._headers()
        logger.info("MinerU 解析：%s，%s/%s", source.name, data["backend"], data.get("effort", data["parse_method"]))
        with source.open("rb") as handle:
            response = self.session.post(
                f"{self.base_url}/v1/file_parse", data=data, headers=headers,
                files={"files": (source.name, handle, "application/pdf")}, timeout=(5, self.timeout),
            )
        if response.status_code == 409:
            try:
                task = response.json()
            except ValueError:
                task = None
            detail = task.get("error") if isinstance(task, dict) else None
            if isinstance(detail, str) and detail.strip():
                logger.warning("MinerU 解析任务失败（HTTP 409）：%s", " ".join(detail.split())[:300])
        response.raise_for_status()
        return response.json()
