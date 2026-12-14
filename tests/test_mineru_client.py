import base64
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import requests

from src.services.mineru_client import MinerUClient


def _response(status, *, body=None, content=b"", url="http://mineru.test"):
    response = requests.Response()
    response.status_code = status
    response.url = url
    response._content = json.dumps(body).encode() if body is not None else content
    return response


def _archive():
    middle = {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "pages": [{"page_idx": 0, "blocks": []}],
    }
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("middle_json.json", json.dumps(middle))
        archive.writestr("images/page_0_image_0.png", b"fixture-image")
    return buffer.getvalue(), middle


class MinerUClientV1Tests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.source = Path(self.temp_dir.name) / "source.pdf"
        self.source.write_bytes(b"%PDF-fixture")
        self.client = MinerUClient("http://mineru.test", api_mode="v1_file_parse")

    def test_v1_file_parse_unpacks_middle_json_and_image_assets(self):
        archive, middle = _archive()
        with patch.object(self.client.session, "post", return_value=_response(200, content=archive)) as post:
            result = self.client.parse_document(self.source)

        request = post.call_args.kwargs
        self.assertEqual(post.call_args.args[0], "http://mineru.test/v1/file_parse")
        self.assertEqual(request["data"]["output_formats"], "default")
        self.assertEqual(request["data"]["tier"], "standard")
        self.assertEqual(set(request["files"]), {"file"})
        self.assertEqual(result["middle_json"], middle)
        self.assertEqual(
            base64.b64decode(result["images"]["images/page_0_image_0.png"]),
            b"fixture-image",
        )

    def test_v1_file_parse_polls_202_then_downloads_zip(self):
        archive, middle = _archive()
        with (
            patch.object(self.client.session, "post", return_value=_response(
                202, body={"status_url": "http://mineru.test/v1/file_parse/request-1"}
            )),
            patch.object(self.client.session, "get", side_effect=[
                _response(200, body={
                    "status": "completed",
                    "result_url": "http://mineru.test/v1/file_parse/request-1/result",
                }),
                _response(200, content=archive),
            ]) as get,
        ):
            with patch("src.services.mineru_client.sleep"):
                result = self.client.parse_document(self.source)

        self.assertEqual(get.call_count, 2)
        self.assertEqual(result["middle_json"], middle)

    def test_v1_tasks_creates_json_task_uploads_and_downloads_result(self):
        archive, middle = _archive()
        client = MinerUClient(
            "http://mineru.test", api_key="test-key", api_mode="v1_tasks"
        )
        with (
            patch.object(client.session, "post", return_value=_response(202, body={
                "task_id": "task-1",
                "status": "waiting-file",
                "files": [{
                    "file_id": "file-1",
                    "file_name": self.source.name,
                    "status": "waiting-file",
                    "upload": {
                        "url": "http://storage.test/upload",
                        "headers": {"X-Upload-Token": "signed"},
                    },
                }],
            })) as post,
            patch.object(client.session, "put", return_value=_response(200)) as put,
            patch.object(client.session, "get", side_effect=[
                _response(200, body={
                    "task_id": "task-1",
                    "status": "completed",
                    "files": [{
                        "file_id": "file-1",
                        "file_name": self.source.name,
                        "status": "completed",
                        "result_url": "http://mineru.test/v1/files/file-1/content",
                    }],
                }),
                _response(200, content=archive),
            ]) as get,
        ):
            result = client.parse_document(self.source)

        request = post.call_args.kwargs
        self.assertEqual(post.call_args.args[0], "http://mineru.test/v1/tasks")
        self.assertEqual(request["json"]["files"], [{
            "file_name": self.source.name,
            "bytes": self.source.stat().st_size,
        }])
        self.assertNotIn("data", request)
        self.assertEqual(request["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(put.call_args.args[0], "http://storage.test/upload")
        self.assertNotIn("Authorization", put.call_args.kwargs["headers"])
        self.assertEqual(put.call_args.kwargs["headers"]["Content-Length"], str(self.source.stat().st_size))
        self.assertEqual(get.call_count, 2)
        self.assertEqual(result["middle_json"], middle)

    def test_v1_ocr_model_output_is_rejected_explicitly(self):
        with self.assertRaisesRegex(RuntimeError, "不再返回 model_output"):
            self.client.parse_ocr(self.source)

    def test_legacy_mode_keeps_the_existing_endpoint_and_form(self):
        client = MinerUClient("http://mineru.test", api_mode="legacy")
        response = _response(200, body={"results": {}})
        with patch.object(client.session, "post", return_value=response) as post:
            self.assertEqual(client.parse_document(self.source), {"results": {}})

        request = post.call_args.kwargs
        self.assertEqual(post.call_args.args[0], "http://mineru.test/file_parse")
        self.assertEqual(set(request["files"]), {"files"})
        self.assertEqual(request["data"]["backend"], "hybrid-engine")


if __name__ == "__main__":
    unittest.main()
