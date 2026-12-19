import base64
import io
import json
import unittest
from unittest.mock import patch

from PIL import Image

from app import create_app
from app.answer_task_routes import OWNER_COOKIE
from app.course_qa import ModelFailure
from app.image_question import MAX_BYTES
from app.prototype_config import PrototypeConfig


def picture(fmt="PNG", size=(320, 180)):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format=fmt)
    return buf.getvalue()


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app()
        self.app.config["TESTING"] = True
        self.addCleanup(self.app.extensions["answer_task_executor"].shutdown)
        self.client = self.app.test_client()
        self.client.set_cookie(OWNER_COOKIE, "a" * 32)
        self.model = self.enterContext(patch("app.image_question.request_model"))
        self.audit = self.enterContext(patch("app.answer_task_routes.logger"))
        self.enterContext(patch("app.image_question.PrototypeConfig.from_env",
                                return_value=PrototypeConfig(api_key="synthetic-token")))

    def post(self, data, mime="image/png"):
        return self.client.post("/api/question-image", data=data, content_type=mime)

    def reply(self, question, uncertain=False):
        content = json.dumps(dict(question=question, uncertain=uncertain))
        self.model.return_value = {"choices": [{"message": {"content": content}}],
                                   "usage": {"total_tokens": 400}}

    def test_real_image_decode_and_safe_response(self):
        self.reply("求导数，联系 user@example.test", True)
        for fmt in ["PNG", "JPEG", "WEBP"]:
            r = self.post(picture(fmt), "image/" + fmt.lower())
            self.assertEqual(r.status_code, 200)
            self.assertTrue(r.json["uncertain"])
            self.assertEqual(r.json["total_tokens"], 400)
            self.assertNotIn("user@example.test", r.json["question"])
            messages = self.model.call_args.args[0]
            url = messages[1]["content"][0]["image_url"]["url"]
            self.assertTrue(url.startswith("data:image/jpeg;base64,"))
            self.assertTrue(base64.b64decode(url.split(",")[1]).startswith(bytes.fromhex("ffd8")))
            self.assertNotIn("base64", str(self.audit.method_calls))
            self.assertNotIn("求导数", str(self.audit.method_calls))

    def test_rejects_files_before_call(self):
        self.assertEqual(self.post(b"wrong").status_code, 422)
        self.assertEqual(self.post(b"", "text/plain").status_code, 415)
        self.assertEqual(self.post(picture(size=(12001, 2))).status_code, 422)
        self.assertEqual(self.post(b"x" * (MAX_BYTES + 1)).status_code, 413)
        self.client.delete_cookie(OWNER_COOKIE)
        self.assertEqual(self.post(picture()).status_code, 403)
        self.model.assert_not_called()

    def test_unclear_or_excess_text_not_silently_truncated(self):
        for value in ("", "字" * 1001):
            self.reply(value)
            self.assertEqual(self.post(picture()).status_code, 422)
        self.model.return_value = {"choices": []}
        self.assertEqual(self.post(picture()).status_code, 503)

    def test_timeout_does_not_block_retry(self):
        self.model.side_effect = ModelFailure("timeout")
        for _ in range(3):
            self.assertIn("超时", self.post(picture()).json["message"])
        self.model.side_effect = None
        self.reply("1+1")
        self.assertEqual(self.post(picture()).json["question"], "1+1")
