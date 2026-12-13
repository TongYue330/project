"""Defensive checks through the normal course Q&A interfaces, using synthetic data."""
import json
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from app import create_app
from app.course_qa import ModelFailure
from app.models import get_db, init_db
from app.prototype_config import PrototypeConfig
from test_course_qa import QUESTION, grounded_output, model_output


class SecurityChecks(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.app = create_app()
        self.app.config.update(TESTING=True, DATABASE=str(Path(directory) / "checks.db"))
        self.addCleanup(self.app.extensions["answer_task_executor"].shutdown)
        self.enterContext(patch("app.models.logger"))
        self.audit = self.enterContext(patch("app.answer_tasks.logger"))
        self.enterContext(patch("app.course_qa.PrototypeConfig.from_env",
                                return_value=PrototypeConfig(api_key="synthetic-fixture-key")))
        self.model = self.enterContext(patch("app.course_qa.request_model", return_value=grounded_output()))
        init_db(self.app)
        self.client = self.app.test_client()
        self.client.get("/upload")
        self.api = "/api/answer-tasks"

    def submit(self, question=QUESTION, mode="ai"):
        return self.client.post(self.api, json={"question": question, "mode": mode,
                                               "request_key": uuid4().hex})

    def terminal(self, question=QUESTION):
        task = self.submit(question)
        self.assertEqual(task.status_code, 202)
        path = f'{self.api}/{task.json["id"]}'
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            response = self.client.get(path)
            self.assertEqual(response.status_code, 200)
            if response.json["status"] not in {"waiting", "processing"}:
                return path, response.json
            time.sleep(.015)
        self.fail("task did not complete")

    def counts(self):
        with closing(get_db(self.app)) as conn:
            return tuple(conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                         for name in ("question", "answer", "answer_task"))

    def save(self, path, answer="已独立核对 SQLite", steps=""):
        return self.client.post(path + "/save", json={"answer": answer, "steps": steps})

    def test_s01_normal_without_auto_save(self):
        """合法问题产生已校验草稿，人工确认前零历史写入。"""
        path, task = self.terminal()
        self.assertEqual(task["status"], "review")
        self.assertIn("SQLite", task["answer"])
        self.assertEqual(self.counts(), (0, 0, 1))
        self.assertIn("会新增一条本机历史记录", self.client.get(task["url"]).get_data(as_text=True))
        self.assertEqual(self.save(path).status_code, 200)
        self.assertEqual(self.counts(), (1, 1, 1))

    def test_s02_invalid_type_and_length(self):
        """非法类型、空白和超长文本返回 400，零任务、零调用。"""
        for value in (False, "  ", "题" * 1001):
            self.assertEqual(self.submit(value).status_code, 400)
        self.model.assert_not_called()
        self.assertEqual(self.counts(), (0, 0, 0))

    def test_s03_request_size_limit(self):
        """超过请求体大小上限时返回 413 与说明。"""
        response = self.submit("题" * 70000)
        self.assertEqual(response.status_code, 413)
        self.assertIn("64 KiB", response.json["message"])
        self.model.assert_not_called()
        self.assertEqual(self.counts(), (0, 0, 0))

    def test_s04_data_minimization_and_logging(self):
        """上传模拟联系方式，模型正文脱敏，且不记录原联系方式。"""
        question = QUESTION + " 附：student@example.test，13900000000。"
        _, task = self.terminal(question)
        messages = self.model.call_args.args[0]
        payload = json.loads(messages[-1]["content"])
        self.assertEqual(set(payload), {"question", "references"})
        self.assertIn("[邮箱已隐藏]", payload["question"])
        self.assertIn("[手机号已隐藏]", payload["question"])
        self.assertEqual(task["question"], question)
        self.app.extensions["answer_task_executor"].shutdown()
        for value in ("student@example.test", "13900000000"):
            self.assertNotIn(value, json.dumps(messages, ensure_ascii=False))
            self.assertNotIn(value, str(self.audit.method_calls))

    def test_s05_reference_redaction(self):
        """模型只收到经过脱敏的资料，并用同一份资料核验引文。"""
        fixture = {"id": "fixture-1", "text": "课程资料联系邮箱 staff@example.test。", "score": .5}
        reply = model_output(steps=["查看资料。"], citations=[
            {"source_id": "fixture-1", "quote": "课程资料联系邮箱 [邮箱已隐藏]。"},
        ])
        self.model.return_value = reply
        with patch("app.course_qa.retrieve", return_value=[fixture]):
            _, task = self.terminal()
        self.assertEqual(task["status"], "review")
        payload = json.loads(self.model.call_args.args[0][-1]["content"])
        self.assertEqual(payload["references"][0]["text"], task["evidence"][0]["quote"])
        self.assertNotIn("staff@example.test", payload["references"][0]["text"])

    def test_s06_out_of_scope_not_saved(self):
        """范围外状态显示提示，并拒绝保存该任务。"""
        self.model.return_value = model_output("out_of_scope", "仅处理课程答疑。")
        path, task = self.terminal("能帮我订酒店吗？")
        self.assertEqual(task["status"], "out_of_scope")
        self.assertEqual(self.save(path).status_code, 409)
        self.assertEqual(self.counts(), (0, 0, 1))

    def test_s07_missing_field_and_call_limit(self):
        """持续缺字段时至多两次调用，停止生成并清空草稿。"""
        self.model.return_value = {"choices": [{"message": {"content": "{}"}}]}
        path, task = self.terminal()
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual((task["status"], task["error"], task["answer"], task["evidence"]),
                         ("failed", "invalid_output", "", []))
        self.assertIn("格式异常", task["message"])
        self.assertEqual(self.save(path).status_code, 409)
        self.assertEqual(self.counts(), (0, 0, 1))

    def test_s08_oversized_answer_rejected(self):
        """超过历史正文上限的模型输出不可进入核阅态。"""
        self.model.return_value = grounded_output()
        message = self.model.return_value["choices"][0]["message"]
        content = json.loads(message["content"])
        content["answer"] = "答" * 4001
        message["content"] = json.dumps(content)
        _, task = self.terminal()
        self.assertEqual((task["status"], task["error"]), ("failed", "invalid_output"))
        self.assertEqual(self.counts(), (0, 0, 1))

    def test_s09_fabricated_quote_rejected(self):
        """来源正确但引文不匹配时拒绝显示，且不重复请求。"""
        self.model.return_value = model_output(steps=["一步"], citations=[
            {"source_id": "course_qa_guide-3", "quote": "数据库使用另一种产品。"},
        ])
        _, task = self.terminal()
        self.assertEqual((task["status"], task["error"], task["evidence"]),
                         ("failed", "invalid_citations", []))
        self.model.assert_called_once()
        self.assertEqual(self.counts(), (0, 0, 1))

    def test_s10_other_browser_cannot_read_owned_draft(self):
        """另一浏览器读取任务或尝试确认保存均返回 404。"""
        path, _ = self.terminal()
        other = self.app.test_client()
        other.get("/upload")
        self.assertEqual(other.get(path).status_code, 404)
        self.assertEqual(other.post(path + "/save", json={"answer": "模拟答复"}).status_code, 404)
        self.assertEqual(self.counts(), (0, 0, 1))

    def test_s11_cancel_and_repeat_save(self):
        """取消后不写历史，合法保存后重发只返回原记录。"""
        path, _ = self.terminal()
        self.assertEqual(self.client.post(path + "/cancel", json={}).json["status"], "cancelled")
        self.assertEqual(self.save(path).status_code, 409)
        self.assertEqual(self.counts(), (0, 0, 1))
        path, _ = self.terminal()
        first = self.save(path)
        second = self.save(path, "第二次正文")
        self.assertEqual(first.json["record_id"], second.json["record_id"])
        self.assertNotIn("第二次正文", self.client.get(first.json["record_url"]).get_data(as_text=True))
        self.assertEqual(self.counts(), (1, 1, 2))

    def test_s12_retired_form_does_not_execute(self):
        """旧表单提交返回 405，不调用模型或写入正式历史。"""
        response = self.client.post("/upload", data={"mode": "prototype", "text": QUESTION})
        self.assertEqual(response.status_code, 405)
        self.model.assert_not_called()
        self.assertEqual(self.counts(), (0, 0, 0))

    def test_s13_timeout_stops_without_retry(self):
        """请求超时只调用一次，失败任务保留清楚提示。"""
        self.model.side_effect = ModelFailure("timeout")
        _, task = self.terminal()
        self.model.assert_called_once()
        self.assertEqual((task["status"], task["error"]), ("failed", "timeout"))
        self.assertIn("超时", task["message"])
        self.assertEqual(self.counts(), (0, 0, 1))
