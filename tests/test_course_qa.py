import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import create_app
from app.course_qa import ModelFailure, answer_course_question
from app.models import get_db, init_db
from app.prototype_config import DIRECT, GROUNDED, PrototypeConfig


CONFIG = PrototypeConfig(api_key="test")
QUESTION = "本课程作业AI答疑助手用什么数据库保存题目和回答？"


def model_output(status="answered", answer="系统使用 SQLite。", steps=None, citations=None):
    body = {"status": status, "answer": answer, "steps": steps or [], "citations": citations or []}
    return {"choices": [{"message": {"content": json.dumps(body)}}]}


def grounded_output():
    return model_output(
        steps=["用 SQLite 保存题目和回答。"],
        citations=[{"source_id": "course_qa_guide-3", "quote": "使用 SQLite 保存题目和回答记录。"}],
    )


class CourseQuestionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("app.models.logger"))
        self.enterContext(patch("app.routes.logger"))

    def test_rag_validates_and_returns_exact_quote(self):
        with patch("app.course_qa.request_model", return_value=grounded_output()) as model:
            result = answer_course_question(QUESTION, GROUNDED, config=CONFIG)
        messages = model.call_args.args[0]
        references = json.loads(messages[-1]["content"])["references"]
        self.assertIn(result.citations[0]["source_id"], [chunk["source_id"] for chunk in references])
        self.assertEqual(result.status, "answered")
        self.assertNotIn("course_qa_guide-1", result.sources)

    def test_rejects_fake_quote_and_id(self):
        for source_id, quote in [("course_qa_guide-3", "系统使用 MySQL。"),
                                 ("made-up-id", "使用 SQLite 保存题目和回答记录。")]:
            with self.subTest(source_id=source_id, quote=quote):
                response = model_output(steps=["一步"], citations=[{"source_id": source_id, "quote": quote}])
                with patch("app.course_qa.request_model", return_value=response):
                    result = answer_course_question(QUESTION, GROUNDED, config=CONFIG)
                self.assertEqual((result.status, result.stage, result.error),
                                 ("error", "validation", "invalid_citations"))

    def test_missing_feedback_is_completed_without_answering(self):
        reply = model_output("insufficient_evidence", "")
        with patch("app.course_qa.request_model", return_value=reply):
            result = answer_course_question(QUESTION, GROUNDED, config=CONFIG)
            baseline = answer_course_question(QUESTION, DIRECT, config=CONFIG)
        self.assertTrue(result.feedback_completed)
        self.assertIn("补充资料", result.answer)
        self.assertEqual((result.status, result.steps, result.citations), ("insufficient_evidence", [], []))
        self.assertEqual(baseline.error, "invalid_output")

    def test_answered_still_requires_nonempty_answer_and_steps(self):
        for response in (model_output(answer="", steps=["一步"]), model_output()):
            with self.subTest(response=response), patch("app.course_qa.request_model", return_value=response):
                self.assertEqual(answer_course_question(QUESTION, GROUNDED, config=CONFIG).error,
                                 "invalid_output")

    def test_timeout_is_recorded_at_model_stage(self):
        with patch("app.course_qa.urlopen", side_effect=TimeoutError):
            result = answer_course_question(QUESTION, GROUNDED, config=CONFIG)
        self.assertEqual((result.stage, result.error, result.calls), ("model", "timeout", 1))

    def test_empty_input_never_calls_the_model(self):
        with patch("app.course_qa.request_model") as model:
            result = answer_course_question("  ", GROUNDED, config=CONFIG)
        self.assertEqual((result.error, result.calls), ("empty_input", 0))
        model.assert_not_called()

    def test_web_stores_checked_answer_and_keeps_boundary_out_of_history(self):
        with tempfile.TemporaryDirectory() as directory:
            app = create_app()
            app.config.update(TESTING=True, DATABASE=str(Path(directory) / "app.db"))
            init_db(app)
            client = app.test_client()
            with patch("app.course_qa.PrototypeConfig.from_env", return_value=CONFIG):
                responses = [grounded_output(), model_output("insufficient_evidence", "请核对课程通知。")]
                with patch("app.course_qa.request_model", side_effect=responses):
                    success = client.post("/upload", data={"mode": "prototype", "text": QUESTION},
                                          follow_redirects=True)
                    missing = client.post("/upload", data={"mode": "prototype", "text": "考试在哪？"})
            self.assertIn("course_qa_guide-3", success.get_data(as_text=True))
            self.assertIn("资料不足", missing.get_data(as_text=True))
            conn = get_db(app)
            try:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM question").fetchone()[0], 1)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM answer").fetchone()[0], 1)
            finally:
                conn.close()

    def test_web_displays_service_timeout(self):
        app = create_app()
        with patch("app.course_qa.PrototypeConfig.from_env", return_value=CONFIG):
            with patch("app.course_qa.request_model", side_effect=ModelFailure("timeout")):
                response = app.test_client().post("/upload", data={"mode": "prototype", "text": QUESTION})
        self.assertIn("模型响应超时", response.get_data(as_text=True))
