import json
import unittest
from unittest.mock import patch

from app.course_qa import ModelFailure, answer_course_question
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
    def test_hybrid_general_with_empty_or_irrelevant_notes(self):
        response = model_output("general", "导数是 2x。", ["使用幂函数求导公式。"])
        for notes in ([], [{"id": "other", "text": "二分查找", "score": .2}]):
            with patch("app.course_qa.retrieve", return_value=notes), patch(
                    "app.course_qa.request_model", return_value=response) as model:
                result = answer_course_question("求 x² 的导数", config=CONFIG)
                self.assertEqual((result.status, result.basis, result.citations), ("answered", "general", []))
                model.assert_called_once()
                self.assertEqual(result.trace()["basis"], "general")

    def test_hybrid_partial_coverage_keeps_exact_citations(self):
        cite = {"source_id": "course_study_notes-3", "quote": "可以用 append 追加元素。"}
        reply = model_output("mixed", "列表可追加。通用知识补充：均摊 O(1)。", ["分析扩容成本。"], [cite])
        with patch("app.course_qa.request_model", return_value=reply):
            result = answer_course_question("Python 列表的 append 操作时间复杂度是多少？", config=CONFIG)
        self.assertEqual((result.status, result.basis, result.citations), ("answered", "mixed", [cite]))

    def test_hybrid_rejects_mislabelled_or_invalid_evidence(self):
        bad = [{"source_id": "fake", "quote": "不存在的笔记"}]
        for status, cites in (("general", bad), ("mixed", bad), ("mixed", []), ("answered", [])):
            with patch("app.course_qa.request_model", return_value=model_output(status, "结果", ["推导"], cites)):
                result = answer_course_question("求函数的导数", config=CONFIG)
                self.assertEqual(result.error, "invalid_citations")

    def test_hybrid_does_not_guess_school_or_project_facts(self):
        with patch("app.course_qa.request_model", return_value=model_output("general", "猜测", ["猜测"])):
            for question in ("学校考试时间是什么？", "本答疑系统用什么数据库？", "个人账户最多能保存多少条？"):
                result = answer_course_question(question, config=CONFIG)
                self.assertEqual((result.status, result.steps, result.basis), ("insufficient_evidence", [], ""))
                self.assertNotIn("猜测", result.answer)

    def test_arithmetic_without_notes_or_api(self):
        with patch("app.course_qa.request_model") as model, patch("app.course_qa.retrieve") as retrieve:
            for question, expected in [
                ("867678+677868796等于多少", "678736474"),
                ("请计算：（３＋４）× 5 - 6 ÷ 2 =？", "32"),
                ("0.1+0.2", "0.3"), ("1/3+1/3", "2/3"), ("-3 × (-4)", "12"),
            ]:
                with self.subTest(question=question):
                    result = answer_course_question(question, config=PrototypeConfig())
                    self.assertEqual(result.status, "answered")
                    self.assertEqual(result.answer.split(" = ")[-1], expected)
                    self.assertEqual((result.model, result.calls, result.citations), ("local-arithmetic", 0, []))
            zero = answer_course_question("9/(3-3)", config=CONFIG)
            self.assertEqual(zero.status, "needs_clarification")
            model.assert_not_called()
            retrieve.assert_not_called()

    def test_only_complete_arithmetic_uses_calculator(self):
        from app.arithmetic import calculate
        for question in ["考试日期是2026-12-19吗？", "2²+3", "2**100", "1//2", "2+2，请解释", "1+"*200+"1"]:
            self.assertIsNone(calculate(question))

    def test_multiline_model_step_stays_one_review_step(self):
        output = model_output(steps=["第一行\n第二行"])
        with patch("app.course_qa.request_model", return_value=output):
            result = answer_course_question(QUESTION, DIRECT, config=CONFIG)
        self.assertEqual(result.steps, ["第一行 第二行"])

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
