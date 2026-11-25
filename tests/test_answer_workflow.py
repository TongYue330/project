import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from threading import Event
from unittest.mock import patch
from uuid import uuid4

from app import create_app
from app.answer_tasks import init_answer_tasks
from app.course_qa import Outcome
from app.models import get_db, init_db


def answer(question):
    return Outcome("rag-v2", "qwen-plus", status="answered", answer=f"解答 {question}",
                   steps=[f"步骤 {question}"], citations=[{
                       "source_id": f"notes-{question}", "quote": f"依据 {question}",
                   }], stage="complete", calls=1)


class AnswerWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("app.answer_tasks.logger"))
        self.enterContext(patch("app.models.logger"))
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.app = create_app()
        self.app.config.update(TESTING=True, DATABASE=str(Path(root) / "workflow.db"),
                               ANSWER_TASK_GENERATOR=answer)
        self.addCleanup(self.app.extensions["answer_task_executor"].shutdown)
        init_db(self.app)
        self.client = self.app.test_client()
        self.assertIn("生成 AI 解答", self.client.get("/upload").get_data(as_text=True))
        self.api = "/api/answer-tasks"

    def submit(self, question, mode="ai", key=None, parent_id=None):
        return self.client.post(self.api, json={
            "question": question, "mode": mode, "request_key": key or uuid4().hex, "parent_id": parent_id,
        })

    def state(self, task):
        response = self.client.get(f"{self.api}/{task['id']}")
        self.assertEqual(response.status_code, 200)
        return response.json

    def wait_for(self, task, expected):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            result = self.state(task)
            if result["status"] == expected:
                return result
            time.sleep(.01)
        self.fail(f"task did not reach {expected}: {self.state(task)}")

    def counts(self):
        with closing(get_db(self.app)) as conn:
            return tuple(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                         for table in ("question", "answer", "answer_task"))

    def save(self, task, text, steps=""):
        return self.client.post(f"{self.api}/{task['id']}/save", json={"answer": text, "steps": steps})

    def test_e01_review_edit_and_history(self):
        task = self.submit("SQLite").json
        result = self.wait_for(task, "review")
        self.assertEqual(result["evidence"][0]["source_id"], "notes-SQLite")
        self.assertEqual(self.counts(), (0, 0, 1))
        saved = self.save(task, "我核对后补充了连接查询解释", "讲解 LEFT JOIN").json
        detail = self.client.get(saved["record_url"]).get_data(as_text=True)
        self.assertIn("AI 草稿经人工编辑", detail)
        self.assertIn("未用于核验人工改动", detail)
        self.assertIn("我核对后补充了连接查询解释", detail)
        self.assertIn("讲解 LEFT JOIN", detail)
        self.assertIn("SQLite", self.client.get("/history").get_data(as_text=True))
        self.assertEqual(self.counts(), (1, 1, 1))

    def test_e02_invalid_input_is_rejected_before_queue(self):
        self.assertEqual(self.submit("  ").status_code, 400)
        self.assertEqual(self.submit("题" * 1001).status_code, 400)
        self.assertEqual(self.submit(42).status_code, 400)
        self.assertEqual(self.counts(), (0, 0, 0))

    def test_e03_refresh_while_waiting_restores_identity(self):
        release = Event()
        self.addCleanup(release.set)

        def delayed(question):
            release.wait(4)
            return answer(question)

        self.app.config["ANSWER_TASK_GENERATOR"] = delayed
        task = self.submit("刷新测试").json
        self.wait_for(task, "processing")
        refreshed = self.client.get(task["url"]).get_data(as_text=True)
        self.assertIn(task["id"], refreshed)
        self.assertIn("正在生成", refreshed)
        self.assertIn("刷新测试", refreshed)
        release.set()
        self.wait_for(task, "review")

    def test_e04_duplicate_submission_and_save(self):
        key = uuid4().hex
        first = self.submit("去重", key=key).json
        second = self.submit("去重", key=key).json
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(self.submit("更换内容", key=key).status_code, 409)
        self.wait_for(first, "review")
        a = self.save(first, "一次保存")
        b = self.save(first, "重复保存不覆盖")
        self.assertEqual(a.json["record_url"], b.json["record_url"])
        self.assertIn("一次保存", self.client.get(a.json["record_url"]).get_data(as_text=True))
        self.assertEqual(self.counts(), (1, 1, 1))

    def test_e05_two_tasks_reverse_completion_do_not_mix(self):
        slow_started, release_slow = Event(), Event()
        self.addCleanup(release_slow.set)

        def interleaved(question):
            if question == "任务甲":
                slow_started.set()
                release_slow.wait(4)
            return answer(question)

        self.app.config["ANSWER_TASK_GENERATOR"] = interleaved
        a = self.submit("任务甲").json
        self.assertTrue(slow_started.wait(3))
        b = self.submit("任务乙").json
        fast = self.wait_for(b, "review")
        self.assertEqual(self.state(a)["status"], "processing")
        self.assertEqual(fast["evidence"][0]["quote"], "依据 任务乙")
        release_slow.set()
        slow = self.wait_for(a, "review")
        self.assertEqual(slow["answer"], "解答 任务甲")
        self.assertEqual(slow["evidence"][0]["quote"], "依据 任务甲")
        self.assertIsNone(self.state(b)["record_id"])

    def test_e06_cancel_discards_late_result(self):
        release = Event()
        self.addCleanup(release.set)

        def delayed(question):
            release.wait(4)
            return answer(question)

        self.app.config["ANSWER_TASK_GENERATOR"] = delayed
        task = self.submit("取消测试").json
        self.wait_for(task, "processing")
        result = self.client.post(f"{self.api}/{task['id']}/cancel", json={}).json
        self.assertEqual(result["status"], "cancelled")
        release.set()
        self.app.extensions["answer_task_executor"].shutdown(wait=True)
        finished = self.state(task)
        self.assertEqual((finished["status"], finished["answer"], finished["evidence"]), ("cancelled", "", []))
        self.assertEqual(self.save(task, "迟到答案").status_code, 409)
        self.assertEqual(self.counts(), (0, 0, 1))

    def test_e07_timeout_allows_manual_fallback(self):
        self.app.config["ANSWER_TASK_GENERATOR"] = lambda _: Outcome("rag-v2", "qwen-plus", error="timeout")
        task = self.submit("超时后转人工").json
        failed = self.wait_for(task, "failed")
        self.assertIn("超时", failed["message"])
        manual = self.submit(task["question"], mode="manual", parent_id=task["id"]).json
        self.assertEqual(manual["status"], "manual")
        self.assertEqual(manual["parent_id"], task["id"])
        saved = self.save(manual, "由同学核对的解答").json
        self.assertIn("来源标记：人工解答", self.client.get(saved["record_url"]).get_data(as_text=True))

    def test_e08_no_evidence_and_invalid_output_have_separate_feedback(self):
        self.app.config["ANSWER_TASK_GENERATOR"] = lambda _: Outcome(
            "rag-v2", "qwen-plus", status="insufficient_evidence", answer="现有资料不足。")
        original = self.submit("下周考试教室").json
        self.assertEqual(self.wait_for(original, "insufficient_evidence")["answer"], "现有资料不足。")
        self.assertEqual(self.save(original, "不可直接当作答案").status_code, 409)
        self.app.config["ANSWER_TASK_GENERATOR"] = lambda _: Outcome(
            "rag-v2", "qwen-plus", stage="validation", error="invalid_output")
        retry = self.submit("修改后的题目", parent_id=original["id"]).json
        self.assertNotEqual(retry["id"], original["id"])
        self.assertEqual(self.wait_for(retry, "failed")["error"], "invalid_output")
        self.assertEqual(self.counts(), (0, 0, 2))

    def test_e09_browser_ownership_and_restart(self):
        self.app.extensions["answer_task_executor"].shutdown(wait=True)
        task = self.submit("恢复测试", mode="manual").json
        with closing(get_db(self.app)) as conn, conn:
            conn.execute("UPDATE answer_task SET status='processing' WHERE id=?", (task["id"],))
        init_answer_tasks(self.app)
        self.assertEqual(self.state(task)["error"], "interrupted")
        other = self.app.test_client()
        other.get("/upload")
        self.assertEqual(other.get(task["url"]).status_code, 404)
        self.assertEqual(other.post(f"{self.api}/{task['id']}/cancel", json={}).status_code, 404)

    def test_e10_direct_url_respects_retention(self):
        task = self.submit("过期测试", mode="manual").json
        with closing(get_db(self.app)) as conn, conn:
            conn.execute("UPDATE answer_task SET updated_at=datetime('now','-8 days') WHERE id=?", (task["id"],))
        self.assertEqual(self.client.get(task["url"]).status_code, 404)
        self.assertEqual(self.save(task, "过期草稿不应保存").status_code, 404)
        self.assertEqual(self.counts()[:2], (0, 0))

    def test_e11_failed_save_rolls_back_question_and_allows_retry(self):
        task = self.submit("事务测试", mode="manual").json
        with closing(get_db(self.app)) as conn, conn:
            conn.execute("""
                CREATE TRIGGER simulated_write_failure BEFORE INSERT ON answer
                BEGIN SELECT RAISE(ABORT, 'simulated write failure'); END
            """)
        self.assertEqual(self.save(task, "暂时无法写入").status_code, 503)
        self.assertEqual(self.counts(), (0, 0, 1))
        self.assertEqual(self.state(task)["status"], "manual")
        with closing(get_db(self.app)) as conn, conn:
            conn.execute("DROP TRIGGER simulated_write_failure")
        self.assertEqual(self.save(task, "可以重试").json["status"], "saved")
