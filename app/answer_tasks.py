"""Durable, browser-scoped state for local answer generation and review."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from uuid import uuid4

from .course_qa import FAILURE_MESSAGES, answer_course_question
from .logger import logger
from .models import get_db, insert_text_exchange


ACTIVE = ("waiting", "processing")
RETRYABLE = ("review", "needs_clarification", "insufficient_evidence", "out_of_scope", "failed", "cancelled")
REVIEWABLE = ("review", "manual")
TASK_MESSAGES = {
    **FAILURE_MESSAGES,
    "interrupted": "服务已重启，此次生成已停止。可以重新生成或填写人工解答。",
    "internal": "生成过程发生错误。可以重新生成或填写人工解答。",
}
STATE_BY_OUTCOME = {"answered": "review"}
BASIS_LABELS = {
    "notes": "本地知识库",
    "general": "模型通用知识",
    "mixed": "本地知识库 + 模型通用知识",
}
VISIBLE_TASK = "(status IN ('waiting','processing') OR updated_at >= datetime('now', '-7 days'))"


class TaskError(ValueError):
    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


def init_answer_tasks(app):
    with closing(get_db(app)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS answer_task (
                id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                request_key TEXT NOT NULL,
                parent_id TEXT,
                question TEXT NOT NULL,
                original_mode TEXT NOT NULL,
                status TEXT NOT NULL,
                answer TEXT,
                steps TEXT,
                evidence TEXT,
                error TEXT,
                record_id INTEGER,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (owner, request_key)
            )
        """)
        if "metrics" not in {col["name"] for col in conn.execute("PRAGMA table_info(answer_task)")}:
            conn.execute("ALTER TABLE answer_task ADD COLUMN metrics TEXT")
        conn.execute("""
            UPDATE answer_task SET status='failed', error='interrupted', updated_at=CURRENT_TIMESTAMP
            WHERE status IN ('waiting', 'processing')
        """)
        _prune(conn)


def install_worker(app):
    app.extensions["answer_task_executor"] = ThreadPoolExecutor(max_workers=2, thread_name_prefix="course-answer")


def _expire_stalled(conn):
    # Allow two 20-second calls plus queue/IO margin. Late writes require an active state.
    conn.execute("""
        UPDATE answer_task SET status='failed', error='timeout', updated_at=CURRENT_TIMESTAMP
        WHERE status IN ('waiting','processing') AND updated_at <= datetime('now','-60 seconds')
    """)


def _prune(conn):
    _expire_stalled(conn)
    conn.execute("""
        DELETE FROM answer_task
        WHERE status NOT IN ('waiting', 'processing') AND updated_at < datetime('now', '-7 days')
    """)


def _task(conn, owner, task_id):
    row = conn.execute(
        f"""SELECT *, updated_at <= datetime('now','-60 seconds') AS overdue
            FROM answer_task WHERE owner=? AND id=? AND {VISIBLE_TASK}""", (owner, task_id)
    ).fetchone()
    if row is None:
        raise TaskError("此任务不存在、已过期或属于另一个浏览器。请重新提交题目。", 404)
    return row


def _view(row):
    return {
        "id": row["id"], "parent_id": row["parent_id"], "question": row["question"],
        "from_image": row["original_mode"] == "image",
        "status": row["status"], "answer": row["answer"] or "",
        "steps": json.loads(row["steps"] or "[]"), "evidence": json.loads(row["evidence"] or "[]"),
        "error": row["error"], "message": TASK_MESSAGES.get(row["error"], ""),
        "record_id": row["record_id"], "created_at": row["created_at"],
        "metrics": json.loads(row["metrics"] or "null"),
    }


def get_task(app, owner, task_id):
    with closing(get_db(app)) as conn, conn:
        row = _task(conn, owner, task_id)
        if row["status"] in ACTIVE and row["overdue"]:
            _expire_stalled(conn)
            row = _task(conn, owner, task_id)
        return _view(row)


def recent_tasks(app, owner):
    with closing(get_db(app)) as conn, conn:
        _prune(conn)
        return [_view(row) for row in conn.execute("""
            SELECT * FROM answer_task WHERE owner=? ORDER BY created_at DESC, rowid DESC LIMIT 12
        """, (owner,))]


def create_task(app, owner, key, question, mode, parent_id=None):
    status = "manual" if mode == "manual" else "waiting"
    with closing(get_db(app)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        _prune(conn)
        previous = conn.execute(
            "SELECT * FROM answer_task WHERE owner=? AND request_key=?", (owner, key)
        ).fetchone()
        if previous is not None:
            if (previous["question"], previous["original_mode"], previous["parent_id"]) != (question, mode, parent_id):
                raise TaskError("该提交编号已用于另一项操作，请重新提交。")
            return _view(previous)
        if parent_id:
            parent = _task(conn, owner, parent_id)
            if parent["status"] not in RETRYABLE:
                raise TaskError("请先取消正在生成的任务，或返回上传页开始新题。")
        if status == "waiting":
            active = conn.execute(
                "SELECT COUNT(*) FROM answer_task WHERE status IN ('waiting','processing')"
            ).fetchone()[0]
            if active >= 12:
                raise TaskError("答疑任务较多，请稍候重试，也可以填写人工解答。", 429)
        task_id = uuid4().hex
        conn.execute("""
            INSERT INTO answer_task (id, owner, request_key, parent_id, question, original_mode, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (task_id, owner, key, parent_id, question, mode, status))
        result = _view(_task(conn, owner, task_id))
    if status == "waiting":
        try:
            app.extensions["answer_task_executor"].submit(_generate, app, task_id, question)
        except RuntimeError:
            _complete(app, task_id, "failed", error="interrupted", expected="waiting")
            return get_task(app, owner, task_id)
    return result


def _complete(app, task_id, status, *, error=None, answer=None, steps=None, citations=None,
              metrics=None, expected="processing"):
    with closing(get_db(app)) as conn, conn:
        _expire_stalled(conn)
        updated = conn.execute("""
            UPDATE answer_task SET status=?, error=?, answer=?, steps=?, evidence=?, metrics=?, updated_at=CURRENT_TIMESTAMP
            WHERE id=? AND status=?
        """, (status, error, answer, json.dumps(steps or [], ensure_ascii=False),
              json.dumps(citations or [], ensure_ascii=False), json.dumps(metrics), task_id, expected))
        return updated.rowcount == 1


def _generate(app, task_id, question):
    with closing(get_db(app)) as conn, conn:
        _expire_stalled(conn)
        claimed = conn.execute("""
            UPDATE answer_task SET status='processing', updated_at=CURRENT_TIMESTAMP
            WHERE id=? AND status='waiting'
        """, (task_id,)).rowcount
    if not claimed:
        return
    logger.info("答疑任务 started task_id=%s", task_id)
    try:
        generator = app.config.get("ANSWER_TASK_GENERATOR") or answer_course_question
        result = generator(question)
        status = "failed" if result.error else STATE_BY_OUTCOME.get(result.status, result.status)
        metrics = dict(model=result.model, basis=result.basis, elapsed_ms=result.elapsed_ms, calls=result.calls,
                       total_tokens=result.usage.get("total_tokens"), http_status=result.http_status)
        accepted = _complete(app, task_id, status, error=result.error or None, metrics=metrics,
                             answer=result.answer, steps=result.steps, citations=result.citations)
        logger.info("答疑任务 task_id=%s accepted=%s %s", task_id, accepted,
                    json.dumps(result.trace(), ensure_ascii=False))
    except Exception:
        logger.exception("答疑任务异常 task_id=%s", task_id)
        _complete(app, task_id, "failed", error="internal")


def cancel_task(app, owner, task_id):
    with closing(get_db(app)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = _task(conn, owner, task_id)
        if row["status"] in (*ACTIVE, *REVIEWABLE, "needs_clarification", "insufficient_evidence", "out_of_scope", "failed"):
            conn.execute("""
                UPDATE answer_task SET status='cancelled', answer=NULL, steps=NULL,
                evidence=NULL, error=NULL, updated_at=CURRENT_TIMESTAMP WHERE id=?
            """, (task_id,))
            logger.info("答疑任务 cancelled task_id=%s", task_id)
        elif row["status"] != "cancelled":
            raise TaskError("任务已经保存，请打开历史记录。")
        return _view(_task(conn, owner, task_id))


def save_task(app, owner, task_id, answer, steps):
    with closing(get_db(app)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        row = _task(conn, owner, task_id)
        if row["status"] == "saved":
            return _view(row)
        if row["status"] not in REVIEWABLE:
            raise TaskError("任务当前无法保存，请先生成有效解答或填写人工解答。")
        manual = row["status"] == "manual"
        original_steps = json.loads(row["steps"] or "[]")
        edited = not manual and (answer != row["answer"] or steps != original_steps)
        evidence = json.loads(row["evidence"] or "[]")
        label = "人工解答" if manual else "AI 草稿经人工编辑" if edited else "已核阅的 AI 解答"
        metrics = json.loads(row["metrics"] or "null") or {}
        if metrics.get("model") == "local-arithmetic":
            label = "本地计算经人工编辑" if edited else "已核阅的本地计算"
        content = f"{answer}\n\n来源标记：{label}"
        basis = BASIS_LABELS.get(metrics.get("basis"))
        if basis:
            content += f"\n原草稿依据：{basis}"
        if evidence:
            heading = "原 AI 草稿引用（未用于核验人工改动）" if edited else "引用依据"
            content += "\n\n" + heading + "\n" + "\n".join(
                f'[{cite["source_id"]}] {cite["quote"]}' for cite in evidence
            )
        record_id = insert_text_exchange(conn, row["question"], content,
                                         json.dumps(steps, ensure_ascii=False),
                                         None, False, input_type="image" if row["original_mode"] == "image" else "text")
        conn.execute("""
            UPDATE answer_task SET status='saved', record_id=?, answer=NULL, steps=NULL, evidence=NULL,
            updated_at=CURRENT_TIMESTAMP WHERE id=?
        """, (record_id, task_id))
        logger.info("答疑任务 saved task_id=%s record_id=%s mode=%s", task_id, record_id, label)
        return _view(_task(conn, owner, task_id))
