"""Flask endpoints for the integrated answer workflow."""

import re
import sqlite3
from secrets import token_hex

from flask import Blueprint, current_app, jsonify, make_response, render_template, request, url_for
from werkzeug.exceptions import RequestEntityTooLarge

from . import answer_tasks as tasks
from .logger import logger
from .prototype_config import PrototypeConfig


bp = Blueprint("answer_tasks", __name__)
OWNER_COOKIE = "course_answer_owner"
TOKEN = re.compile(r"[A-Fa-f0-9]{32}")
STATUS_LABELS = {
    "waiting": "等待处理", "processing": "正在生成", "review": "解答待核阅",
    "manual": "填写人工解答", "needs_clarification": "请补充题目信息",
    "insufficient_evidence": "资料不足", "out_of_scope": "超出答疑范围",
    "failed": "生成失败", "cancelled": "任务已取消", "saved": "已保存到历史",
}


def _owner():
    owner = request.cookies.get(OWNER_COOKIE, "")
    if not TOKEN.fullmatch(owner):
        raise tasks.TaskError("请先从上传题目页面开始。", 403)
    return owner


def upload_page():
    owner = request.cookies.get(OWNER_COOKIE, "")
    if not TOKEN.fullmatch(owner):
        owner = token_hex(16)
    try:
        recent = tasks.recent_tasks(current_app, owner)
    except sqlite3.Error as error:
        return database_error(error)
    result = make_response(render_template(
        "task_upload.html", recent=recent, labels=STATUS_LABELS,
        max_question=PrototypeConfig().max_question_chars,
    ))
    result.set_cookie(OWNER_COOKIE, owner, httponly=True, samesite="Lax", secure=request.is_secure,
                      max_age=7 * 24 * 60 * 60)
    result.headers["Cache-Control"] = "no-store"
    return result


def _json():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise tasks.TaskError("请提交有效的表单数据。", 400)
    return body


def _text(body, name, label, limit, *, required=True):
    raw = body.get(name, "")
    if not isinstance(raw, str):
        raise tasks.TaskError(f"{label}格式错误。", 400)
    value = raw.strip()
    if required and not value:
        raise tasks.TaskError(f"请输入{label}。", 400)
    if len(value) > limit:
        raise tasks.TaskError(f"{label}最多 {limit} 字符。", 400)
    return value


def _present(task):
    task["url"] = url_for("answer_tasks.task_page", task_id=task["id"])
    task["label"] = STATUS_LABELS[task["status"]]
    task["record_url"] = url_for("main.detail", question_id=task["record_id"]) if task["record_id"] else None
    return task


@bp.errorhandler(tasks.TaskError)
def task_error(error):
    if request.path.startswith("/api/"):
        return jsonify(message=str(error)), error.status
    return render_template("task_page.html", missing=str(error)), error.status


@bp.errorhandler(RequestEntityTooLarge)
def request_too_large(error):
    return task_error(tasks.TaskError("请求体超过 64 KiB，请精简内容后再提交。", 413))


@bp.errorhandler(sqlite3.Error)
def database_error(error):
    logger.error("答疑任务数据库异常 error=%s", type(error).__name__)
    return task_error(tasks.TaskError("暂时无法读取或保存任务。请稍后刷新当前页面核对状态。", 503))


@bp.after_request
def no_cache(response):
    response.headers["Cache-Control"] = "no-store"
    return response


@bp.post("/api/answer-tasks")
def new_task():
    owner = _owner()
    body = _json()
    question = _text(body, "question", "题目文字", PrototypeConfig().max_question_chars)
    key, mode, parent = body.get("request_key"), body.get("mode"), body.get("parent_id")
    if not isinstance(key, str) or not TOKEN.fullmatch(key) or mode not in ("ai", "manual"):
        raise tasks.TaskError("请重新提交题目。", 400)
    if parent is not None and (not isinstance(parent, str) or not TOKEN.fullmatch(parent)):
        raise tasks.TaskError("原任务编号无效。", 400)
    return jsonify(_present(tasks.create_task(current_app._get_current_object(), owner, key, question, mode, parent))), 202


@bp.get("/tasks/<task_id>")
def task_page(task_id):
    task = _present(tasks.get_task(current_app, _owner(), task_id))
    return render_template("task_page.html", task=task, max_question=PrototypeConfig().max_question_chars)


@bp.get("/api/answer-tasks/<task_id>")
def task_status(task_id):
    return jsonify(_present(tasks.get_task(current_app, _owner(), task_id)))


@bp.post("/api/answer-tasks/<task_id>/cancel")
def cancel_task(task_id):
    _json()
    return jsonify(_present(tasks.cancel_task(current_app, _owner(), task_id)))


@bp.post("/api/answer-tasks/<task_id>/save")
def save_task(task_id):
    owner = _owner()
    body = _json()
    answer = _text(body, "answer", "解答正文", 4000)
    steps_text = _text(body, "steps", "解题步骤", 2500, required=False)
    steps = [line.strip() for line in steps_text.splitlines() if line.strip()]
    if len(steps) > 8 or any(len(line) > 600 for line in steps):
        raise tasks.TaskError("最多填写 8 个步骤，每步最多 600 字符。", 400)
    return jsonify(_present(tasks.save_task(current_app, owner, task_id, answer, steps)))
