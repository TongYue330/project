import json
import sqlite3
from flask import Blueprint, render_template, current_app
from . import models
from .answer_task_routes import upload_page

bp = Blueprint('main', __name__)


@bp.errorhandler(sqlite3.Error)
def unavailable(error):
    current_app.logger.error("历史记录读取失败 error=%s", type(error).__name__)
    return render_template('detail.html', error='暂时无法读取历史记录，请稍后刷新重试。'), 503


@bp.route('/')
def index():
    return render_template('index.html')


@bp.get('/upload')
def upload():
    return upload_page()


@bp.route('/history')
def history():
    records = models.list_questions_with_answers(current_app)
    return render_template('history.html', records=records)


@bp.route('/detail/<int:question_id>')
def detail(question_id):
    data = models.get_question_detail(current_app, question_id) if question_id < 2**63 else None
    if not data:
        return render_template('detail.html', error='记录不存在'), 404
    if data['answer'] and data['answer'].get('steps_json'):
        try:
            steps = json.loads(data['answer']['steps_json'])
            data['answer']['steps'] = steps if isinstance(steps, list) else []
        except json.JSONDecodeError:
            data['answer']['steps'] = []
    return render_template('detail.html', data=data)
