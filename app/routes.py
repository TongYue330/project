from .logger import logger
import json
import sqlite3
from flask import Blueprint, render_template, request, redirect, url_for, current_app
from . import models
from .ai_mock import mock_answer
from .course_qa import FAILURE_MESSAGES, answer_course_question
from .prototype_config import DEFAULT_PROFILE, DIRECT
from .rag import answer_question
from .answer_task_routes import upload_page

bp = Blueprint('main', __name__)


@bp.route('/')
def index():
    return render_template('index.html')


@bp.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        text = request.form.get('text', '').strip()
        if request.form.get('mode') == 'prototype':
            result = answer_course_question(text, current_app.config.get('PROTOTYPE_PROFILE', DEFAULT_PROFILE))
            logger.info('答疑原型 %s', json.dumps(result.trace(), ensure_ascii=False))
            if result.error:
                return render_template('upload.html', error=FAILURE_MESSAGES[result.error], question_text=text)
            if result.status != 'answered':
                return render_template('upload.html', outcome=result, question_text=text)

            answer = result.answer
            if result.citations:
                references = '\n'.join(f'[{cite["source_id"]}] {cite["quote"]}' for cite in result.citations)
                answer += '\n\n引用依据\n' + references
            elif result.profile == DIRECT:
                answer += '\n\n直接模型回答，未检索课程资料。'
            try:
                question_id = models.save_text_exchange(
                    current_app, text, answer, json.dumps(result.steps, ensure_ascii=False),
                    0.9 if result.citations else 0.7, not result.citations,
                )
            except sqlite3.Error as exc:
                logger.error('答疑保存失败 run_id=%s error=%s', result.run_id, type(exc).__name__)
                return render_template('upload.html', outcome=result, question_text=text,
                                       error='解答已生成，但历史记录保存失败。')
            return redirect(url_for('main.detail', question_id=question_id))

        if not text:
            return render_template('upload.html', error='请输入题目内容')

        if request.form.get('mode') == 'llm':
            raw = answer_question(text, use_rag=request.form.get('use_rag') == 'on')
            if not raw['success']:
                return render_template('upload.html', error=raw['error'])
            parsed = json.loads(raw['content'])
            source_line = '\n\n检索来源：' + '、'.join(raw['sources']) if raw['sources'] else '\n\n检索来源：无（资料不足）'
            result = {'success': True, 'content': parsed['answer'] + source_line, 'steps': parsed['steps'], 'confidence': 0.9 if raw['contexts'] and parsed['status'] == 'answered' else 0.7, 'is_low_confidence': not bool(raw['contexts']) or parsed['status'] != 'answered'}
        else:
            result = mock_answer(text)
            if not result['success']:
                return render_template('upload.html', error=result['message'])

        qid = models.insert_question(current_app, 'text', content=text)
        models.insert_answer(
            current_app, qid,
            content=result['content'],
            steps_json=json.dumps(result['steps'], ensure_ascii=False),
            confidence=result['confidence'],
            is_low_confidence=result['is_low_confidence']
        )
        return redirect(url_for('main.detail', question_id=qid))

    return upload_page()


@bp.route('/history')
def history():
    records = models.list_questions_with_answers(current_app)
    return render_template('history.html', records=records)


@bp.route('/detail/<int:question_id>')
def detail(question_id):
    data = models.get_question_detail(current_app, question_id)
    if not data:
        return render_template('detail.html', error='记录不存在'), 404
    if data['answer'] and data['answer'].get('steps_json'):
        try:
            data['answer']['steps'] = json.loads(data['answer']['steps_json'])
        except json.JSONDecodeError:
            data['answer']['steps'] = []
    return render_template('detail.html', data=data)
