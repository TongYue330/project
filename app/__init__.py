from flask import Flask
import os


def create_app():
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    app.config['SECRET_KEY'] = 'course-project-dev-key'
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app.config['DATABASE'] = os.path.join(base_dir, 'data', 'app.db')
    app.config['UPLOAD_FOLDER'] = os.path.join(base_dir, 'data', 'uploads')

    from . import routes
    from .answer_task_routes import bp as answer_tasks_bp
    from .answer_tasks import install_worker
    app.register_blueprint(routes.bp)
    app.register_blueprint(answer_tasks_bp)
    install_worker(app)

    return app
