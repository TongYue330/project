"""Local rehearsal server with its own persistent history and log."""
import logging
import os
from pathlib import Path

from werkzeug.serving import make_server


ROOT = Path(__file__).resolve().parent


def main():
    directory = ROOT / "data" / "demo"
    directory.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=directory / "demo.log", encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    from app import create_app
    from app.models import init_db
    from app.prototype_config import PrototypeConfig

    # Never forward the local file credential to a custom endpoint.
    if not os.getenv("DASHSCOPE_API_KEY", "").strip():
        key_path = ROOT / "APIkey.txt"
        if key_path.is_file() and PrototypeConfig.from_env().endpoint == PrototypeConfig().endpoint:
            os.environ["DASHSCOPE_API_KEY"] = key_path.read_text(encoding="utf-8-sig").strip()
    if not os.getenv("DASHSCOPE_MODEL", "").strip():
        os.environ["DASHSCOPE_MODEL"] = "qwen4-max"
    config = PrototypeConfig.from_env()
    app = create_app()
    app.config.update(DATABASE=str(directory / "demo.db"), DEMO=True)
    # Bind before initialization so a second launch cannot interrupt active tasks.
    with make_server("127.0.0.1", 5080, app, threaded=True) as server:
        init_db(app)
        print("http://127.0.0.1:5080/   Ctrl+C 停止服务", flush=True)
        print(config.model if config.api_key else "未配置 DASHSCOPE_API_KEY，仅可填写人工解答", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
