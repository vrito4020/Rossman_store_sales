"""Entrypoint unificado para produção (Coolify / Docker): sobe a API Flask e o Bot Telegram (long-polling)."""

import importlib.util
import os
import sys
import threading
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WEBAPP_DIR = os.path.join(BASE_DIR, "webapp")
BOT_FILE = os.path.join(BASE_DIR, "rossmann-telegram-bot", "rossmann-bot.py")

sys.path.insert(0, WEBAPP_DIR)


def _load_bot_module():
    spec = importlib.util.spec_from_file_location("rossmann_bot", BOT_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _start_bot_delayed(port: int) -> None:
    """Aguarda a API Flask inicializar antes de começar o polling do Telegram."""
    time.sleep(3)
    os.environ.setdefault("ROSSMANN_API_URL", f"http://127.0.0.1:{port}/rossmann/predict")
    bot = _load_bot_module()
    bot.run_polling()


def main() -> None:
    port = int(os.environ.get("PORT", 5000))
    # Importa a API Flask (carrega model_rossman.json uma única vez)
    import handler as api_handler

    bot_thread = threading.Thread(target=_start_bot_delayed, args=(port,), daemon=True)
    bot_thread.start()

    print(f"[INFO] Rossmann API + Bot iniciando na porta {port}...", flush=True)
    api_handler.app.run(host="0.0.0.0", port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
