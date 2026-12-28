"""Bot do Telegram (long-polling) para previsão de vendas das próximas 6 semanas — Rossmann.

Não exige webhook público nem Heroku: consulta `getUpdates` diretamente no Telegram
e envia os dados da loja para a API Flask (`ROSSMANN_API_URL`, padrão local na porta 5000).

Variáveis de ambiente:
    TELEGRAM_TOKEN    (obrigatória) Token gerado pelo @BotFather
    ROSSMANN_API_URL  (opcional)    Padrão: http://127.0.0.1:5000/rossmann/predict
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime

import pandas as pd
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_CSV = os.path.join(BASE_DIR, "test.csv")
STORE_CSV = os.path.join(BASE_DIR, "store.csv")

TELEGRAM_API_BASE = "https://api.telegram.org/bot{token}"


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] [BOT] {msg}", flush=True)


def _fmt_eur(value: float) -> str:
    """Formata valor monetário no padrão brasileiro (€ 183.566,97)."""
    return "€ " + f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def send_message(token: str, chat_id: int, text: str) -> None:
    """Envia mensagem formatada em Markdown para o chat do Telegram."""
    url = f"{TELEGRAM_API_BASE.format(token=token)}/sendMessage"
    try:
        r = requests.post(
            url,
            json={"chat_id": chat_id, "text": text, "parse_mode": "Markdown"},
            timeout=15,
        )
        if r.status_code != 200:
            _log(f"Falha ao enviar mensagem (HTTP {r.status_code}): {r.text[:200]}")
    except Exception as exc:
        _log(f"Erro ao enviar mensagem para {chat_id}: {exc}")


class StoreRepository:
    """Carrega `test.csv` e `store.csv` uma única vez em memória para respostas rápidas."""

    def __init__(self, test_path: str = TEST_CSV, store_path: str = STORE_CSV):
        df_test = pd.read_csv(test_path)
        df_store = pd.read_csv(store_path)
        merged = pd.merge(df_test, df_store, how="left", on="Store")
        self.df = merged
        self.available_stores = sorted(merged["Store"].dropna().astype(int).unique().tolist())

    def get_store_payload(self, store_id: int) -> str | None:
        df_s = self.df[self.df["Store"] == store_id]
        if df_s.empty:
            return None
        df_s = df_s[(df_s["Open"] != 0) & (~df_s["Open"].isnull())].copy()
        if df_s.empty:
            return "CLOSED"
        if "Id" in df_s.columns:
            df_s = df_s.drop("Id", axis=1)
        return json.dumps(df_s.to_dict(orient="records"))


def predict_store(api_url: str, payload: str) -> pd.DataFrame:
    """Chama a API Flask de predição e devolve o DataFrame com a coluna `prediction`."""
    r = requests.post(
        api_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        timeout=30,
    )
    r.raise_for_status()
    records = r.json()
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records)


def format_prediction_message(store_id: int, df_pred: pd.DataFrame) -> str:
    """Monta o resumo executivo das próximas 6 semanas para a loja consultada."""
    # Colunas vindas de handler.py preservam maiúsculas originais ('Store', 'Date', 'prediction')
    col_date = "Date" if "Date" in df_pred.columns else "date"
    df_pred = df_pred.copy()
    df_pred["pred_val"] = pd.to_numeric(df_pred["prediction"], errors="coerce").fillna(0.0)
    df_pred["dt"] = pd.to_datetime(df_pred[col_date], errors="coerce")

    total = float(df_pred["pred_val"].sum())
    days_open = int(len(df_pred))
    avg_day = total / days_open if days_open else 0.0

    best = df_pred.loc[df_pred["pred_val"].idxmax()]
    worst = df_pred.loc[df_pred["pred_val"].idxmin()]
    best_dt = best["dt"].strftime("%d/%m/%Y") if pd.notna(best["dt"]) else "—"
    worst_dt = worst["dt"].strftime("%d/%m/%Y") if pd.notna(worst["dt"]) else "—"

    period_ini = df_pred["dt"].min().strftime("%d/%m/%Y") if df_pred["dt"].notna().any() else "—"
    period_fim = df_pred["dt"].max().strftime("%d/%m/%Y") if df_pred["dt"].notna().any() else "—"

    return (
        f"*Previsão Rossmann — Loja {store_id}*\n"
        f"Período: `{period_ini}` a `{period_fim}`\n\n"
        f"💰 *Total (6 semanas):* `{_fmt_eur(total)}`\n"
        f"📊 *Média diária:* `{_fmt_eur(avg_day)}`\n"
        f"🗓 *Dias abertos:* `{days_open}`\n"
        f"📈 *Melhor dia:* `{best_dt}` ({_fmt_eur(float(best['pred_val']))})\n"
        f"📉 *Pior dia:* `{worst_dt}` ({_fmt_eur(float(worst['pred_val']))})"
    )


def handle_text(token: str, api_url: str, repo: StoreRepository, chat_id: int, raw_text: str) -> None:
    """Processa comandos (/start, /help, /lojas) e consultas por número da loja."""
    text = raw_text.strip()
    lower = text.lower()

    if lower in ("/start", "/help", "ajuda", "oi", "olá", "ola"):
        send_message(
            token,
            chat_id,
            "*Bot Rossmann Store Sales* 🤖\n\n"
            "Envie o *número de uma loja* (ex.: `22`, `/42` ou `loja 100`) para receber a previsão "
            "de vendas das próximas *6 semanas* em Euros (€).\n\n"
            "Comandos:\n"
            "• `/start` ou `/help` — instruções\n"
            "• `/lojas` — mostra exemplos e total de lojas disponíveis",
        )
        return

    if lower in ("/lojas", "lojas"):
        sample = ", ".join(str(s) for s in repo.available_stores[:10])
        send_message(
            token,
            chat_id,
            f"Há *{len(repo.available_stores)} lojas* disponíveis no conjunto de teste.\n"
            f"Exemplos: `{sample}` ...\n\nEnvie qualquer número listado acima para consultar!",
        )
        return

    # Aceita "22", "/22", "loja 22", "store 22"
    match = re.search(r"\b(\d{1,4})\b", text)
    if not match:
        send_message(
            token,
            chat_id,
            "Não entendi o número da loja. Envie apenas o número (ex.: `22`) ou `/help`.",
        )
        return

    store_id = int(match.group(1))
    payload = repo.get_store_payload(store_id)
    if payload is None:
        send_message(
            token,
            chat_id,
            f"A loja *{store_id}* não está disponível para previsão (nem todas as 1.115 lojas constam no arquivo de teste). "
            f"Use `/lojas` para ver exemplos.",
        )
        return
    if payload == "CLOSED":
        send_message(token, chat_id, f"A loja *{store_id}* não possui dias abertos previstos nas próximas 6 semanas.")
        return

    try:
        df_pred = predict_store(api_url, payload)
        if df_pred.empty:
            send_message(token, chat_id, f"Sem previsões retornadas para a loja *{store_id}*.")
            return
        send_message(token, chat_id, format_prediction_message(store_id, df_pred))
    except Exception as exc:
        _log(f"Erro ao consultar API para loja {store_id}: {exc}")
        send_message(
            token,
            chat_id,
            "Ocorreu uma instabilidade momentânea ao consultar o modelo. Tente novamente em instantes.",
        )


def run_polling(token: str | None = None, api_url: str | None = None) -> None:
    """Loop infinito de long-polling (`getUpdates`) com tolerância a falhas e token ausente."""
    token = (token if token is not None else os.environ.get("TELEGRAM_TOKEN", "")).strip()
    api_url = (api_url or os.environ.get("ROSSMANN_API_URL", "http://127.0.0.1:5000/rossmann/predict")).strip()

    if not token:
        _log("TELEGRAM_TOKEN não definido. Aguardando configuração nas variáveis de ambiente (API Flask segue ativa).")
        while not token:
            time.sleep(30)
            token = os.environ.get("TELEGRAM_TOKEN", "").strip()

    _log(f"Inicializando base de lojas ({TEST_CSV})...")
    repo = StoreRepository()
    _log(f"Base carregada ({len(repo.available_stores)} lojas). Iniciando long-polling -> API: {api_url}")

    # Limpa eventual webhook legado para que getUpdates funcione sem conflito HTTP 409
    try:
        requests.post(f"{TELEGRAM_API_BASE.format(token=token)}/deleteWebhook", timeout=15)
    except Exception as exc:
        _log(f"Aviso ao limpar webhook legado: {exc}")

    offset: int | None = None
    backoff = 2
    while True:
        try:
            params: dict[str, int] = {"timeout": 30}
            if offset is not None:
                params["offset"] = offset
            r = requests.get(
                f"{TELEGRAM_API_BASE.format(token=token)}/getUpdates",
                params=params,
                timeout=40,
            )
            r.raise_for_status()
            data = r.json()
            backoff = 2

            for update in data.get("result", []):
                offset = update["update_id"] + 1
                msg = update.get("message") or update.get("edited_message")
                if not msg:
                    continue
                chat = msg.get("chat", {})
                chat_id = chat.get("id")
                text = msg.get("text")
                if chat_id is None:
                    continue
                if not text:
                    send_message(token, chat_id, "Por favor, envie o número da loja em texto (ex.: `22`).")
                    continue
                _log(f"Consulta recebida | chat={chat_id} | text={text!r}")
                handle_text(token, api_url, repo, chat_id, text)

        except requests.HTTPError as http_err:
            status = http_err.response.status_code if http_err.response is not None else "?"
            _log(f"Erro HTTP {status} no getUpdates. Tentando novamente em {backoff}s...")
            if status == 401:
                _log("TELEGRAM_TOKEN inválido! Verifique o token no @BotFather / Coolify.")
                time.sleep(60)
                continue
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)
        except Exception as exc:
            _log(f"Erro no polling: {exc}. Tentando novamente em {backoff}s...")
            time.sleep(backoff)
            backoff = min(backoff * 2, 60)


if __name__ == "__main__":
    run_polling()
