FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=5000

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY webapp/ ./webapp/
COPY rossmann-telegram-bot/ ./rossmann-telegram-bot/
COPY start_service.py .

EXPOSE 5000

CMD ["python", "start_service.py"]
