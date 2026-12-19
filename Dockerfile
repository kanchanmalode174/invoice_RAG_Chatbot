FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DEFAULT_TIMEOUT=300

COPY requirements.txt .

RUN pip install --no-cache-dir --retries 10 -r requirements.txt

COPY . .

EXPOSE 5000

CMD ["python", "app.py"]