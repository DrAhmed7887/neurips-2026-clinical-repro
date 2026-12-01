# Copyright 2026 Ahmed Zayed
# SPDX-License-Identifier: Apache-2.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=7860

WORKDIR /app

COPY requirements.txt /app/environments/ecg_stepenv/requirements.txt
RUN pip install --no-cache-dir -r /app/environments/ecg_stepenv/requirements.txt

COPY . /app/environments/ecg_stepenv/
RUN touch /app/environments/__init__.py

EXPOSE 7860

CMD ["sh", "-c", "uvicorn environments.ecg_stepenv.server:app --host 0.0.0.0 --port ${PORT:-7860}"]
