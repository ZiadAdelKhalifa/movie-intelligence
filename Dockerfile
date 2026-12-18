FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user

RUN useradd -m -u 1000 user
USER user
WORKDIR /app

COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --user --upgrade pip \
    && pip install --no-cache-dir --user -r requirements.txt

ENV PATH="/home/user/.local/bin:${PATH}"

COPY --chown=user:user app.py pyproject.toml ./
COPY --chown=user:user movie_intelligence ./movie_intelligence

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
