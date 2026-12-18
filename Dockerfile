FROM python:3.12-slim
WORKDIR /app
RUN useradd --create-home appuser
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir . && mkdir /data && chown appuser /data
USER appuser
ENV DB_PATH=/data/legal_rag.sqlite USERS_FILE=/run/secrets/users.json
EXPOSE 8000
CMD ["uvicorn", "legal_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
