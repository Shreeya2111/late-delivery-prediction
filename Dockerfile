# image for the API only: no raw data, no torch, no notebooks
FROM python:3.13-slim
WORKDIR /app

# requirements first, so this layer is reused when only the code changes
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY api/ api/
COPY models/lr.joblib models/model_info.json models/
COPY models/snapshot/ models/snapshot/

# do not run as root, but the app still has to write the prediction log
RUN useradd --create-home app && mkdir logs && chown app logs
USER app

EXPOSE 8000
CMD ["uvicorn", "app:app", "--app-dir", "api", "--host", "0.0.0.0", "--port", "8000"]
