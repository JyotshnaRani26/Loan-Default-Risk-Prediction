
FROM python:3.13.9-slim AS runtime

LABEL description="Loan Default Risk Prediction System"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && \
    apt-get install -y --no-install-recommends libgomp1 && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-dev.txt ./

RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements.txt

COPY app/ ./app/
COPY api/ ./api/
COPY Data/processed/portfolio_results.csv ./Data/processed/portfolio_results.csv
COPY monitoring/__init__.py ./monitoring/
COPY monitoring/drift_detector.py ./monitoring/
COPY monitoring/prediction_monitor.py ./monitoring/

EXPOSE 8000 8501

FROM runtime AS testing

RUN python -m pip install -r requirements-dev.txt

COPY tests/ ./tests/

CMD ["python", "-m", "pytest", "tests/", "-v"]

FROM runtime AS production

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

