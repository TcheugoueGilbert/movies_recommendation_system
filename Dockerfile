FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Runtime dependencies only (no pytest/matplotlib in the image)
COPY requirements.txt .
RUN grep -viE "^(pytest|matplotlib)" requirements.txt > requirements.runtime.txt \
    && pip install -r requirements.runtime.txt

COPY pyproject.toml README.md config.yaml ./
COPY src ./src
COPY app ./app
COPY data ./data
COPY .streamlit ./.streamlit
RUN pip install --no-deps -e . && python -c "import nltk" \
    && movierec train        # bake the model into the image

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
