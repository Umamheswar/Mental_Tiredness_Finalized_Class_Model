FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Needs models/model.pkl + input_schema.json + model_info.json from `dvc repro` BEFORE docker build
COPY app.py .
COPY models/model.pkl models/model.pkl
COPY models/input_schema.json models/input_schema.json
COPY models/model_info.json models/model_info.json

EXPOSE 8501

HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
