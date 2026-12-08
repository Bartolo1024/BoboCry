FROM python:3.12-slim
WORKDIR /workspace
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-app.txt ./
RUN pip install --no-cache-dir torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt -r requirements-app.txt
COPY pyproject.toml README.md ./
COPY src ./src
COPY app ./app
COPY configs ./configs
RUN pip install --no-deps -e . && useradd --create-home researcher && chown -R researcher:researcher /workspace
USER researcher
EXPOSE 8000
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8000","--ws-max-size","262144","--ws-max-queue","8"]
