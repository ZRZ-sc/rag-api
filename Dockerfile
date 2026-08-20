# syntax=docker/dockerfile:1
# RAG API 运行镜像
# 说明：
#  - 基础镜像用 python:3.11-slim。torch / faiss-cpu / sentence-transformers 在 3.11 上
#    wheel 最全最稳；3.13 仍有缺口会导致源码编译失败。应用代码无 3.13 专属语法，可无缝下移。
#  - 模型文件（bge-small / bge-reranker，约 1GB+）不进镜像，运行时通过 volume 挂载，
#    镜像保持轻量、模型可热替换。要完全自包含可改为 COPY models /app/models 并去掉挂载。
FROM python:3.11-slim

# torch / faiss 等依赖 OpenMP 运行时；PDF 解析等无需额外系统库
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_ENDPOINT=https://hf-mirror.com \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

WORKDIR /app

# 先装依赖，利用 Docker 层缓存（改代码不会触发重装）
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# 再放源码（运行时只需 app + 引擎；模型与上传目录走挂载）
COPY app.py rag_engine.py ./

EXPOSE 8000

# 轻量健康检查：命中根路由即视为存活（无需 curl，slim 镜像默认无 curl）
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=5 \
    CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://localhost:8000/'); sys.exit(0)" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
