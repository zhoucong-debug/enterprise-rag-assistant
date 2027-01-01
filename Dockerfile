# syntax=docker/dockerfile:1
# ─────────────────────────────────────────────────────────────
# 企业级 RAG 知识库助手（FastAPI + 混合检索 + 精排）
# 构建：docker build -t chatbot-rag .
# 运行：docker run -p 127.0.0.1:8000:8000 --env-file .env -v ./knowledge_data:/app/knowledge_data chatbot-rag
# ─────────────────────────────────────────────────────────────
FROM python:3.11-slim

# 时区与基础环境
ENV TZ=Asia/Shanghai \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

WORKDIR /app

# 系统依赖：faiss/torch 运行时所需的 libgomp 等
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# 先装依赖，利用 Docker 层缓存
COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -c constraints.txt -r requirements.txt

# 复制项目代码
COPY app ./app
COPY templates ./templates
COPY static ./static
COPY knowledge_data ./knowledge_data

# 非 root 运行
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/status || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
