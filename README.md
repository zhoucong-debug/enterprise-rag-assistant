# 企业知识库助手

把内部制度文档切分并建立索引，支持带来源的多轮问答。FastAPI 提供文档管理和 SSE 流式响应。检索时使用 RRF 合并 BM25 与 FAISS 的候选结果，再由 Cross-Encoder 重排。重排模型不可用时使用融合排序。

## 先试离线检索

使用 Python 3.11 或 3.12 在仓库根目录运行，无需 API 密钥或模型下载。

```bash
python3 -B tests/test_offline.py
python3 -B -m app.evaluation.run_eval --configs bm25 --k 4 --output-dir results
```

[评测集](app/evaluation/dataset.jsonl)包含 20 道问题，分别对应 [20 条虚构制度](knowledge_data/uploads)。例如“出差回来多久交票据？”对应“出差结束后10个工作日内提交票据”。

本地使用内置文本切分器得到 20 个文档块。按答案关键词判定相关性，BM25 的 Hit@4 和 MRR 均为 1.000，Context Precision@4 为 0.2792。这组小样本用于检查检索流程，无法衡量真实企业文档上的问答准确率。

## 运行 Web 服务

```bash
cp .env.example .env
# 在 .env 中填写自己的 ANTHROPIC_API_KEY
docker compose up --build
```

访问 http://127.0.0.1:8000 。默认离线加载本地模型。首次下载模型时将 .env 中 HF_HUB_OFFLINE 和 TRANSFORMERS_OFFLINE 设为 0。仅使用有权发送给外部模型的文档，在线问答可能产生费用。服务用于本地演示，请勿直接暴露在公网。
