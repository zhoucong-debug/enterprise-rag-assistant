# -*- coding: utf-8 -*-
"""RAG 检索/生成评测脚本

用法（在项目根目录执行）::

    # ① 纯检索评测：对比 纯BM25 / 纯向量 / 混合检索 / 混合+重排 四种配置
    python -m app.evaluation.run_eval --configs bm25 vector hybrid hybrid_rerank --k 4

    # ② 检索 + 生成评测（需要配置 ANTHROPIC_API_KEY）
    python -m app.evaluation.run_eval --generate --k 4

    # ③ 额外用 RAGAS 计算标准指标（需 pip install ragas，并配置 LLM）
    python -m app.evaluation.run_eval --generate --ragas

    # ④ 只跑前 5 条快速验证
    python -m app.evaluation.run_eval --configs bm25 --limit 5

输出：
    results/eval_report.md   可直接贴进 README / 简历附件
    results/eval_report.json 结构化结果，便于二次分析

说明：
    - 检索指标（Hit@K / MRR / Context Precision）不调用大模型，可离线运行；
    - 纯 BM25 配置只依赖纯 Python 实现，即使没有下载嵌入模型也能跑；
    - 生成指标（关键词覆盖 / 忠实度 / 答案相关性）默认用启发式，--ragas 时追加标准指标。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 允许以 python app/evaluation/run_eval.py 直接运行
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from app.evaluation.metrics import (
    aggregate,
    compute_ragas,
    generation_metrics,
    retrieval_metrics,
    ragas_available,
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_DOCS_DIR = os.path.join(PROJECT_ROOT, "knowledge_data", "uploads")
DEFAULT_VS_DIR = os.path.join(PROJECT_ROOT, "knowledge_data", "vectorstore")
DEFAULT_DATASET = os.path.join(os.path.dirname(__file__), "dataset.jsonl")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "results")

RAG_SYSTEM_PROMPT_TEMPLATE = """你是 AI 知识库助手，基于以下知识库内容回答用户的问题。

## 行为准则
1. 始终基于提供的知识库内容回答，不要编造信息
2. 如果知识库中没有足够的信息，明确告诉用户你不知道
3. 用中文回答，保持简洁、准确

## 当前知识库内容
{context}

请回答用户的问题：{question}"""

_SUPPORTED_EXT = {".txt", ".md", ".pdf", ".csv"}


# ── 数据加载 ──

def load_dataset(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """加载 JSONL 评测集（每行一条 question / ground_truth / answer_keywords）。"""
    items: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items[:limit] if limit else items


def _split_text(text: str, chunk_size: int = 500, overlap: int = 80) -> List[str]:
    """简化版递归切分：按段落聚合，超长段落滑动窗口切分（与线上切分参数一致）。"""
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chunks: List[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = (current + "\n" + para).strip()
            continue
        if current:
            chunks.append(current)
        while len(para) > chunk_size:
            chunks.append(para[:chunk_size])
            para = para[chunk_size - overlap:]
        current = para
    if current:
        chunks.append(current)
    return chunks


class _Doc:
    """轻量文档对象，字段与 langchain Document 兼容。"""

    __slots__ = ("page_content", "metadata")

    def __init__(self, content: str, metadata: Dict[str, Any]) -> None:
        self.page_content = content
        self.metadata = metadata


def _simple_load(docs_dir: str, chunk_size: int = 500, overlap: int = 80) -> List[_Doc]:
    """不依赖 langchain 的兜底加载器（评测脚本离线可用）。"""
    docs: List[_Doc] = []
    for name in sorted(os.listdir(docs_dir)):
        path = os.path.join(docs_dir, name)
        if not os.path.isfile(path):
            continue
        ext = os.path.splitext(name)[1].lower()
        if ext not in _SUPPORTED_EXT:
            continue
        try:
            if ext == ".pdf":
                from pypdf import PdfReader

                meta = {"source": name, "type": "pdf"}
                for page_no, page in enumerate(PdfReader(path).pages):
                    texts = _split_text(page.extract_text() or "", chunk_size, overlap)
                    for chunk in texts:
                        docs.append(_Doc(chunk, {**meta, "page": page_no}))
            else:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read()
                meta = {"source": name, "type": ext.lstrip(".")}
                docs.extend(_Doc(chunk, dict(meta)) for chunk in _split_text(text, chunk_size, overlap))
        except Exception as exc:
            print(f"  [warn] 读取 {name} 失败：{exc}")
    return docs


def load_documents(docs_dir: str, chunk_size: int = 500, overlap: int = 80) -> Tuple[List[Any], str]:
    """优先用项目 DocumentLoader（与线上切分完全一致），失败则用兜底加载器。"""
    try:
        from app.knowledge_base.loader import DocumentLoader, SUPPORTED_EXTENSIONS

        loader = DocumentLoader()
        docs: List[Any] = []
        for name in sorted(os.listdir(docs_dir)):
            path = os.path.join(docs_dir, name)
            if os.path.isfile(path) and os.path.splitext(name)[1].lower() in SUPPORTED_EXTENSIONS:
                docs.extend(loader.load_and_split(path))
        if docs:
            return docs, "DocumentLoader(langchain)"
    except Exception as exc:
        print(f"  [warn] DocumentLoader 不可用（{exc}），改用离线兜底切分")
    return _simple_load(docs_dir, chunk_size, overlap), f"simple(chunk={chunk_size}/overlap={overlap})"


# ── 检索配置 ──

def build_retrievers(docs: Sequence[Any], configs: Sequence[str]) -> Tuple[Dict[str, Any], List[str]]:
    """构建可用检索器；返回 {配置名: 检索函数} 与不可用提示。"""
    from app.knowledge_base.bm25 import BM25Index

    bm25 = BM25Index()
    bm25.build(docs)

    retrievers: Dict[str, Any] = {}
    notes: List[str] = []

    def _bm25_search(query: str, k: int) -> List[Dict[str, Any]]:
        return [
            {"content": doc.page_content, "metadata": dict(doc.metadata)}
            for doc, _score in bm25.search(query, k=k)
        ]

    retrievers["bm25"] = _bm25_search

    need_vector = any(cfg in ("vector", "hybrid", "hybrid_rerank") for cfg in configs)
    hybrid = reranker = None
    if need_vector:
        try:
            from app.knowledge_base.vector_store import VectorStore
            from app.knowledge_base.hybrid import HybridRetriever
            from app.knowledge_base.rerank import Reranker

            vector_store = VectorStore(DEFAULT_VS_DIR)
            hybrid = HybridRetriever(vector_store, bm25_path=None)
            hybrid.bm25 = bm25  # 复用同一份离线切分文档，保证对比公平
            reranker = Reranker()

            def _vector_search(query: str, k: int) -> List[Dict[str, Any]]:
                return [
                    {"content": doc.page_content, "metadata": dict(doc.metadata), "score": float(score)}
                    for doc, score in vector_store.similarity_search(query, k=k)
                ]

            def _hybrid_search(query: str, k: int) -> List[Dict[str, Any]]:
                return hybrid.search(query, k=k)

            def _hybrid_rerank_search(query: str, k: int) -> List[Dict[str, Any]]:
                candidates = hybrid.search(query, k=max(20, k * 5))
                return reranker.rerank(query, candidates, top_k=k)

            retrievers["vector"] = _vector_search
            retrievers["hybrid"] = _hybrid_search
            retrievers["hybrid_rerank"] = _hybrid_rerank_search
        except Exception as exc:
            notes.append(f"向量检索不可用（{exc}），本次仅评测 BM25 配置")
            if hybrid is not None:
                retrievers["hybrid"] = lambda q, k: hybrid.search(q, k=k)

    ordered = [cfg for cfg in configs if cfg in retrievers]
    if not ordered:
        ordered = list(retrievers.keys())
    return retrievers, notes


# ── 生成 ──

def _load_env_file() -> None:
    """读取项目 .env（存在时），不覆盖已设置的环境变量。"""
    env_path = os.path.join(PROJECT_ROOT, ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


def make_generator() -> Optional[Any]:
    """创建 Claude 生成函数；未配置 API Key 或缺少依赖时返回 None。"""
    _load_env_file()
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key or api_key.startswith("sk-ant-xxxx"):
        return None
    try:
        import anthropic
    except ImportError:
        return None

    client = anthropic.Anthropic(api_key=api_key)
    model = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")

    def _generate(question: str, contexts: Sequence[str]) -> str:
        context_text = "\n\n".join(
            f"[文档 {i}]\n{text.strip()}" for i, text in enumerate(contexts, 1)
        )
        message = client.messages.create(
            model=model,
            max_tokens=512,
            system=RAG_SYSTEM_PROMPT_TEMPLATE.format(context=context_text, question=question),
            messages=[{"role": "user", "content": question}],
        )
        for block in message.content:
            if hasattr(block, "text"):
                return block.text
        return ""

    return _generate


# ── 报告 ──

def _fmt_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    line = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join([line, sep] + body)


def write_report(
    out_dir: str,
    meta: Dict[str, Any],
    retrieval_results: Dict[str, Dict[str, float]],
    generation_results: Optional[Dict[str, float]],
    ragas_results: Optional[Dict[str, float]],
    per_question: List[Dict[str, Any]],
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    report = {
        "meta": meta,
        "retrieval": retrieval_results,
        "generation": generation_results,
        "ragas": ragas_results,
        "per_question": per_question,
    }
    json_path = os.path.join(out_dir, "eval_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = [
        "# RAG 检索与生成评测报告",
        "",
        f"- 评测时间：{meta['timestamp']}",
        f"- 评测集：{meta['dataset_size']} 条问题（{meta['source']}）",
        f"- 知识库：{meta['doc_count']} 个文档块（加载方式：{meta['loader']}）",
        f"- Top-K：{meta['k']}",
        f"- 召回候选数：{meta.get('recall_k', '-')}",
        "",
        "## 检索指标（无需大模型，可离线复现）",
        "",
    ]
    headers = ["检索配置", "Hit@K", "MRR", "Context Precision@K"]
    table_rows = []
    for cfg, metrics in retrieval_results.items():
        table_rows.append([
            cfg,
            f"{metrics.get('hit@k', 0):.4f}",
            f"{metrics.get('mrr', 0):.4f}",
            f"{metrics.get('context_precision', 0):.4f}",
        ])
    lines.append(_fmt_table(headers, table_rows))

    if generation_results:
        lines += ["", "## 生成指标（启发式，本地可算）", ""]
        lines.append(_fmt_table(
            ["指标", "数值"],
            [[name, f"{value:.4f}"] for name, value in generation_results.items()],
        ))

    if ragas_results:
        lines += ["", "## RAGAS 标准指标", ""]
        lines.append(_fmt_table(
            ["指标", "数值"],
            [[name, f"{value:.4f}"] for name, value in ragas_results.items()],
        ))

    md_path = os.path.join(out_dir, "eval_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return md_path


# ── 主流程 ──

def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 检索/生成评测")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="评测集 JSONL 路径")
    parser.add_argument("--docs-dir", default=DEFAULT_DOCS_DIR, help="知识库文档目录")
    parser.add_argument("--configs", default="bm25,vector,hybrid,hybrid_rerank",
                        help="要对比的检索配置，逗号分隔")
    parser.add_argument("--k", type=int, default=4, help="Top-K")
    parser.add_argument("--limit", type=int, default=None, help="只评测前 N 条")
    parser.add_argument("--chunk-size", type=int, default=500, help="离线兜底切分的块大小（与线上默认 500 一致）")
    parser.add_argument("--chunk-overlap", type=int, default=80, help="离线兜底切分的重叠长度")
    parser.add_argument("--generate", action="store_true", help="调用 LLM 生成回答并评测生成质量")
    parser.add_argument("--ragas", action="store_true", help="追加 RAGAS 标准指标（需安装 ragas）")
    parser.add_argument("--output-dir", default=DEFAULT_OUT_DIR, help="报告输出目录")
    args = parser.parse_args()

    configs = [cfg.strip() for cfg in args.configs.split(",") if cfg.strip()]
    print(f"→ 加载评测集：{args.dataset}")
    dataset = load_dataset(args.dataset, limit=args.limit)
    print(f"  共 {len(dataset)} 条问题")

    print(f"→ 加载知识库：{args.docs_dir}")
    docs, loader_name = load_documents(args.docs_dir, args.chunk_size, args.chunk_overlap)
    print(f"  共 {len(docs)} 个文档块（{loader_name}）")

    print("→ 构建检索器")
    retrievers, notes = build_retrievers(docs, configs)
    for note in notes:
        print(f"  [note] {note}")
    print(f"  可用配置：{', '.join(retrievers.keys())}")

    retrieval_agg: Dict[str, Dict[str, float]] = {}
    per_question: List[Dict[str, Any]] = []
    for cfg, retrieve in retrievers.items():
        rows = []
        for item in dataset:
            hits = retrieve(item["question"], args.k)
            metrics = retrieval_metrics(hits, item.get("answer_keywords", []), args.k)
            rows.append(metrics)
            per_question.append({
                "config": cfg,
                "id": item.get("id"),
                "question": item["question"],
                **metrics,
            })
        retrieval_agg[cfg] = aggregate(rows)
        print(f"  [{cfg}] " + " ".join(f"{key}={value:.3f}" for key, value in retrieval_agg[cfg].items()))

    # 生成评测：只对主配置（列表最后一项）生成回答
    generation_agg: Optional[Dict[str, float]] = None
    ragas_agg: Optional[Dict[str, float]] = None
    main_config = list(retrievers.keys())[-1]
    if args.generate:
        print(f"→ 生成评测（配置：{main_config}）")
        generate = make_generator()
        if generate is None:
            print("  [warn] 未配置 ANTHROPIC_API_KEY 或未安装 anthropic，跳过生成评测")
        else:
            rows = []
            ragas_samples = []
            for item in dataset:
                hits = retrievers[main_config](item["question"], args.k)
                contexts = [hit.get("content", "") for hit in hits]
                answer = generate(item["question"], contexts)
                metrics = generation_metrics(
                    item["question"], answer, item.get("answer_keywords", []), contexts)
                rows.append(metrics)
                per_question.append({
                    "config": main_config,
                    "id": item.get("id"),
                    "question": item["question"],
                    "answer": answer,
                    **{f"gen_{key}": value for key, value in metrics.items()},
                })
                ragas_samples.append({
                    "question": item["question"],
                    "answer": answer,
                    "contexts": contexts,
                    "ground_truth": item.get("ground_truth", ""),
                })
                print(f"  [{item.get('id')}] {item['question'][:20]}… done")
            generation_agg = aggregate(rows)
            print("  生成指标：" + " ".join(f"{k}={v:.3f}" for k, v in generation_agg.items()))
            if args.ragas:
                if not ragas_available():
                    print("  [warn] 未安装 ragas，跳过标准指标（pip install ragas）")
                else:
                    ragas_agg = compute_ragas(ragas_samples)
                    print("  RAGAS：" + (str(ragas_agg) if ragas_agg else "计算失败（检查 LLM 配置）"))

    meta = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_size": len(dataset),
        "source": os.path.basename(args.dataset),
        "doc_count": len(docs),
        "loader": loader_name,
        "k": args.k,
        "recall_k": 20,
        "configs": list(retrievers.keys()),
        "main_config": main_config,
    }
    md_path = write_report(args.output_dir, meta, retrieval_agg, generation_agg, ragas_agg, per_question)
    print(f"\n✓ 报告已生成：{md_path}")
    print(f"✓ 结构化结果：{os.path.join(args.output_dir, 'eval_report.json')}")


if __name__ == "__main__":
    main()
