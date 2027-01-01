# -*- coding: utf-8 -*-
"""RAG 评测指标

分两类：

1. 检索指标（无需调用大模型，可离线运行）
   - Hit@K：Top-K 中是否召回相关文档块
   - MRR：第一个相关文档块排名的倒数
   - Context Precision@K：Top-K 中相关文档块的占比（衡量上下文信噪比）

2. 生成指标（需要生成回答；启发式指标本地可算，RAGAS 指标需 LLM）
   - Keyword Recall：回答覆盖参考答案要点的比例
   - Faithfulness（启发式）：回答句子中的词元能在检索上下文中找到支撑的比例，衡量幻觉
   - Answer Relevancy（启发式）：回答对问题关键词的覆盖程度

如果安装了 ``ragas`` 且配置了 LLM，可用 :func:`compute_ragas` 得到业界标准指标
（faithfulness / answer_relevancy / context_precision），与启发式指标相互印证。
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

from app.knowledge_base.bm25 import tokenize

# 句子切分：中英文句末标点
_SENT_RE = re.compile(r"[。！？!?；;\n]+")


# ── 基础工具 ──

def is_relevant(text: str, keywords: Sequence[str], min_hits: int = 1) -> bool:
    """判断文档块/回答是否与参考答案要点相关（默认命中任一关键词即相关）。"""
    if not text or not keywords:
        return False
    hits = sum(1 for kw in keywords if kw and kw in text)
    return hits >= max(1, min(min_hits, len(keywords)))


def keyword_recall(text: str, keywords: Sequence[str]) -> float:
    """回答覆盖了多少比例的参考答案关键词（0~1）。"""
    if not keywords:
        return 0.0
    hit = sum(1 for kw in keywords if kw and kw in (text or ""))
    return hit / len(keywords)


def _content_tokens(text: str) -> set:
    """取有区分度的词元集合（去掉单字，保留 bigram/英文词）。"""
    return {tok for tok in tokenize(text or "") if len(tok) >= 2}


# ── 检索指标 ──

def retrieval_metrics(
    hits: Sequence[Dict[str, Any]],
    keywords: Sequence[str],
    k: int,
) -> Dict[str, float]:
    """计算单条问题的检索指标。

    Args:
        hits: 检索结果，每项需包含 ``content`` 字段
        keywords: 参考答案关键词
        k: 评估的 Top-K
    """
    contents = [hit.get("content", "") for hit in hits[:k]]
    relevant_flags = [is_relevant(text, keywords) for text in contents]

    hit_at_k = 1.0 if any(relevant_flags) else 0.0

    mrr = 0.0
    for rank, flag in enumerate(relevant_flags, 1):
        if flag:
            mrr = 1.0 / rank
            break

    precision = (sum(relevant_flags) / len(relevant_flags)) if relevant_flags else 0.0
    return {
        "hit@k": hit_at_k,
        "mrr": round(mrr, 4),
        "context_precision": round(precision, 4),
    }


# ── 生成指标（启发式） ──

def faithfulness_heuristic(answer: str, contexts: Sequence[str]) -> float:
    """启发式忠实度：回答中被检索上下文支撑的句子占比。

    做法：把回答按句切分，句子内 2-gram/英文词元若 ≥60% 出现在上下文中，视为有依据。
    虽不如 LLM 判定精确，但无需额外调用、可离线快速回归。
    """
    sentences = [s.strip() for s in _SENT_RE.split(answer or "") if s.strip()]
    if not sentences:
        return 0.0
    context_tokens = set()
    for ctx in contexts:
        context_tokens |= _content_tokens(ctx)

    supported = 0
    for sentence in sentences:
        tokens = _content_tokens(sentence)
        if not tokens:
            continue
        covered = len(tokens & context_tokens) / len(tokens)
        if covered >= 0.6:
            supported += 1
    return round(supported / len(sentences), 4)


def answer_relevancy_heuristic(question: str, answer: str) -> float:
    """启发式答案相关性：问题中的关键词元被回答覆盖的比例。"""
    question_tokens = _content_tokens(question)
    if not question_tokens:
        return 0.0
    answer_tokens = _content_tokens(answer)
    return round(len(question_tokens & answer_tokens) / len(question_tokens), 4)


def generation_metrics(
    question: str,
    answer: str,
    keywords: Sequence[str],
    contexts: Sequence[str],
) -> Dict[str, float]:
    """单条问题的生成质量指标。"""
    return {
        "keyword_recall": round(keyword_recall(answer, keywords), 4),
        "faithfulness": faithfulness_heuristic(answer, contexts),
        "answer_relevancy": answer_relevancy_heuristic(question, answer),
    }


# ── 汇总 ──

def aggregate(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    """对多条结果求平均。"""
    if not rows:
        return {}
    keys = set()
    for row in rows:
        keys.update(row.keys())
    result = {}
    for key in sorted(keys):
        values = [row[key] for row in rows if key in row]
        result[key] = round(sum(values) / len(values), 4) if values else 0.0
    return result


# ── RAGAS 适配 ──

def ragas_available() -> bool:
    try:
        import ragas  # noqa: F401
        return True
    except ImportError:
        return False


def compute_ragas(
    samples: Sequence[Dict[str, Any]],
    metrics_names: Sequence[str] = ("faithfulness", "answer_relevancy", "context_precision"),
) -> Optional[Dict[str, float]]:
    """用 RAGAS 计算标准 RAG 指标（需安装 ragas 并配置 LLM）。

    Args:
        samples: 每项包含 question / answer / contexts / ground_truth

    Returns:
        指标字典；ragas 不可用或计算失败时返回 None
    """
    if not ragas_available() or not samples:
        return None
    try:
        from datasets import Dataset
        from ragas import evaluate
        import ragas.metrics as ragas_metrics

        selected = []
        for name in metrics_names:
            metric = getattr(ragas_metrics, name, None)
            if metric is not None:
                selected.append(metric)
        if not selected:
            return None

        dataset = Dataset.from_list([
            {
                "question": item["question"],
                "answer": item["answer"],
                "contexts": item["contexts"],
                "ground_truth": item.get("ground_truth", ""),
            }
            for item in samples
        ])
        result = evaluate(dataset, metrics=selected)
        return {key: round(float(value), 4) for key, value in dict(result).items()
                if isinstance(value, (int, float))}
    except Exception:  # 依赖缺失/LLM 未配置/版本差异等
        return None
