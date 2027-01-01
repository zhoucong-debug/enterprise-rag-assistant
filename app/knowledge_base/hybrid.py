# -*- coding: utf-8 -*-
"""混合检索（Hybrid Retrieval）：BM25 稀疏检索 + 向量语义检索，RRF 融合。

为什么需要混合检索
------------------
- 纯向量检索在「精确匹配」上偏弱：型号、编号、产品名、章节标题等词面强相关的查询
  容易被语义近似但无关的片段挤掉；
- 纯 BM25 在「语义改写」上偏弱：同义表达、口语化提问命中率低；
- 两者用 RRF（Reciprocal Rank Fusion，倒数排名融合）合并，无需调权重即可稳定优于单路检索。
  公式：score(d) = Σ_i w_i / (k + rank_i(d))，k 默认 60（工业界常用取值）。

融合后通常再经过 rerank（Cross-Encoder 精排），形成「召回 → 融合 → 精排」的标准三段式链路。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.knowledge_base.bm25 import BM25Index

logger = logging.getLogger("chatbot.kb.hybrid")


def _doc_key(doc: Any) -> Tuple[str, Any, str]:
    """文档块去重/融合用的稳定键：来源 + 页码 + 内容前缀。"""
    metadata = getattr(doc, "metadata", {}) or {}
    content = getattr(doc, "page_content", "") or ""
    return (
        str(metadata.get("source", "")),
        metadata.get("page"),
        content[:120],
    )


class HybridRetriever:
    """BM25 + 向量检索的 RRF 融合检索器。

    Args:
        vector_store: VectorStore 实例，需提供 ``similarity_search(query, k)``
        bm25_path: BM25 索引持久化路径（None 表示不落盘）
        rrf_k: RRF 平滑常数，经验值 60
        vector_weight / bm25_weight: 两路检索在融合时的权重
    """

    def __init__(
        self,
        vector_store: Any,
        bm25_path: Optional[str] = None,
        rrf_k: int = 60,
        vector_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.vector_store = vector_store
        self.bm25_path = bm25_path
        self.rrf_k = rrf_k
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.bm25 = BM25Index()

        if bm25_path:
            loaded = self.bm25.load(bm25_path)
            if loaded:
                logger.info(f"已加载 BM25 索引，共 {loaded} 个文档块")

    # ── 索引维护 ──

    def rebuild(self, documents: Optional[Sequence[Any]] = None) -> int:
        """重建 BM25 索引（文档缺省时从向量库中取全量文档块）。"""
        if documents is None:
            documents = self.vector_store.get_all_documents()
        count = self.bm25.build(documents)
        if self.bm25_path:
            self.bm25.save(self.bm25_path)
        logger.info(f"BM25 索引重建完成：{count} 个文档块，词表 {self.bm25.vocabulary_size}")
        return count

    # ── 检索 ──

    def search(
        self,
        query: str,
        k: int = 4,
        fetch_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """执行混合检索，返回融合后的候选列表（按 RRF 分数降序）。

        返回项字段：
            content / metadata：文档块内容与元数据
            vector_score：向量相似度（越高越相关，可能为 None）
            bm25_score：BM25 分数（越高越相关，可能为 None）
            rrf_score：融合分数
            matched_by：命中来源，如 ["vector", "bm25"]
        """
        if not query or not query.strip():
            return []

        fetch = fetch_k or max(20, k * 5)
        candidates: Dict[Tuple, Dict[str, Any]] = {}

        # ① 向量检索
        try:
            vector_hits = self.vector_store.similarity_search(query, k=fetch)
        except Exception as exc:  # 嵌入模型缺失/加载失败时降级为纯 BM25
            logger.warning(f"向量检索不可用，降级为纯 BM25：{exc}")
            vector_hits = []

        for rank, (doc, score) in enumerate(vector_hits, 1):
            key = _doc_key(doc)
            item = candidates.setdefault(key, {
                "content": getattr(doc, "page_content", ""),
                "metadata": dict(getattr(doc, "metadata", {}) or {}),
                "vector_score": None,
                "bm25_score": None,
                "rrf_score": 0.0,
                "matched_by": [],
            })
            item["vector_score"] = float(round(float(score), 4))
            item["rrf_score"] += self.vector_weight / (self.rrf_k + rank)
            item["matched_by"].append("vector")

        # ② BM25 检索
        bm25_hits = self.bm25.search(query, k=fetch)
        for rank, (doc, score) in enumerate(bm25_hits, 1):
            key = _doc_key(doc)
            item = candidates.setdefault(key, {
                "content": getattr(doc, "page_content", ""),
                "metadata": dict(getattr(doc, "metadata", {}) or {}),
                "vector_score": None,
                "bm25_score": None,
                "rrf_score": 0.0,
                "matched_by": [],
            })
            item["bm25_score"] = float(round(float(score), 4))
            item["rrf_score"] += self.bm25_weight / (self.rrf_k + rank)
            item["matched_by"].append("bm25")

        ranked = sorted(candidates.values(), key=lambda x: x["rrf_score"], reverse=True)
        for item in ranked:
            item["rrf_score"] = float(round(item["rrf_score"], 6))
        return ranked[: max(1, k)]

    # ── 状态 ──

    @property
    def status(self) -> Dict[str, Any]:
        return {
            "bm25_ready": self.bm25.is_ready,
            "bm25_docs": self.bm25.doc_count,
            "bm25_vocabulary": self.bm25.vocabulary_size,
            "rrf_k": self.rrf_k,
            "vector_weight": self.vector_weight,
            "bm25_weight": self.bm25_weight,
        }
