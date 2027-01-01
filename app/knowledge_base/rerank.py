# -*- coding: utf-8 -*-
"""Cross-Encoder 重排（Rerank）

为什么召回之后还要重排
----------------------
向量/BM25 都属于「双塔」或「词袋」召回：查询与文档分别编码、只做粗粒度打分，
Top-N 里常混有语义相近但答非所问的片段。
Cross-Encoder 把 (query, passage) 拼接后一起过模型，能捕捉细粒度交互，排序质量显著更高，
但无法预建索引、计算成本高，因此工程上标准做法是「召回 20~50 条 → 精排取 Top-K」。

模型与降级
----------
默认 ``BAAI/bge-reranker-base``（中英双语，约 0.3B 参数以内）。
模型不可用（离线环境未预下载 / 依赖缺失 / 显存不足）时自动降级：
保持召回顺序，``rerank_score`` 置为 None，服务不中断。
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger("chatbot.kb.rerank")

DEFAULT_RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")


class Reranker:
    """基于 sentence-transformers CrossEncoder 的精排器（惰性加载）。"""

    def __init__(
        self,
        model_name: Optional[str] = None,
        enabled: Optional[bool] = None,
        batch_size: int = 16,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name or DEFAULT_RERANK_MODEL
        self.batch_size = batch_size
        self.max_length = max_length
        if enabled is None:
            enabled = os.getenv("RERANK_ENABLED", "1") not in ("0", "false", "False")
        self.enabled = enabled
        self._model: Any = None
        self._failed: bool = False

    # ── 惰性加载 ──

    def _lazy_load(self) -> None:
        if not self.enabled or self._model is not None or self._failed:
            return
        try:
            from sentence_transformers import CrossEncoder  # 延迟导入，避免影响启动速度

            logger.info(f"加载重排模型: {self.model_name}")
            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
            logger.info("重排模型加载完成")
        except Exception as exc:  # 模型缺失/网络/显存等问题统一降级
            self._failed = True
            logger.warning(f"重排模型不可用，已降级为按召回顺序返回：{exc}")

    # ── 精排 ──

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """对候选列表精排并返回 Top-K。

        每个候选项会补充 ``rerank_score`` 字段；模型不可用时该字段为 None。
        """
        if not candidates:
            return []

        self._lazy_load()
        if self._model is None:
            for item in candidates:
                item.setdefault("rerank_score", None)
            return candidates if top_k is None else candidates[:top_k]

        pairs = [(query, item.get("content", "")) for item in candidates]
        try:
            scores = self._model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        except Exception as exc:
            logger.warning(f"重排推理失败，已降级为按召回顺序返回：{exc}")
            for item in candidates:
                item.setdefault("rerank_score", None)
            return candidates if top_k is None else candidates[:top_k]

        for item, score in zip(candidates, scores):
            item["rerank_score"] = float(round(float(score), 4))

        ranked = sorted(candidates, key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        return ranked if top_k is None else ranked[:top_k]

    # ── 状态 ──

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def is_available(self) -> bool:
        """是否具备精排能力（未禁用且加载未失败）。"""
        return self.enabled and not self._failed

    @property
    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "model": self.model_name,
            "loaded": self.is_loaded,
            "failed": self._failed,
        }
