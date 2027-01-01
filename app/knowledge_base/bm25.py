# -*- coding: utf-8 -*-
"""BM25 稀疏检索（纯 Python 实现，零第三方依赖）

与向量检索互补：
- BM25 擅长精确命中关键词（型号、编号、专有名词、游戏/产品名等）；
- 向量检索擅长语义近似（同义改写、口语化提问）；
- 两者结果通过 RRF（倒数排名融合）合并，再交给 rerank 精排。

中文分词策略
------------
不引入 jieba 等分词库，采用「英文/数字按词切分 + 中文按单字与相邻二元组(bigram)展开」。
Bigram 能覆盖绝大多数中文检索场景：例如「差旅报销」会展开为 王、者、峡、谷、差旅、旅报、报销，
查询「报销流程」时可命中「差旅报销」中的「报销」，兼顾召回与精度。

持久化
------
索引以 JSON 保存（documents + 统计量），加载后重建倒排表，避免 pickle 反序列化风险。
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

# 英文/数字单词 或 连续中文片段
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")

# 中文停用字（高频且几乎无区分度，去掉可减少噪声）
_ZH_STOP = set("的了是在和与及或就都而及其这那有为以于之")


def tokenize(text: str) -> List[str]:
    """把文本切分为 BM25 检索用的词元列表。

    - 英文/数字：整体作为一个词元（小写化）
    - 中文：单字 + 相邻二元组，过滤停用字
    """
    tokens: List[str] = []
    for match in _TOKEN_RE.finditer(text or ""):
        chunk = match.group(0)
        if chunk[0].isascii():  # 英文 / 数字
            tokens.append(chunk.lower())
            continue
        chars = [c for c in chunk if c not in _ZH_STOP]
        tokens.extend(chars)
        tokens.extend(chars[i] + chars[i + 1] for i in range(len(chars) - 1))
    return tokens


class BM25Index:
    """内存版 BM25 倒排索引。

    用法::

        index = BM25Index()
        index.build([doc1, doc2])
        hits = index.search("查询词", k=10)   # -> [(doc, score), ...]
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.documents: List[Any] = []
        self._doc_lens: List[int] = []
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._idf: Dict[str, float] = {}
        self._avgdl: float = 0.0
        self._built: bool = False

    # ── 构建 ──

    def build(self, documents: Sequence[Any]) -> int:
        """用文档列表重建索引，返回文档块数量。

        文档对象只需具备 ``page_content`` 属性（与 langchain Document 兼容）。
        """
        self.documents = list(documents)
        self._doc_lens = []
        self._postings = defaultdict(list)
        self._idf = {}
        df: Counter = Counter()

        for idx, doc in enumerate(self.documents):
            tokens = tokenize(getattr(doc, "page_content", "") or "")
            tf = Counter(tokens)
            self._doc_lens.append(max(1, len(tokens)))
            for term, freq in tf.items():
                self._postings[term].append((idx, freq))
                df[term] += 1

        n_docs = len(self.documents)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 0.0
        # 标准 BM25 IDF（加 1 保证非负）
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self._built = n_docs > 0
        return n_docs

    # ── 查询 ──

    def search(self, query: str, k: int = 10) -> List[Tuple[Any, float]]:
        """返回与 query 最相关的 k 个文档块及 BM25 分数（从高到低）。"""
        if not self._built or not query:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores: Dict[int, float] = defaultdict(float)
        avgdl = self._avgdl or 1.0
        for term in query_tokens:
            idf = self._idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self._postings[term]:
                dl = self._doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / avgdl)
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0) / denom)

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[: max(1, k)]
        return [(self.documents[idx], score) for idx, score in ranked]

    # ── 持久化 ──

    def save(self, path: str) -> None:
        """把文档与统计信息写入 JSON（加载时重建倒排表）。"""
        payload = {
            "version": 1,
            "k1": self.k1,
            "b": self.b,
            "documents": [
                {
                    "content": getattr(doc, "page_content", ""),
                    "metadata": _safe_metadata(getattr(doc, "metadata", {})),
                }
                for doc in self.documents
            ],
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    def load(self, path: str) -> int:
        """从 JSON 恢复索引，返回文档块数量；文件不存在或损坏时返回 0。"""
        if not os.path.exists(path):
            return 0
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
        except (OSError, json.JSONDecodeError):
            return 0

        docs = [
            _SimpleDocument(item.get("content", ""), item.get("metadata", {}))
            for item in payload.get("documents", [])
        ]
        self.k1 = float(payload.get("k1", self.k1))
        self.b = float(payload.get("b", self.b))
        return self.build(docs)

    @property
    def is_ready(self) -> bool:
        return self._built and len(self.documents) > 0

    @property
    def doc_count(self) -> int:
        return len(self.documents)

    @property
    def vocabulary_size(self) -> int:
        return len(self._idf)


def _safe_metadata(metadata: Any) -> Dict[str, Any]:
    """只保留可 JSON 序列化的元数据字段。"""
    if not isinstance(metadata, dict):
        return {}
    result: Dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            result[key] = value
    return result


class _SimpleDocument:
    """轻量文档对象：从 JSON 还原时使用，接口与 langchain Document 对齐。"""

    __slots__ = ("page_content", "metadata")

    def __init__(self, page_content: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.page_content = page_content
        self.metadata = metadata or {}
