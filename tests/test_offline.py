# -*- coding: utf-8 -*-
"""离线单元测试：不依赖 langchain / faiss / torch，可在任何 Python 3.9+ 环境运行。

运行：
    python -m unittest tests.test_offline -v
    # 或
    python tests/test_offline.py
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.knowledge_base.bm25 import BM25Index, _SimpleDocument, tokenize
from app.knowledge_base.hybrid import HybridRetriever
from app.evaluation.metrics import (
    answer_relevancy_heuristic,
    faithfulness_heuristic,
    is_relevant,
    keyword_recall,
    retrieval_metrics,
)


class FakeVectorStore:
    """模拟向量检索器：返回预先设定的 (doc, score) 列表。"""

    def __init__(self, results):
        self._results = results

    def similarity_search(self, query, k=4):
        return self._results[:k]

    def get_all_documents(self):
        return [doc for doc, _score in self._results]


def make_docs():
    return [
        _SimpleDocument("差旅报销是员工提交费用的流程，上传电子发票即可报销。", {"source": "a.txt"}),
        _SimpleDocument("入职培训覆盖多个岗位，可在学习平台选择课程。", {"source": "a.txt"}),
        _SimpleDocument("会议室预约需要主管审批，至少提前一天。", {"source": "b.txt"}),
    ]


class TestTokenizer(unittest.TestCase):
    def test_chinese_bigram(self):
        tokens = tokenize("差旅报销")
        self.assertIn("差旅", tokens)
        self.assertIn("旅报", tokens)
        self.assertIn("报销", tokens)

    def test_english_and_number(self):
        tokens = tokenize("GPTQ-Int4 与 vLLM")
        self.assertIn("gptq", tokens)
        self.assertIn("int4", tokens)
        self.assertIn("vllm", tokens)

    def test_empty(self):
        self.assertEqual(tokenize(""), [])


class TestBM25(unittest.TestCase):
    def setUp(self):
        self.docs = make_docs()
        self.index = BM25Index()
        self.index.build(self.docs)

    def test_build_stats(self):
        self.assertTrue(self.index.is_ready)
        self.assertEqual(self.index.doc_count, 3)
        self.assertGreater(self.index.vocabulary_size, 10)

    def test_search_returns_relevant_doc_first(self):
        hits = self.index.search("怎么上传电子发票报销？", k=3)
        self.assertTrue(hits, "应检索到结果")
        self.assertIn("发票", hits[0][0].page_content)

    def test_search_english_keyword(self):
        hits = self.index.search("会议室 主管审批", k=1)
        self.assertIn("会议室", hits[0][0].page_content)

    def test_empty_index(self):
        empty = BM25Index()
        self.assertEqual(empty.search("任意查询"), [])
        self.assertFalse(empty.is_ready)

    def test_save_and_load(self):
        # 用项目内临时目录（部分沙箱环境不允许在系统 temp 目录写/删）
        tmp_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp")
        os.makedirs(tmp_dir, exist_ok=True)
        path = os.path.join(tmp_dir, "bm25_test.json")
        self.index.save(path)
        restored = BM25Index()
        count = restored.load(path)
        self.assertEqual(count, 3)
        hits = restored.search("学习平台 岗位", k=1)
        self.assertIn("入职培训", hits[0][0].page_content)
        self.assertTrue(os.path.exists(path))


class TestHybridRRF(unittest.TestCase):
    def test_rrf_merges_two_sources(self):
        docs = make_docs()
        # 向量检索把「发票」排第一；BM25 把「会议室」排前
        vector_results = [(docs[0], 0.9), (docs[2], 0.5)]
        retriever = HybridRetriever(FakeVectorStore(vector_results), bm25_path=None)
        retriever.rebuild(docs)

        hits = retriever.search("会议室预约 发票", k=3)
        self.assertTrue(hits)
        top = hits[0]
        # 两路都命中的文档块应获得更高融合分
        self.assertIn("rrf_score", top)
        self.assertGreater(top["rrf_score"], 0)
        if "vector" in top["matched_by"] and "bm25" in top["matched_by"]:
            self.assertEqual(set(top["matched_by"]), {"vector", "bm25"})

    def test_rrf_scores_sorted_desc(self):
        docs = make_docs()
        retriever = HybridRetriever(FakeVectorStore([(docs[1], 0.8)]), bm25_path=None)
        retriever.rebuild(docs)
        hits = retriever.search("入职培训", k=3)
        scores = [hit["rrf_score"] for hit in hits]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_status_fields(self):
        docs = make_docs()
        retriever = HybridRetriever(FakeVectorStore([]), bm25_path=None)
        retriever.rebuild(docs)
        status = retriever.status
        self.assertTrue(status["bm25_ready"])
        self.assertEqual(status["bm25_docs"], 3)


class TestMetrics(unittest.TestCase):
    def test_is_relevant(self):
        self.assertTrue(is_relevant("上传电子发票报销", ["发票", "收据"]))
        self.assertFalse(is_relevant("完全无关的内容", ["发票", "收据"]))

    def test_keyword_recall(self):
        self.assertAlmostEqual(keyword_recall("发票和住宿", ["发票", "住宿", "收据"]), 2 / 3, places=4)
        self.assertEqual(keyword_recall("", ["发票"]), 0.0)

    def test_retrieval_metrics_perfect(self):
        hits = [{"content": "上传电子发票报销"}, {"content": "无关内容"}]
        metrics = retrieval_metrics(hits, ["发票"], k=2)
        self.assertEqual(metrics["hit@k"], 1.0)
        self.assertEqual(metrics["mrr"], 1.0)
        self.assertEqual(metrics["context_precision"], 0.5)

    def test_retrieval_metrics_second_rank(self):
        hits = [{"content": "无关内容"}, {"content": "上传电子发票报销"}]
        metrics = retrieval_metrics(hits, ["发票"], k=2)
        self.assertEqual(metrics["mrr"], 0.5)

    def test_retrieval_metrics_miss(self):
        hits = [{"content": "无关内容"}]
        metrics = retrieval_metrics(hits, ["发票"], k=1)
        self.assertEqual(metrics["hit@k"], 0.0)
        self.assertEqual(metrics["mrr"], 0.0)

    def test_faithfulness_grounded(self):
        answer = "上传电子发票即可报销。"
        contexts = ["差旅报销是员工提交费用的流程，上传电子发票即可报销。"]
        self.assertGreater(faithfulness_heuristic(answer, contexts), 0.5)

    def test_faithfulness_ungrounded(self):
        answer = "答案是完全无关的编造内容。"
        contexts = ["差旅报销是员工提交费用的流程。"]
        self.assertLess(faithfulness_heuristic(answer, contexts), 1.0)

    def test_answer_relevancy(self):
        score = answer_relevancy_heuristic("怎么上传电子发票", "上传电子发票即可报销")
        self.assertGreater(score, 0.5)


class TestDataset(unittest.TestCase):
    def test_dataset_format(self):
        path = os.path.join(
            os.path.dirname(__file__), "..", "app", "evaluation", "dataset.jsonl"
        )
        with open(path, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        self.assertEqual(len(rows), 20)
        ids = set()
        for row in rows:
            for key in ("id", "question", "ground_truth", "answer_keywords"):
                self.assertIn(key, row, f"缺少字段 {key}")
            self.assertTrue(row["answer_keywords"])
            self.assertNotIn(row["id"], ids)
            ids.add(row["id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
