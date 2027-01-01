"""
RAG（检索增强生成）服务

整合文档加载、混合检索（BM25 + 向量 + RRF）、Cross-Encoder 精排与 Claude 生成，
实现可溯源的知识库问答。

检索链路：文档摄入 → 向量索引 + BM25 倒排索引 → 混合召回（RRF 融合）
          → Cross-Encoder 重排 → Top-K 上下文 → 增强 Prompt → LLM 生成
"""

import os
import logging
from typing import Any, Dict, List, Optional, Tuple

from app.knowledge_base.loader import DocumentLoader, SUPPORTED_EXTENSIONS
from app.knowledge_base.vector_store import VectorStore
from app.knowledge_base.hybrid import HybridRetriever
from app.knowledge_base.rerank import Reranker

logger = logging.getLogger("chatbot.kb.rag")

# 检索参数
RECALL_K = 20      # 混合召回候选数（向量 + BM25 各取 Top-N 后融合）
RERANK_TOP_K = 4   # 精排后送入 Prompt 的文档块数

# RAG 系统提示词模板
RAG_SYSTEM_PROMPT_TEMPLATE = """你是 AI 知识库助手，基于以下知识库内容回答用户的问题。

## 行为准则
1. 始终基于提供的知识库内容回答，不要编造信息
2. 如果知识库中没有足够的信息，明确告诉用户你不知道
3. 回答时引用知识来源（文件名、页码）
4. 用中文回答，除非用户另有要求
5. 保持回答简洁、准确

## 当前知识库内容
{context}

请回答用户的问题："""


class RAGService:
    """RAG 服务：管理文档摄入和检索问答"""

    def __init__(self, upload_dir: str, vector_store_dir: str):
        """
        Args:
            upload_dir: 上传文件存储目录
            vector_store_dir: 向量索引持久化目录
        """
        self.upload_dir = upload_dir
        self.vector_store_dir = vector_store_dir
        os.makedirs(upload_dir, exist_ok=True)
        os.makedirs(vector_store_dir, exist_ok=True)

        self.doc_loader = DocumentLoader()
        self.vector_store = VectorStore(vector_store_dir)

        # 混合检索：BM25 索引落盘到 vectorstore 目录，重启后自动加载
        self.hybrid = HybridRetriever(
            self.vector_store,
            bm25_path=os.path.join(vector_store_dir, "bm25.json"),
        )
        # 精排：模型不可用时自动降级为召回顺序
        self.reranker = Reranker()
        self._hybrid_ready = False

    def _ensure_hybrid_index(self) -> None:
        """首次检索前确保 BM25 索引可用（旧版本索引没有 bm25.json 时自动补建）。"""
        if self._hybrid_ready:
            return
        self._hybrid_ready = True
        if self.hybrid.bm25.is_ready:
            return
        try:
            documents = self.vector_store.get_all_documents()
            if documents:
                self.hybrid.rebuild(documents)
        except Exception as e:
            logger.warning(f"BM25 索引初始化失败，将仅使用向量检索: {e}")

    # ── 文件管理 ──

    def list_files(self) -> List[dict]:
        """列出所有已上传的文件及其状态"""
        files = []
        if not os.path.exists(self.upload_dir):
            return files

        for f_name in sorted(os.listdir(self.upload_dir)):
            f_path = os.path.join(self.upload_dir, f_name)
            if os.path.isfile(f_path):
                ext = os.path.splitext(f_name)[1].lower()
                files.append({
                    "name": f_name,
                    "size": os.path.getsize(f_path),
                    "type": SUPPORTED_EXTENSIONS.get(ext, "未知"),
                    "uploaded": True,
                })
        return files

    def delete_file(self, filename: str) -> bool:
        """删除上传的文件"""
        f_path = os.path.join(self.upload_dir, filename)
        if os.path.exists(f_path) and os.path.isfile(f_path):
            os.remove(f_path)
            logger.info(f"已删除文件: {filename}")
            return True
        return False

    # ── 文档摄入 ──

    def ingest_file(self, filename: str) -> int:
        """
        将文件加载、切分并添加到向量索引

        Args:
            filename: 文件名（必须在 upload_dir 中）

        Returns:
            添加的文档块数
        """
        file_path = os.path.join(self.upload_dir, filename)
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件未找到: {filename}")

        logger.info(f"摄入文件: {filename}")
        chunks = self.doc_loader.load_and_split(file_path)
        if not chunks:
            logger.warning(f"文件 {filename} 无有效内容")
            return 0

        count = self.vector_store.add_documents(chunks)
        # 同步重建 BM25 倒排索引，保证两路召回数据一致
        self.hybrid.rebuild()
        logger.info(f"文件 {filename} 已摄入，共 {count} 个文档块")
        return count

    def ingest_all_files(self) -> dict:
        """重新摄入 upload_dir 中所有文件"""
        files = self.list_files()
        if not files:
            return {"total_chunks": 0, "files_processed": 0}

        # 重建索引
        all_chunks = []
        for f_info in files:
            try:
                file_path = os.path.join(self.upload_dir, f_info["name"])
                chunks = self.doc_loader.load_and_split(file_path)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"处理文件 {f_info['name']} 失败: {e}")

        total = self.vector_store.rebuild(all_chunks)
        self.hybrid.rebuild(all_chunks)
        return {
            "total_chunks": total,
            "files_processed": len(files),
        }

    # ── 检索 ──

    def search(self, query: str, k: int = RERANK_TOP_K, recall_k: int = RECALL_K) -> List[dict]:
        """
        混合检索 + 精排，返回带分数的上下文列表

        链路：BM25 + 向量混合召回（RRF 融合）→ Cross-Encoder 重排 → Top-K

        Args:
            query: 用户查询
            k: 精排后返回的文档块数
            recall_k: 混合召回候选数

        Returns:
            结构化上下文列表，包含 content / source / 各阶段分数
        """
        if not query or not query.strip():
            return []

        self._ensure_hybrid_index()
        candidates = self.hybrid.search(query, k=recall_k)
        if not candidates:
            return []

        reranked = self.reranker.rerank(query, candidates, top_k=k)

        results: List[dict] = []
        for item in reranked:
            metadata = item.get("metadata") or {}
            rerank_score = item.get("rerank_score")
            results.append({
                "content": item.get("content", ""),
                # 综合得分：有重排分用重排分，否则回退 RRF 融合分
                "score": float(rerank_score if rerank_score is not None else item.get("rrf_score", 0.0)),
                "source": metadata.get("source", "未知"),
                "type": metadata.get("type", ""),
                "page": metadata.get("page", None),
                "vector_score": item.get("vector_score"),
                "bm25_score": item.get("bm25_score"),
                "rrf_score": item.get("rrf_score"),
                "rerank_score": rerank_score,
                "matched_by": item.get("matched_by", []),
            })
        return results

    def retrieve_context(self, query: str, k: int = RERANK_TOP_K) -> List[dict]:
        """检索与查询相关的知识库内容（混合检索 + 精排）"""
        return self.search(query, k=k)

    def format_context_for_prompt(self, query: str, k: int = RERANK_TOP_K) -> str:
        """检索上下文并格式化为提示词字符串（一次检索，供 build_rag_context 复用）"""
        results = self.search(query, k=k)
        return self._format_hits(results)

    @staticmethod
    def _format_hits(results: List[dict]) -> str:
        if not results:
            return ""
        parts = []
        for i, item in enumerate(results, 1):
            source = item.get("source", "未知")
            page = item.get("page", None)
            source_str = f"   来源: {source}"
            if page is not None:
                source_str += f" (第 {page + 1} 页)"
            parts.append(f"[文档 {i}]{source_str}\n{item.get('content', '').strip()}")
        return "\n\n".join(parts)

    def build_rag_context(self, query: str, k: int = RERANK_TOP_K) -> Tuple[Optional[str], List[dict]]:
        """一次检索同时拿到增强提示词与来源列表（避免重复检索）。"""
        results = self.search(query, k=k)
        context_text = self._format_hits(results)
        if not context_text:
            return None, []
        system_prompt = RAG_SYSTEM_PROMPT_TEMPLATE.format(context=context_text)
        return system_prompt, results

    def build_rag_system_prompt(self, query: str) -> tuple:
        """
        构建 RAG 增强的系统提示词

        Returns:
            (增强后的系统提示词, 检索到的上下文列表)
        """
        return self.build_rag_context(query)

    @property
    def status(self) -> dict:
        """知识库状态"""
        files = self.list_files()
        return {
            "ready": self.vector_store.is_ready,
            "file_count": len(files),
            "chunk_count": self.vector_store.doc_count,
            "supported_types": list(SUPPORTED_EXTENSIONS.keys()),
            "retrieval": {
                "mode": "hybrid",
                "recall_k": RECALL_K,
                "top_k": RERANK_TOP_K,
                **self.hybrid.status,
            },
            "rerank": self.reranker.status,
        }


# ── 配置（从 settings 读取）
_UPLOAD_DIR = os.path.join(os.getcwd(), "knowledge_data", "uploads")
_VECTORSTORE_DIR = os.path.join(os.getcwd(), "knowledge_data", "vectorstore")

# 全局 RAG 服务实例（惰性初始化）
_rag_service: Optional[RAGService] = None


def get_rag_service() -> Optional[RAGService]:
    """
    获取全局 RAG 服务实例（首次调用时自动初始化）

    嵌入模型和 FAISS 索引在 VectorStore 内部惰性加载，
    访问 RAGService 时不会触发模型加载。
    """
    global _rag_service
    if _rag_service is None:
        logger.info("📚 首次使用 RAG 知识库，初始化中...")
        _rag_service = RAGService(_UPLOAD_DIR, _VECTORSTORE_DIR)
        logger.info("✅ RAG 知识库初始化完成（嵌入模型将在首次检索时加载）")
    return _rag_service
