"""
向量存储模块

使用 FAISS + HuggingFace 本地嵌入模型构建文档向量索引
支持持久化到磁盘，重启后自动加载
"""

import os
import logging
from typing import List, Optional, Tuple

from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

logger = logging.getLogger("chatbot.kb.vectorstore")

# 默认使用的嵌入模型（多语言支持好，体积小）
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class VectorStore:
    """基于 FAISS 的向量存储管理器（惰性加载）"""

    def __init__(self, persist_dir: str):
        """
        Args:
            persist_dir: 向量数据库持久化目录
        """
        self.persist_dir = persist_dir
        os.makedirs(persist_dir, exist_ok=True)

        # 模型已在本地缓存，禁止联网下载（国内网络连 huggingface.co 可能超时）
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        # 惰性：以下字段在首次使用时才初始化
        self._embeddings: Optional[HuggingFaceEmbeddings] = None
        self._store: Optional[FAISS] = None
        self._initialized: bool = False

    def _lazy_init(self) -> None:
        """首次使用时才加载嵌入模型和向量索引"""
        if self._initialized:
            return
        self._initialized = True

        logger.info(f"加载嵌入模型: {EMBEDDING_MODEL}")
        self._embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self._store = self._load_existing()
        if self._store is not None:
            logger.info(f"已加载向量索引，共 {self.doc_count} 个文档块")
        else:
            logger.info("未找到已有向量索引，将创建新的")

    def _load_existing(self) -> Optional[FAISS]:
        """从磁盘加载已有的向量索引"""
        if self._embeddings is None:
            return None
        index_file = os.path.join(self.persist_dir, "index.faiss")
        if os.path.exists(index_file):
            try:
                return FAISS.load_local(
                    self.persist_dir,
                    self._embeddings,
                    allow_dangerous_deserialization=True,
                )
            except Exception as e:
                logger.warning(f"加载向量索引失败: {e}")
                return None
        return None

    @property
    def is_ready(self) -> bool:
        """向量索引是否已构建（是否有数据）"""
        self._lazy_init()
        return self._store is not None and self.doc_count > 0

    @property
    def doc_count(self) -> int:
        """返回索引中的文档块总数"""
        if self._store is None:
            return 0
        try:
            return self._store.index.ntotal
        except Exception:
            return 0

    def add_documents(self, documents: List[Document]) -> int:
        """
        向索引添加文档块

        Args:
            documents: 文档块列表

        Returns:
            实际添加的数量
        """
        self._lazy_init()
        if not documents:
            return 0

        if self._store is None:
            logger.info("创建新的向量索引...")
            self._store = FAISS.from_documents(documents, self._embeddings)
        else:
            self._store.add_documents(documents)

        self._persist()
        logger.info(f"已添加 {len(documents)} 个文档块到向量索引")
        return len(documents)

    def get_all_documents(self) -> List[Document]:
        """
        返回向量索引中的全部文档块

        用于重建 BM25 等稀疏索引（BM25 需要全量文档构建倒排表）。
        """
        self._lazy_init()
        if self._store is None:
            return []
        try:
            return list(self._store.docstore._dict.values())
        except Exception as e:  # 不同 FAISS 版本内部结构略有差异
            logger.warning(f"读取向量库全量文档失败: {e}")
            return []

    def similarity_search(
        self, query: str, k: int = 4
    ) -> List[Tuple[Document, float]]:
        """
        语义相似度搜索

        Args:
            query: 查询文本
            k: 返回的最相似结果数

        Returns:
            (文档块, 相似度分数) 列表，分数越高越相关
        """
        self._lazy_init()
        if self._store is None:
            return []

        results = self._store.similarity_search_with_relevance_scores(query, k=k)
        return results

    def retrieve_context(self, query: str, k: int = 4) -> List[dict]:
        """
        检索并返回结构化的上下文

        Args:
            query: 查询文本
            k: 返回的结果数

        Returns:
            带有来源信息的上下文列表
        """
        results = self.similarity_search(query, k=k)
        context = []
        for doc, score in results:
            context.append({
                "content": doc.page_content,
                "score": float(round(score, 3)),
                "source": doc.metadata.get("source", "未知"),
                "type": doc.metadata.get("type", ""),
                "page": doc.metadata.get("page", None),
            })
        return context

    def rebuild(self, all_documents: List[Document]) -> int:
        """
        用全量文档重建向量索引

        Args:
            all_documents: 所有文档块

        Returns:
            文档块总数
        """
        self._lazy_init()
        if not all_documents:
            self._store = None
            self._clear_files()
            return 0

        logger.info(f"重建向量索引，共 {len(all_documents)} 个文档块...")
        self._store = FAISS.from_documents(all_documents, self._embeddings)
        self._persist()
        return len(all_documents)

    def clear(self) -> None:
        """清空向量索引"""
        self._lazy_init()
        self._store = None
        self._clear_files()
        logger.info("向量索引已清空")

    def _persist(self) -> None:
        """将当前索引保存到磁盘"""
        if self._store is not None:
            self._store.save_local(self.persist_dir)
            logger.debug(f"向量索引已保存到 {self.persist_dir}")

    def _clear_files(self) -> None:
        """删除持久化的索引文件"""
        import shutil
        for f_name in os.listdir(self.persist_dir):
            f_path = os.path.join(self.persist_dir, f_name)
            try:
                if os.path.isfile(f_path):
                    os.remove(f_path)
                elif os.path.isdir(f_path):
                    shutil.rmtree(f_path)
            except Exception as e:
                logger.warning(f"删除文件失败 {f_path}: {e}")
