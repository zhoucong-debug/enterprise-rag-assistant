"""
知识库文档加载器

支持 PDF、TXT、Markdown 文件的加载和智能分块
"""

import os
import logging
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger("chatbot.kb.loader")

SUPPORTED_EXTENSIONS = {
    ".txt": "纯文本",
    ".md": "Markdown",
    ".pdf": "PDF 文档",
    ".csv": "CSV 表格",
}


class DocumentLoader:
    """文档加载器：读取文件并切分为文本块"""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=80,
            separators=[
                "\n\n",
                "\n",
                "。",
                "！",
                "？",
                ". ",
                "! ",
                "? ",
                "；",
                "；\n",
                " ",
                "",
            ],
            length_function=len,
        )

    def load_and_split(self, file_path: str) -> List[Document]:
        """
        加载文件并切分为文档块

        Args:
            file_path: 文件完整路径

        Returns:
            文档块列表

        Raises:
            ValueError: 不支持的文件类型
            FileNotFoundError: 文件不存在
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"文件不存在: {file_path}")

        ext = os.path.splitext(file_path)[1].lower()
        logger.info(f"加载文件: {file_path} (类型: {ext})")

        if ext == ".pdf":
            documents = self._load_pdf(file_path)
        elif ext in (".txt", ".md", ".csv"):
            documents = self._load_text(file_path)
        else:
            raise ValueError(
                f"不支持的文件类型: {ext}。支持: {', '.join(SUPPORTED_EXTENSIONS.keys())}"
            )

        if not documents:
            logger.warning(f"文件 {file_path} 内容为空")
            return []

        chunks = self.text_splitter.split_documents(documents)
        logger.info(f"切分为 {len(chunks)} 个文本块")
        return chunks

    def _load_pdf(self, file_path: str) -> List[Document]:
        """加载 PDF 文件"""
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        # 给每个文档块添加元数据
        filename = os.path.basename(file_path)
        for doc in documents:
            doc.metadata["source"] = filename
            doc.metadata["source_path"] = file_path
            doc.metadata["type"] = "pdf"
            # page 已由 PyPDFLoader 自动添加
            if "page" in doc.metadata:
                doc.metadata["page"] = doc.metadata["page"]  # 0-indexed

        return documents

    def _load_text(self, file_path: str) -> List[Document]:
        """加载纯文本/Markdown 文件"""
        loader = TextLoader(file_path, encoding="utf-8")
        documents = loader.load()

        filename = os.path.basename(file_path)
        ext = os.path.splitext(file_path)[1].lower()
        for doc in documents:
            doc.metadata["source"] = filename
            doc.metadata["source_path"] = file_path
            doc.metadata["type"] = ext.lstrip(".")

        return documents
