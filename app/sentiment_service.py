"""
情感分析服务

封装 BERT 情感分类模型，提供文本情感分析能力。
模型路径通过 config.py 中的 sentiment_model_path 配置。
"""

import logging
from typing import Optional

from transformers import pipeline

from app.config import settings

logger = logging.getLogger("chatbot.sentiment")

# 情感标签映射
SENTIMENT_LABELS = {
    "LABEL_0": "消极",
    "LABEL_1": "积极",
}

SENTIMENT_EMOJI = {
    "消极": "😠",
    "积极": "😊",
}


class SentimentService:
    """
    情感分析服务

    惰性加载 BERT 模型，首次调用 analyze() 时才加载到内存。
    全局单例，避免重复加载。
    """

    def __init__(self):
        self._classifier: Optional[pipeline] = None
        self._model_path: str = settings.sentiment_model_path

    @property
    def classifier(self) -> pipeline:
        """懒加载分类器（首次调用时初始化）"""
        if self._classifier is None:
            logger.info(f"加载情感分析模型: {self._model_path}")
            self._classifier = pipeline(
                "text-classification",
                model=self._model_path,
                tokenizer=self._model_path,
            )
            logger.info("情感分析模型加载完成")
        return self._classifier

    @property
    def is_loaded(self) -> bool:
        """模型是否已加载到内存"""
        return self._classifier is not None

    def analyze(self, text: str, timeout: float = 60.0) -> dict:
        """
        分析文本情感

        Args:
            text: 待分析的文本
            timeout: 模型加载超时秒数（避免 VSCode 调试模式下卡死）

        Returns:
            dict:
                - sentiment (str): "积极" 或 "消极"
                - emoji (str): 对应 emoji
                - confidence (float): 置信度 (0~1)
                - raw_label (str): 原始标签 (LABEL_0 / LABEL_1)
                - scores (dict): 各类别原始分数
        """
        if not text or not text.strip():
            return {
                "sentiment": "中性",
                "emoji": "😐",
                "confidence": 0.0,
                "raw_label": None,
                "scores": {},
            }

        # 如果模型尚未加载，在超时范围内等待
        if self._classifier is None:
            import time
            deadline = time.time() + timeout
            while self._classifier is None and time.time() < deadline:
                time.sleep(0.5)
            if self._classifier is None:
                logger.warning("情感分析模型尚未加载完成，跳过本次分析")
                return {
                    "sentiment": "中性",
                    "emoji": "😐",
                    "confidence": 0.0,
                    "raw_label": None,
                    "scores": {},
                }

        result = self.classifier(text)[0]
        raw_label = result["label"]
        confidence = result["score"]
        sentiment = SENTIMENT_LABELS.get(raw_label, "未知")
        emoji = SENTIMENT_EMOJI.get(sentiment, "😐")

        # 获取各类别概率
        scores = {}
        if hasattr(self.classifier.model, "config"):
            num_labels = self.classifier.model.config.num_labels
            for i in range(num_labels):
                label_key = f"LABEL_{i}"
                label_name = SENTIMENT_LABELS.get(label_key, label_key)
                scores[label_name] = round(
                    result["score"] if raw_label == label_key else 1 - result["score"],
                    4,
                )

        return {
            "sentiment": sentiment,
            "emoji": emoji,
            "confidence": round(confidence, 4),
            "raw_label": raw_label,
            "scores": scores,
        }

    def analyze_batch(self, texts: list[str]) -> list[dict]:
        """
        批量分析文本情感

        Args:
            texts: 文本列表

        Returns:
            情感分析结果列表
        """
        if not texts:
            return []

        results = self.classifier(texts)
        output = []
        for text, result in zip(texts, results):
            raw_label = result["label"]
            confidence = result["score"]
            sentiment = SENTIMENT_LABELS.get(raw_label, "未知")
            emoji = SENTIMENT_EMOJI.get(sentiment, "😐")
            output.append({
                "text": text,
                "sentiment": sentiment,
                "emoji": emoji,
                "confidence": round(confidence, 4),
                "raw_label": raw_label,
            })
        return output

    def format_for_prompt(self, text: str) -> Optional[str]:
        """
        分析情感并生成供 Claude 使用的提示词片段

        当置信度较低时返回 None，避免误导

        Args:
            text: 用户消息文本

        Returns:
            格式化的情感描述字符串，如 "[用户情绪: 积极 😊 (置信度 95%)]"
            置信度低于 50% 时返回 None
        """
        result = self.analyze(text)
        if result["confidence"] < 0.5:
            return None
        return f"[用户情绪: {result['sentiment']} {result['emoji']} (置信度 {result['confidence']:.0%})]"


# 全局情感分析服务实例
sentiment_service = SentimentService()
