"""
个性化记忆服务

在会话中自动提取和记忆用户信息（称呼、喜好、背景等），
让机器人能在后续对话中自然引用，营造熟人感。
"""

import re
import logging
from typing import Optional

logger = logging.getLogger("chatbot.memory")

# 用户信息提取规则：模式 -> (分类, 提取函数)
_INFO_PATTERNS = [
    # 名字/称呼
    (r"(?:我叫|我是|称呼我|叫我|喊我|名字是|叫)\s*(.{1,8}?)(?:[，,。\.！!？?\s]|$)", "称呼"),
    (r"你(?:可以|就)?叫我\s*(.{1,8}?)(?:[，,。\.！!？?\s]|$)", "称呼"),
    # 年龄
    (r"(?:我|今年|已经)\s*(\d{1,3})\s*岁", "年龄"),
    (r"(?:我|今年|已经)\s*(\d{1,3})(?:\s*岁\s*了|岁)", "年龄"),
    # 身份/职业
    (r"我(?:是|在|从事)[^，,。\.！!？?\n]{0,4}(?:学生|老师|程序员|工程师|设计师|医生|律师|运营|产品|经理|自由职业|宝妈|上班族)", "身份"),
    (r"我[是位名]个?\s*(.{2,10}?)(?:[，,。\.！!？?\s]|$)", "身份"),
    # 喜好
    (r"我(?:很喜欢|超喜欢|最爱|特别喜欢|特喜欢|好喜欢)\s*(.{2,20}?)(?:[，,。\.！!？?\s]|$)", "喜好"),
    (r"我(?:喜欢|爱|爱好|热衷于)\s*(.{2,20}?)(?:[，,。\.！!？?\s]|$)", "喜好"),
    (r"我(?:平时|闲暇|周末|业余)\s*(?:喜欢|爱|会)\s*(.{2,20}?)(?:[，,。\.！!？?\s]|$)", "喜好"),
    # 居住地
    (r"我(?:住在|在|家[在住])\s*(.{2,10}?)(?:[，,。\.！!？?\s]|$)", "居住地"),
    # 当前状态/心情
    (r"(?:(?:最近|今天|现在|这几天)\s*)?(?:我|人家)?(?:心情|有点|感到|觉得|好|很|挺)\s*(.{2,10}?)(?:[，,。\.！!？?\s]|$)", "状态"),
]

# 无效匹配（排除的词汇）
_EXCLUDE_WORDS = {"但是", "然后", "因为", "所以", "虽然", "而且", "或者", "如果", "可以", "没有", "什么", "怎么", "这个", "那个", "这些", "那些", "一个", "一些"}


class MemoryService:
    """
    会话级记忆服务

    每个 session 有独立的记忆空间，存储提取到的用户信息。
    信息会格式化为自然文本，注入到 system prompt 中。
    """

    def __init__(self):
        self._memories: dict[str, dict[str, list[str]]] = {}

    def get_or_create(self, session_id: str) -> dict[str, list[str]]:
        """获取或创建会话的记忆存储"""
        if session_id not in self._memories:
            self._memories[session_id] = {}
        return self._memories[session_id]

    def extract_user_info(self, session_id: str, user_message: str) -> list[str]:
        """
        从用户消息中提取个人信息

        Args:
            session_id: 会话 ID
            user_message: 用户消息文本

        Returns:
            本次新提取到的信息列表
        """
        memory = self.get_or_create(session_id)
        new_facts = []

        for pattern, category in _INFO_PATTERNS:
            matches = re.findall(pattern, user_message)
            for match in matches:
                value = match.strip() if isinstance(match, str) else match[0].strip()
                # 过滤无效内容
                if not value or len(value) < 2 or value in _EXCLUDE_WORDS:
                    continue
                # 去重
                if category not in memory:
                    memory[category] = []
                if value not in memory[category]:
                    memory[category].append(value)
                    new_facts.append((category, value))

        # 特殊处理：如果消息中有"我是XXX"但不是职业，可能是名字
        # 留给正则处理

        return new_facts

    def format_memory(self, session_id: str) -> Optional[str]:
        """
        将记忆格式化为自然语言，供 system prompt 使用

        Args:
            session_id: 会话 ID

        Returns:
            格式化后的记忆文本，无记忆时返回 None
        """
        memory = self._memories.get(session_id, {})
        if not memory:
            return None

        parts = []
        # 按优先级排列
        order = ["称呼", "年龄", "身份", "喜好", "居住地", "状态"]
        has_content = False

        for cat in order:
            values = memory.get(cat, [])
            if not values:
                continue

            if cat == "称呼":
                parts.append(f"用户称呼: {'/'.join(values[:2])}")
                has_content = True
            elif cat == "年龄":
                parts.append(f"年龄: {values[0]}岁")
                has_content = True
            elif cat == "身份":
                parts.append(f"身份: {'/'.join(values[:2])}")
                has_content = True
            elif cat == "喜好":
                likes = values[:3]
                parts.append(f"喜欢: {'、'.join(likes)}")
                has_content = True
            elif cat == "居住地":
                parts.append(f"所在地: {values[0]}")
                has_content = True
            elif cat == "状态":
                # 状态只保留最新的
                parts.append(f"近期状态: {values[-1]}")
                has_content = True

        if not has_content:
            return None

        return "\n".join(parts)

    def clear_session(self, session_id: str) -> None:
        """清除指定会话的记忆"""
        self._memories.pop(session_id, None)

    def clear_all(self) -> None:
        """清除所有记忆"""
        self._memories.clear()

    @property
    def active_sessions(self) -> int:
        return len(self._memories)


# 全局实例
memory_service = MemoryService()
