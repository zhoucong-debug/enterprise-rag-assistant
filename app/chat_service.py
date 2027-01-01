"""
Claude API 聊天服务

封装了与 Anthropic Claude API 的交互，支持:
- 流式(SSE)和非流式对话
- 多轮对话历史管理
- 系统提示词自定义
"""

from typing import AsyncGenerator, Optional
from dataclasses import dataclass, field

from anthropic import AsyncAnthropic

from app.config import settings


@dataclass
class Conversation:
    """管理单次对话的历史记录"""

    system_prompt: str = ""
    messages: list[dict] = field(default_factory=list)
    max_rounds: int = 20
    personality: Optional[str] = None    # 会话级人格覆盖，None 表示使用默认

    def add_user_message(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def trim_history(self) -> None:
        """超出最大轮数时，截断最早的历史（保留 system prompt 上下文）"""
        max_pairs = self.max_rounds * 2  # user + assistant = 1 round
        if len(self.messages) > max_pairs:
            self.messages = self.messages[-max_pairs:]

    def to_api_messages(self) -> list[dict]:
        """返回供 API 使用的消息列表"""
        return self.messages.copy()

    @property
    def is_empty(self) -> bool:
        return len(self.messages) == 0

    @property
    def round_count(self) -> int:
        return len(self.messages) // 2


class ClaudeChatService:
    """封装 Claude API 的聊天服务"""

    def __init__(self):
        self.system_prompt = settings.effective_system_prompt
        self.model = settings.claude_model
        self.max_rounds = settings.max_history_rounds
        self._client: Optional[AsyncAnthropic] = None
        self._conversations: dict[str, Conversation] = {}

    @property
    def client(self) -> AsyncAnthropic:
        if self._client is None:
            if not settings.is_api_key_set:
                raise ValueError(
                    "API 密钥未配置！请执行以下步骤：\n"
                    "1. 将 .env.example 复制为 .env\n"
                    "2. 在 .env 中填写您的 ANTHROPIC_API_KEY\n"
                    "3. 密钥从 https://console.anthropic.com/ 获取"
                )
            self._client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        return self._client

    def get_or_create_conversation(self, session_id: str) -> Conversation:
        """获取或创建对话会话"""
        if session_id not in self._conversations:
            self._conversations[session_id] = Conversation(
                system_prompt=self.system_prompt,
                max_rounds=self.max_rounds,
            )
        return self._conversations[session_id]

    def delete_conversation(self, session_id: str) -> bool:
        """删除指定对话会话"""
        return self._conversations.pop(session_id, None) is not None

    async def send_message(
        self, session_id: str, content: str,
        sentiment: Optional[dict] = None,
        memory_context: Optional[str] = None,
    ) -> str:
        """
        发送消息并获取完整回复（非流式）

        Args:
            session_id: 会话 ID
            content: 用户消息
            sentiment: 情感分析结果（可选），会自动追加到 system prompt
            memory_context: 用户记忆信息（可选）

        Returns:
            AI 的回复文本
        """
        conversation = self.get_or_create_conversation(session_id)
        conversation.add_user_message(content)
        conversation.trim_history()

        system = self._build_system_prompt(session_id, sentiment, memory_context)

        response = await self.client.messages.create(
            model=self.model,
            system=system,
            messages=conversation.to_api_messages(),
            max_tokens=4096,
        )

        # 处理 ThinkingBlock（Claude Sonnet 4 可能返回思考块）
        reply = ""
        for block in response.content:
            if hasattr(block, "text"):
                reply = block.text
                break
        conversation.add_assistant_message(reply)
        return reply

    async def send_message_stream(
        self, session_id: str, content: str,
        sentiment: Optional[dict] = None,
        memory_context: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """
        发送消息并以 SSE 流式返回回复

        Args:
            session_id: 会话 ID
            content: 用户消息
            sentiment: 情感分析结果（可选），会自动追加到 system prompt
            memory_context: 用户记忆信息（可选）

        Yields 文本片段，实现在前端逐字显示的效果
        """
        conversation = self.get_or_create_conversation(session_id)
        conversation.add_user_message(content)
        conversation.trim_history()

        system = self._build_system_prompt(session_id, sentiment, memory_context)

        async with self.client.messages.stream(
            model=self.model,
            system=system,
            messages=conversation.to_api_messages(),
            max_tokens=4096,
        ) as stream:
            full_response = ""
            async for text in stream.text_stream:
                full_response += text
                yield text

        # 流结束后，将完整回复存入历史
        conversation.add_assistant_message(full_response)

    def set_personality(self, session_id: str, personality: str) -> None:
        """设置会话级人格覆盖"""
        conversation = self.get_or_create_conversation(session_id)
        conversation.personality = personality

    def get_personality(self, session_id: str) -> Optional[str]:
        """获取会话的当前人格"""
        conversation = self._conversations.get(session_id)
        if conversation:
            return conversation.personality
        return None

    def _get_session_system_prompt(self, session_id: str) -> str:
        """获取会话的 system prompt（考虑人格覆盖）"""
        conversation = self._conversations.get(session_id)
        if conversation and conversation.personality:
            return settings.build_personality_prompt(conversation.personality)
        return self.system_prompt

    def _build_system_prompt(self, session_id: str,
                              sentiment: Optional[dict] = None,
                              memory_context: Optional[str] = None) -> str:
        """
        构建 system prompt，整合人格设定、情感感知和记忆上下文

        Args:
            session_id: 会话 ID（用于获取会话级人格）
            sentiment: 情感分析结果（包含 sentiment, emoji, confidence 字段）
            memory_context: 用户记忆信息

        Returns:
            最终的 system prompt 字符串
        """
        prompt = self._get_session_system_prompt(session_id)

        # 追加记忆上下文
        if memory_context:
            prompt += f"\n\n## 关于用户\n{memory_context}"

        # 追加情感上下文
        if sentiment and sentiment.get("sentiment") and sentiment.get("confidence", 0) >= 0.5:
            emoji = sentiment.get("emoji", "")
            sentiment_name = sentiment["sentiment"]
            confidence = sentiment["confidence"]
            emoji = sentiment.get("emoji", "")

            # 根据不同情绪给出不同的回应建议
            response_guide = ""
            if sentiment_name == "消极":
                response_guide = "用户当前情绪低落，请用温暖耐心的语气回应，多给予理解和安慰，不要过于活泼或说教"
            elif sentiment_name == "积极":
                response_guide = "用户心情不错，可以更热情活泼地回应，分享用户的喜悦"

            prompt += f"""
## 用户当前状态
情绪识别: {sentiment_name} {emoji} (可信度 {confidence:.0%})
回应建议: {response_guide}"""
        return prompt

    def list_sessions(self) -> list[str]:
        """列出所有活跃的对话 session ID"""
        return list(self._conversations.keys())

    def clear_all_sessions(self) -> None:
        """清除所有对话历史"""
        self._conversations.clear()


# 全局聊天服务实例
chat_service = ClaudeChatService()
