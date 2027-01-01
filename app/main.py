"""
聊天机器人 - FastAPI 主程序

启动方式:
    cd chatbot
    uvicorn app.main:app --reload

或:
    python -m app.main
"""

# ⚡ 必须在任何 import 之前设置，让 HuggingFace 使用本地缓存
# （国内 huggingface.co 网络不稳定，强制离线模式避免卡死）
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import uuid
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.config import settings
from app.chat_service import chat_service
from app.knowledge_base.rag_service import get_rag_service
from app.sentiment_service import sentiment_service
from app.memory_service import memory_service

# ── 日志 ──
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chatbot")

# ── FastAPI 应用 ──


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    logger.info("🤖 聊天机器人服务启动中...")
    if not settings.is_api_key_set:
        logger.warning("⚠️  API 密钥未配置！请复制 .env.example 为 .env 并填入密钥")
    else:
        logger.info("✅ API 密钥已配置")

    logger.info(f"📝 系统提示词: {settings.system_prompt}")
    logger.info(f"🚀 服务地址: http://{settings.host}:{settings.port}")

    # 预加载情感分析模型（后台线程，不阻塞服务启动）
    # BERT 模型约 390MB，首次加载需要 10~30 秒
    import threading
    def _preload_sentiment():
        try:
            logger.info("💡 后台预加载情感分析模型（约 390MB，首次加载需 10~30 秒）...")
            _ = sentiment_service.classifier
            logger.info("✅ 情感分析模型已加载到内存")
        except Exception as e:
            logger.warning(f"⚠️ 情感分析模型后台加载失败: {e}（将在首次调用时重试）")
    threading.Thread(target=_preload_sentiment, daemon=True).start()

    yield
    logger.info("👋 聊天机器人服务已关闭")


app = FastAPI(
    title="聊天机器人",
    description="基于 Claude API 的智能对话机器人（支持 RAG 知识库）",
    version="2.0.0",
    lifespan=lifespan,
)

# 挂载静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")

# 模板
templates = Jinja2Templates(directory="templates")

# ── 请求/响应模型 ──


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    use_rag: bool = Field(default=False, description="是否使用 RAG 知识库")


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    sources: list[dict] = Field(default_factory=list)


class KBFileInfo(BaseModel):
    name: str
    size: int
    type: str


class KBStatus(BaseModel):
    ready: bool
    file_count: int
    chunk_count: int
    supported_types: list[str]


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class SentimentResponse(BaseModel):
    sentiment: str
    emoji: str
    confidence: float
    scores: dict = Field(default_factory=dict)


# ── 页面路由 ──


@app.get("/", response_class=HTMLResponse)
async def chat_page(request: Request):
    """渲染聊天页面"""
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "title": "AI 聊天机器人 · RAG 知识库",
        },
    )

# ── 聊天 API ──


async def _stream_with_rag(session_id: str, message: str):
    """
    RAG 模式流式响应生成器

    先发送来源信息，再流式输出回答
    SSE 格式:
        data: {"type": "sources", "data": [...]}
        data: 文本块
        ...
        data: [DONE]
    """
    rag = get_rag_service()
    sentiment = sentiment_service.analyze(message)

    # 记忆提取
    memory_service.extract_user_info(session_id, message)
    memory_context = memory_service.format_memory(session_id)

    # 混合检索（BM25 + 向量 + RRF）+ Cross-Encoder 精排，一次检索同时拿到来源与增强提示词
    enhanced_prompt, context_list = rag.build_rag_context(message)

    if context_list:
        # 发送来源信息（含向量分 / BM25 分 / RRF 融合分 / 重排分）
        sources_data = json.dumps({
            "type": "sources",
            "data": context_list,
        }, ensure_ascii=False)
        yield f"data: {sources_data}\n\n"

        if enhanced_prompt:
            # 追加记忆上下文
            if memory_context:
                enhanced_prompt += f"\n\n## 关于用户\n{memory_context}"

            # 追加情感上下文
            if sentiment.get("sentiment") and sentiment["confidence"] >= 0.5:
                emoji = sentiment.get("emoji", "")
                sentiment_name = sentiment["sentiment"]
                confidence = sentiment["confidence"]
                response_guide = (
                    "用户当前情绪低落，请用温暖耐心的语气回应，多给予理解和安慰"
                    if sentiment_name == "消极"
                    else "用户心情不错，可以更热情活泼地回应，分享用户的喜悦"
                )
                enhanced_prompt += (
                    f"\n\n## 用户当前状态\n"
                    f"情绪识别: {sentiment_name} {emoji} (可信度 {confidence:.0%})\n"
                    f"回应建议: {response_guide}"
                )

            conversation = chat_service.get_or_create_conversation(session_id)
            conversation.add_user_message(message)
            conversation.trim_history()

            async with chat_service.client.messages.stream(
                model=chat_service.model,
                system=enhanced_prompt,
                messages=conversation.to_api_messages(),
                max_tokens=4096,
            ) as stream:
                full_response = ""
                async for text in stream.text_stream:
                    full_response += text
                    yield f"data: {text}\n\n"

            conversation.add_assistant_message(full_response)
            return

    # 无知识库结果 → 走普通对话（携带情感和记忆信息）
    logger.info("RAG 未检索到相关内容，使用普通对话")
    conversation = chat_service.get_or_create_conversation(session_id)
    conversation.add_user_message(message)
    conversation.trim_history()

    system = chat_service._build_system_prompt(session_id, sentiment, memory_context)

    async with chat_service.client.messages.stream(
        model=chat_service.model,
        system=system,
        messages=conversation.to_api_messages(),
        max_tokens=4096,
    ) as stream:
        full_response = ""
        async for text in stream.text_stream:
            full_response += text
            yield f"data: {text}\n\n"

    conversation.add_assistant_message(full_response)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """
    发送消息并获取完整回复（非流式）

    当 use_rag=True 时，自动检索知识库增强回答
    """
    try:
        # 情感分析
        sentiment = sentiment_service.analyze(req.message)

        # 记忆提取
        memory_service.extract_user_info(req.session_id, req.message)
        memory_context = memory_service.format_memory(req.session_id)

        if req.use_rag:
            rag = get_rag_service()
            if rag is None or not rag.vector_store.is_ready:
                raise HTTPException(
                    status_code=400,
                    detail="知识库为空，请先上传文档后再使用 RAG 模式",
                )
            system_prompt, context_list = rag.build_rag_context(req.message)

            if system_prompt:
                # 追加记忆上下文
                if memory_context:
                    system_prompt += f"\n\n## 关于用户\n{memory_context}"

                # 追加情感上下文
                if sentiment.get("sentiment") and sentiment["confidence"] >= 0.5:
                    emoji = sentiment.get("emoji", "")
                    sentiment_name = sentiment["sentiment"]
                    confidence = sentiment["confidence"]
                    response_guide = (
                        "用户当前情绪低落，请用温暖耐心的语气回应，多给予理解和安慰"
                        if sentiment_name == "消极"
                        else "用户心情不错，可以更热情活泼地回应，分享用户的喜悦"
                    )
                    system_prompt += (
                        f"\n\n## 用户当前状态\n"
                        f"情绪识别: {sentiment_name} {emoji} (可信度 {confidence:.0%})\n"
                        f"回应建议: {response_guide}"
                    )

                conversation = chat_service.get_or_create_conversation(req.session_id)
                conversation.add_user_message(req.message)
                conversation.trim_history()

                response = await chat_service.client.messages.create(
                    model=chat_service.model,
                    system=system_prompt,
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
                return ChatResponse(
                    reply=reply,
                    session_id=req.session_id,
                    sources=context_list,
                )

        # 普通对话（情感、记忆已在上面处理）
        reply = await chat_service.send_message(
            session_id=req.session_id,
            content=req.message,
            sentiment=sentiment,
            memory_context=memory_context,
        )
        return ChatResponse(reply=reply, session_id=req.session_id)

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"API 调用失败: {e}")
        raise HTTPException(status_code=500, detail=f"AI 服务调用失败: {str(e)}")


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    发送消息并以 SSE 流式返回回复

    当 use_rag=True 时，先发送来源信息，再流式输出回答
    """
    try:
        if req.use_rag:
            rag = get_rag_service()
            if rag is None or not rag.vector_store.is_ready:
                raise HTTPException(
                    status_code=400,
                    detail="知识库为空，请先上传文档后再使用 RAG 模式",
                )

            async def rag_event_stream():
                yield f"data: {{\"session_id\": \"{req.session_id}\"}}\n\n"
                async for chunk in _stream_with_rag(req.session_id, req.message):
                    yield chunk
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                rag_event_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )
        else:
            # 普通流式
            sentiment = sentiment_service.analyze(req.message)

            # 记忆提取
            memory_service.extract_user_info(req.session_id, req.message)
            memory_context = memory_service.format_memory(req.session_id)

            async def normal_event_stream():
                yield f"data: {{\"session_id\": \"{req.session_id}\"}}\n\n"

                async for chunk in chat_service.send_message_stream(
                    session_id=req.session_id,
                    content=req.message,
                    sentiment=sentiment,
                    memory_context=memory_context,
                ):
                    yield f"data: {chunk}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(
                normal_event_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"流式 API 调用失败: {e}")
        raise HTTPException(status_code=500, detail=f"AI 服务调用失败: {str(e)}")


# ── 人格设定 API ──


class PersonalityRequest(BaseModel):
    session_id: str = Field(..., description="会话 ID")
    personality: str = Field(..., description="人格名称")


@app.get("/api/personalities")
async def list_personalities():
    """获取所有人格选项"""
    return {"personalities": settings.get_personalities()}


@app.post("/api/personality")
async def set_personality(req: PersonalityRequest):
    """
    设置会话的人格

    每个 session 可以独立设置人格，不影响其他会话
    """
    personalities = settings.get_personalities()
    if req.personality not in personalities:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的人格 '{req.personality}'。可选: {', '.join(personalities.keys())}",
        )
    # 切换人格时清空对话历史，相当于换一个人对话
    chat_service.set_personality(req.session_id, req.personality)
    chat_service.delete_conversation(req.session_id)
    logger.info(f"🔄 切换人格为「{req.personality}」，已清空对话历史")
    return {
        "status": "ok",
        "session_id": req.session_id,
        "personality": req.personality,
        "name": personalities[req.personality]["name"],
        "emoji": personalities[req.personality]["emoji"],
        "history_cleared": True,
    }


@app.get("/api/personality/{session_id}")
async def get_personality(session_id: str):
    """获取会话的当前人格"""
    current = chat_service.get_personality(session_id)
    if current:
        return {"personality": current}
    return {"personality": settings.personality}


# ── 情感分析 API ──


@app.post("/api/sentiment", response_model=SentimentResponse)
async def analyze_sentiment(req: SentimentRequest):
    """
    分析文本情感

    返回情感分类（积极/消极）及置信度
    """
    try:
        result = sentiment_service.analyze(req.text)
        return SentimentResponse(
            sentiment=result["sentiment"],
            emoji=result["emoji"],
            confidence=result["confidence"],
            scores=result.get("scores", {}),
        )
    except Exception as e:
        logger.error(f"情感分析失败: {e}")
        raise HTTPException(status_code=500, detail=f"情感分析失败: {str(e)}")


# ── 对话管理 ──


@app.post("/api/conversation/new")
async def new_conversation():
    """创建新的对话会话"""
    session_id = str(uuid.uuid4())
    chat_service.get_or_create_conversation(session_id)
    return JSONResponse(content={"session_id": session_id})


@app.delete("/api/conversation/{session_id}")
async def delete_conversation(session_id: str):
    """删除指定对话"""
    if chat_service.delete_conversation(session_id):
        return JSONResponse(content={"status": "deleted"})
    raise HTTPException(status_code=404, detail="对话不存在")


# ── 知识库 API ──


KB_MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB
KB_ALLOWED_EXTENSIONS = {".txt", ".md", ".pdf", ".csv"}


@app.post("/api/knowledge/upload")
async def upload_knowledge_file(file: UploadFile = File(...)):
    """
    上传知识库文件

    支持: .txt, .md, .pdf, .csv
    大小限制: 20MB
    """
    rag = get_rag_service()
    if rag is None:
        raise HTTPException(status_code=503, detail="知识库服务未初始化")

    # 校验文件类型
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in KB_ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件类型 '{ext}'。支持: {', '.join(KB_ALLOWED_EXTENSIONS)}",
        )

    # 校验文件大小
    content = await file.read()
    if len(content) > KB_MAX_FILE_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"文件过大（最大 {KB_MAX_FILE_SIZE // 1024 // 1024}MB）",
        )

    # 保存文件
    file_path = os.path.join(rag.upload_dir, file.filename)
    with open(file_path, "wb") as f:
        f.write(content)

    logger.info(f"文件已保存: {file.filename} ({len(content)} bytes)")

    # 摄入到向量索引
    try:
        chunk_count = rag.ingest_file(file.filename)
    except Exception as e:
        # 摄入失败，删除已保存的文件
        os.remove(file_path)
        logger.error(f"摄入文件失败: {e}")
        raise HTTPException(status_code=500, detail=f"处理文件失败: {str(e)}")

    return {
        "filename": file.filename,
        "size": len(content),
        "chunks": chunk_count,
        "message": f"文件 '{file.filename}' 已上传并索引（{chunk_count} 个文本块）",
    }


@app.get("/api/knowledge/files")
async def list_knowledge_files():
    """列出知识库中的所有文件"""
    rag = get_rag_service()
    if rag is None:
        raise HTTPException(status_code=503, detail="知识库服务未初始化")
    return {"files": rag.list_files()}


@app.delete("/api/knowledge/files/{filename:path}")
async def delete_knowledge_file(filename: str):
    """删除知识库文件（同时重建索引）"""
    rag = get_rag_service()
    if rag is None:
        raise HTTPException(status_code=503, detail="知识库服务未初始化")

    if not rag.delete_file(filename):
        raise HTTPException(status_code=404, detail=f"文件 '{filename}' 不存在")

    # 重建索引
    result = rag.ingest_all_files()
    logger.info(f"已删除 '{filename}'，知识库重建完成: {result}")

    return {
        "status": "deleted",
        "message": f"文件 '{filename}' 已删除，知识库已重建",
        **result,
    }


@app.post("/api/knowledge/rebuild")
async def rebuild_knowledge_index():
    """重建知识库向量索引"""
    rag = get_rag_service()
    if rag is None:
        raise HTTPException(status_code=503, detail="知识库服务未初始化")

    result = rag.ingest_all_files()
    logger.info(f"知识库重建完成: {result}")

    return {
        "status": "ok",
        "message": f"知识库重建完成，共处理 {result['files_processed']} 个文件，{result['total_chunks']} 个文本块",
        **result,
    }


@app.get("/api/knowledge/status")
async def knowledge_status():
    """知识库状态"""
    rag = get_rag_service()
    if rag is None:
        raise HTTPException(status_code=503, detail="知识库服务未初始化")
    return rag.status


@app.get("/api/knowledge/retrieve")
async def debug_retrieve(q: str, k: int = 4):
    """
    检索调试接口：返回混合检索（BM25 + 向量 + RRF）与重排各阶段的分数

    用于排查召回质量：能直观看到某个文档块是被哪一路召回、融合排名多少、重排后是否上升。
    """
    rag = get_rag_service()
    if rag is None:
        raise HTTPException(status_code=503, detail="知识库服务未初始化")
    if not q.strip():
        raise HTTPException(status_code=400, detail="查询词不能为空")
    hits = rag.search(q, k=k)
    return {"query": q, "count": len(hits), "hits": hits}

# ── 服务状态 ──


@app.get("/api/status")
async def status():
    """检查服务状态"""
    rag = get_rag_service()
    kb_status = rag.status if rag else None
    return {
        "status": "ok",
        "api_configured": settings.is_api_key_set,
        "model": settings.claude_model,
        "personality": settings.personality,
        "active_sessions": len(chat_service.list_sessions()),
        "memory_sessions": memory_service.active_sessions,
        "sentiment_model": {
            "loaded": sentiment_service.is_loaded,
            "path": settings.sentiment_model_path,
        },
        "knowledge_base": {
            "ready": kb_status["ready"] if kb_status else False,
            "retrieval": kb_status["retrieval"] if kb_status else None,
            "rerank": kb_status["rerank"] if kb_status else None,
        },
    }


# ── 直接启动 ──

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )
