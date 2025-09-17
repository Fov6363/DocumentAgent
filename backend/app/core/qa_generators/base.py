from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
import uuid

# 支持流式输出的类型提示
try:
    from typing import AsyncIterator
except ImportError:
    # Python 3.8 兼容性
    from typing_extensions import AsyncIterator

from ..vector_stores.base import SearchResult


class QAStatus(Enum):
    """问答状态"""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class QAContext:
    """问答上下文"""
    retrieved_documents: List[SearchResult]  # 检索到的文档片段
    query_embedding: Optional[List[float]] = None  # 问题向量
    metadata: Optional[Dict[str, Any]] = None  # 额外的上下文信息

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

    def get_context_texts(self) -> List[str]:
        """获取上下文文本列表"""
        return [result.document.content for result in self.retrieved_documents]

    def get_sources(self) -> List[str]:
        """获取文档来源列表"""
        sources = []
        for result in self.retrieved_documents:
            source = result.document.source or "未知来源"
            if source not in sources:
                sources.append(source)
        return sources


@dataclass
class QARequest:
    """问答请求"""
    question: str                                    # 用户问题
    user_id: Optional[str] = None                   # 用户ID
    session_id: Optional[str] = None                # 会话ID
    context_filter: Optional[Dict[str, Any]] = None # 上下文过滤条件
    max_context_length: int = 4000                  # 最大上下文长度
    temperature: float = 0.7                        # 生成温度
    max_tokens: int = 1000                          # 最大生成token数
    stream: bool = False                            # 是否流式输出
    include_sources: bool = True                    # 是否包含来源信息
    language: str = "zh"                            # 回答语言
    additional_context: Optional[str] = None        # 额外上下文
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "request_id": self.request_id,
            "question": self.question,
            "user_id": self.user_id,
            "session_id": self.session_id,
            "context_filter": self.context_filter,
            "max_context_length": self.max_context_length,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": self.stream,
            "include_sources": self.include_sources,
            "language": self.language,
            "additional_context": self.additional_context,
            "created_at": self.created_at.isoformat()
        }


@dataclass
class QAResponse:
    """问答响应"""
    request_id: str                          # 请求ID
    answer: str                              # 生成的答案
    context: QAContext                       # 使用的上下文
    status: QAStatus = QAStatus.COMPLETED    # 响应状态
    confidence_score: Optional[float] = None # 置信度分数
    processing_time: Optional[float] = None  # 处理时间(秒)
    token_usage: Optional[Dict[str, int]] = None  # token使用统计
    sources: List[str] = field(default_factory=list)  # 参考来源
    metadata: Optional[Dict[str, Any]] = None # 额外元数据
    error_message: Optional[str] = None      # 错误信息
    created_at: datetime = field(default_factory=datetime.now)

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if not self.sources and self.context:
            self.sources = self.context.get_sources()

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "request_id": self.request_id,
            "answer": self.answer,
            "status": self.status.value,
            "confidence_score": self.confidence_score,
            "processing_time": self.processing_time,
            "token_usage": self.token_usage,
            "sources": self.sources,
            "metadata": self.metadata,
            "error_message": self.error_message,
            "created_at": self.created_at.isoformat(),
            "retrieved_documents_count": len(self.context.retrieved_documents) if self.context else 0
        }

    def is_successful(self) -> bool:
        """判断是否成功"""
        return self.status == QAStatus.COMPLETED and not self.error_message


class BaseQAGenerator(ABC):
    """问答生成器基础抽象类"""

    def __init__(self, **kwargs):
        self.config = kwargs
        self._initialized = False

    @abstractmethod
    async def initialize(self) -> None:
        """初始化生成器"""
        pass

    @abstractmethod
    async def generate_answer(self,
                            request: QARequest,
                            context: QAContext) -> QAResponse:
        """
        生成答案

        Args:
            request: 问答请求
            context: 问答上下文

        Returns:
            问答响应
        """
        pass

    @abstractmethod
    async def generate_answer_stream(self,
                                   request: QARequest,
                                   context: QAContext) -> AsyncIterator[str]:
        """
        流式生成答案

        Args:
            request: 问答请求
            context: 问答上下文

        Yields:
            答案片段
        """
        pass

    async def validate_request(self, request: QARequest) -> bool:
        """
        验证请求有效性

        Args:
            request: 问答请求

        Returns:
            是否有效
        """
        if not request.question or not request.question.strip():
            return False

        if request.max_context_length <= 0:
            return False

        if request.max_tokens <= 0:
            return False

        if not 0.0 <= request.temperature <= 2.0:
            return False

        return True

    async def prepare_context(self, context: QAContext, max_length: int) -> str:
        """
        准备上下文文本

        Args:
            context: 问答上下文
            max_length: 最大长度

        Returns:
            格式化的上下文文本
        """
        if not context.retrieved_documents:
            return ""

        context_texts = []
        current_length = 0

        for i, result in enumerate(context.retrieved_documents):
            content = result.document.content.strip()
            content_length = len(content)

            if current_length + content_length > max_length and context_texts:
                break

            # 添加文档片段标识
            formatted_content = f"[文档片段 {i+1}]\n{content}\n"
            context_texts.append(formatted_content)
            current_length += len(formatted_content)

        return "\n".join(context_texts)

    async def get_provider_info(self) -> Dict[str, Any]:
        """获取提供者信息"""
        return {
            "provider": self.__class__.__name__,
            "config": self.config,
            "initialized": self._initialized
        }

    async def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        return {
            "status": "healthy" if self._initialized else "not_initialized",
            "provider": self.__class__.__name__
        }