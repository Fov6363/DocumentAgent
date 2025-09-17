import asyncio
import time
import logging
from typing import Dict, Any, Optional, AsyncIterator, List
from dataclasses import asdict

import openai
from openai import AsyncOpenAI

from .base import BaseQAGenerator, QARequest, QAResponse, QAContext, QAStatus
from .prompt_templates import PromptTemplateFactory, PromptType, DefaultPromptTemplate

logger = logging.getLogger(__name__)


class OpenAIQAGenerator(BaseQAGenerator):
    """基于OpenAI兼容API的问答生成器（支持OpenAI、DeepSeek等）"""

    def __init__(self,
                 api_key: str,
                 model: str = "gpt-3.5-turbo",
                 base_url: Optional[str] = None,
                 organization: Optional[str] = None,
                 timeout: float = 60.0,
                 max_retries: int = 3,
                 **kwargs):
        super().__init__(**kwargs)
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.organization = organization
        self.timeout = timeout
        self.max_retries = max_retries

        self.client: Optional[AsyncOpenAI] = None
        self.prompt_template = DefaultPromptTemplate()

    async def initialize(self) -> None:
        """初始化OpenAI客户端"""
        if self._initialized:
            return

        try:
            # 创建异步客户端
            client_kwargs = {
                "api_key": self.api_key,
                "timeout": self.timeout,
                "max_retries": self.max_retries
            }

            if self.base_url:
                client_kwargs["base_url"] = self.base_url
            if self.organization:
                client_kwargs["organization"] = self.organization

            self.client = AsyncOpenAI(**client_kwargs)

            # 测试连接
            test_response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=5
            )

            self._initialized = True
            logger.info(f"OpenAI QA Generator initialized with model: {self.model}")

        except Exception as e:
            logger.error(f"Failed to initialize OpenAI QA Generator: {e}")
            raise

    async def generate_answer(self,
                            request: QARequest,
                            context: QAContext) -> QAResponse:
        """生成答案"""
        start_time = time.time()

        if not self._initialized:
            await self.initialize()

        # 验证请求
        if not await self.validate_request(request):
            return QAResponse(
                request_id=request.request_id,
                answer="",
                context=context,
                status=QAStatus.FAILED,
                error_message="Invalid request parameters"
            )

        try:
            # 设置prompt模板
            template_type = self._determine_prompt_type(request)
            self.prompt_template = PromptTemplateFactory.create_template(
                template_type,
                language=request.language
            )

            # 构建prompt
            system_prompt = self.prompt_template.get_system_prompt()
            user_prompt = self.prompt_template.build_prompt(request, context)

            # 构建消息
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})

            # 调用OpenAI API
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=False
            )

            # 提取响应内容
            answer = response.choices[0].message.content.strip()

            # 计算处理时间
            processing_time = time.time() - start_time

            # 统计token使用
            token_usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }

            # 计算置信度分数（简单实现）
            confidence_score = self._calculate_confidence(answer, context)

            return QAResponse(
                request_id=request.request_id,
                answer=answer,
                context=context,
                status=QAStatus.COMPLETED,
                confidence_score=confidence_score,
                processing_time=processing_time,
                token_usage=token_usage,
                sources=context.get_sources() if request.include_sources else []
            )

        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Error generating answer: {e}")

            return QAResponse(
                request_id=request.request_id,
                answer="",
                context=context,
                status=QAStatus.FAILED,
                processing_time=processing_time,
                error_message=str(e)
            )

    async def generate_answer_stream(self,
                                   request: QARequest,
                                   context: QAContext) -> AsyncIterator[str]:
        """流式生成答案"""
        if not self._initialized:
            await self.initialize()

        # 验证请求
        if not await self.validate_request(request):
            yield "Error: Invalid request parameters"
            return

        try:
            # 设置prompt模板
            template_type = self._determine_prompt_type(request)
            self.prompt_template = PromptTemplateFactory.create_template(
                template_type,
                language=request.language
            )

            # 构建prompt
            system_prompt = self.prompt_template.get_system_prompt()
            user_prompt = self.prompt_template.build_prompt(request, context)

            # 构建消息
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})

            # 流式调用OpenAI API
            stream = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=True
            )

            # 逐步返回内容
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(f"Error in stream generation: {e}")
            yield f"Error: {str(e)}"

    def _determine_prompt_type(self, request: QARequest) -> PromptType:
        """根据请求确定prompt类型"""
        question = request.question.lower()

        # 分析问题类型
        if any(word in question for word in ["总结", "摘要", "概括", "summary", "summarize"]):
            return PromptType.SUMMARIZATION
        elif any(word in question for word in ["分析", "比较", "评估", "analyze", "compare", "evaluate"]):
            return PromptType.ANALYTICAL_QA
        elif request.session_id and any(word in question for word in ["继续", "接下来", "还有", "continue", "next", "more"]):
            return PromptType.CONVERSATIONAL_QA
        else:
            return PromptType.DOCUMENT_QA

    def _calculate_confidence(self, answer: str, context: QAContext) -> float:
        """计算答案置信度分数（简单实现）"""
        if not answer or not context.retrieved_documents:
            return 0.0

        # 基于检索到的文档数量和相似度
        num_docs = len(context.retrieved_documents)
        avg_similarity = sum(r.similarity_score for r in context.retrieved_documents) / num_docs

        # 基于答案长度（过短或过长都降低置信度）
        answer_length = len(answer)
        length_score = 1.0
        if answer_length < 50:
            length_score = answer_length / 50.0
        elif answer_length > 2000:
            length_score = max(0.5, 2000 / answer_length)

        # 基于是否包含不确定的表达
        uncertainty_words = ["不确定", "可能", "也许", "似乎", "uncertain", "maybe", "might", "seems"]
        uncertainty_penalty = 0.1 * sum(1 for word in uncertainty_words if word in answer.lower())

        # 综合计算
        confidence = min(1.0, max(0.0,
            0.4 * avg_similarity +  # 40% 来自检索相似度
            0.3 * min(1.0, num_docs / 3) +  # 30% 来自文档数量
            0.2 * length_score +  # 20% 来自答案长度
            0.1 - uncertainty_penalty  # 10% 基础分数减去不确定性惩罚
        ))

        return round(confidence, 3)

    async def update_model(self, model: str) -> bool:
        """更新使用的模型"""
        try:
            # 测试新模型是否可用
            test_response = await self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "test"}],
                max_tokens=5
            )

            self.model = model
            logger.info(f"Updated model to: {model}")
            return True

        except Exception as e:
            logger.error(f"Failed to update model to {model}: {e}")
            return False

    async def set_prompt_template(self, template_type: PromptType, language: str = "zh"):
        """设置prompt模板"""
        self.prompt_template = PromptTemplateFactory.create_template(template_type, language)

    async def get_available_models(self) -> List[str]:
        """获取可用的模型列表"""
        try:
            models_response = await self.client.models.list()
            return [model.id for model in models_response.data
                   if model.id.startswith(("gpt-", "text-"))]
        except Exception as e:
            logger.error(f"Failed to get available models: {e}")
            return []

    async def get_provider_info(self) -> Dict[str, Any]:
        """获取提供者信息"""
        info = await super().get_provider_info()
        info.update({
            "model": self.model,
            "base_url": self.base_url,
            "timeout": self.timeout,
            "max_retries": self.max_retries,
            "prompt_template_type": self.prompt_template.template_type.value if self.prompt_template else None
        })
        return info

    async def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        base_health = await super().health_check()

        if not self._initialized:
            return base_health

        try:
            # 测试API连接
            test_response = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": "health check"}],
                max_tokens=5
            )

            base_health.update({
                "api_status": "healthy",
                "model": self.model,
                "test_response_id": test_response.id
            })

        except Exception as e:
            base_health.update({
                "api_status": "unhealthy",
                "api_error": str(e)
            })

        return base_health

    def __del__(self):
        """清理资源"""
        if hasattr(self, 'client') and self.client:
            # AsyncOpenAI会自动处理连接清理
            pass