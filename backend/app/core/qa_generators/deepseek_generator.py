import asyncio
import time
import logging
from typing import Dict, Any, Optional, AsyncIterator, List

from .openai_generator import OpenAIQAGenerator
from .base import QARequest, QAResponse, QAContext, QAStatus
from .prompt_templates import PromptTemplateFactory, PromptType, DefaultPromptTemplate

logger = logging.getLogger(__name__)


class DeepSeekQAGenerator(OpenAIQAGenerator):
    """基于DeepSeek API的问答生成器"""

    def __init__(self,
                 api_key: str,
                 model: str = "deepseek-chat",
                 base_url: str = "https://api.deepseek.com/v1",
                 timeout: float = 60.0,
                 max_retries: int = 3,
                 **kwargs):
        """
        初始化DeepSeek问答生成器

        Args:
            api_key: DeepSeek API密钥
            model: 使用的模型名称 (默认: deepseek-chat)
            base_url: DeepSeek API端点 (默认: https://api.deepseek.com/v1)
            timeout: 请求超时时间
            max_retries: 最大重试次数
            **kwargs: 其他参数
        """
        # DeepSeek API兼容OpenAI格式，不需要organization参数
        super().__init__(
            api_key=api_key,
            model=model,
            base_url=base_url,
            organization=None,  # DeepSeek不需要organization
            timeout=timeout,
            max_retries=max_retries,
            **kwargs
        )

        # DeepSeek特定配置
        self.provider_name = "DeepSeek"

    async def initialize(self) -> None:
        """初始化DeepSeek客户端"""
        if self._initialized:
            return

        try:
            # 调用父类初始化方法
            await super().initialize()
            logger.info(f"DeepSeek QA Generator initialized with model: {self.model}")

        except Exception as e:
            logger.error(f"Failed to initialize DeepSeek QA Generator: {e}")
            raise

    async def generate_answer(self,
                            request: QARequest,
                            context: QAContext) -> QAResponse:
        """
        使用DeepSeek生成答案

        Args:
            request: 问答请求
            context: 问答上下文

        Returns:
            问答响应
        """
        try:
            # 调用父类的生成方法
            response = await super().generate_answer(request, context)

            # 添加DeepSeek特定的元数据
            if response.metadata is None:
                response.metadata = {}

            response.metadata.update({
                "provider": self.provider_name,
                "api_endpoint": self.base_url
            })

            return response

        except Exception as e:
            logger.error(f"DeepSeek answer generation failed: {e}")
            # 返回错误响应
            return QAResponse(
                request_id=request.request_id,
                answer="",
                context=context,
                status=QAStatus.FAILED,
                error_message=f"DeepSeek API错误: {str(e)}",
                metadata={"provider": self.provider_name}
            )

    async def generate_answer_stream(self,
                                   request: QARequest,
                                   context: QAContext) -> AsyncIterator[str]:
        """
        使用DeepSeek流式生成答案

        Args:
            request: 问答请求
            context: 问答上下文

        Yields:
            答案片段
        """
        try:
            # 调用父类的流式生成方法
            async for chunk in super().generate_answer_stream(request, context):
                yield chunk

        except Exception as e:
            logger.error(f"DeepSeek stream generation failed: {e}")
            yield f"DeepSeek API错误: {str(e)}"

    def _calculate_confidence(self, answer: str, context: QAContext) -> float:
        """
        计算答案置信度分数（DeepSeek优化版本）

        Args:
            answer: 生成的答案
            context: 问答上下文

        Returns:
            置信度分数 (0-1)
        """
        if not answer or not context.retrieved_documents:
            return 0.0

        # 基于检索到的文档数量和相似度
        num_docs = len(context.retrieved_documents)
        avg_similarity = sum(r.similarity_score for r in context.retrieved_documents) / num_docs

        # 基于答案长度（DeepSeek通常生成较详细的回答）
        answer_length = len(answer)
        length_score = 1.0
        if answer_length < 100:
            length_score = answer_length / 100.0
        elif answer_length > 3000:  # DeepSeek允许更长的回答
            length_score = max(0.6, 3000 / answer_length)

        # 基于是否包含不确定的表达
        uncertainty_words = [
            "不确定", "可能", "也许", "似乎", "大概", "估计",
            "uncertain", "maybe", "might", "seems", "probably"
        ]
        uncertainty_penalty = 0.1 * sum(1 for word in uncertainty_words if word in answer.lower())

        # DeepSeek特有的质量指标
        # 检查答案的结构性和逻辑性
        structure_score = self._evaluate_answer_structure_deepseek(answer)

        # 综合计算（DeepSeek权重调整）
        confidence = min(1.0, max(0.0,
            0.35 * avg_similarity +        # 35% 来自检索相似度
            0.25 * min(1.0, num_docs / 3) + # 25% 来自文档数量
            0.2 * length_score +           # 20% 来自答案长度
            0.15 * structure_score +       # 15% 来自结构性
            0.05 - uncertainty_penalty     # 5% 基础分数减去不确定性惩罚
        ))

        return round(confidence, 3)

    def _evaluate_answer_structure_deepseek(self, answer: str) -> float:
        """评估DeepSeek答案的结构性"""
        structure_score = 0.0

        # 检查分点列表
        if any(pattern in answer for pattern in ['1.', '2.', '3.', '一、', '二、', '三、']):
            structure_score += 0.3

        # 检查段落结构
        paragraphs = answer.split('\n\n')
        if len(paragraphs) >= 2:
            structure_score += 0.3

        # 检查逻辑连接词
        logic_words = ['因此', '所以', '然而', '但是', '另外', '首先', '其次', '最后']
        logic_count = sum(1 for word in logic_words if word in answer)
        structure_score += min(0.4, logic_count * 0.1)

        return min(1.0, structure_score)

    async def get_available_models(self) -> List[str]:
        """获取DeepSeek可用的模型列表"""
        try:
            # DeepSeek的常用模型
            return [
                "deepseek-chat",
                "deepseek-coder",
                "deepseek-reasoner"
            ]
        except Exception as e:
            logger.error(f"Failed to get DeepSeek models: {e}")
            return ["deepseek-chat"]  # 返回默认模型

    async def get_provider_info(self) -> Dict[str, Any]:
        """获取DeepSeek提供者信息"""
        info = await super().get_provider_info()
        info.update({
            "provider": self.provider_name,
            "api_endpoint": self.base_url,
            "supported_models": await self.get_available_models()
        })
        return info

    async def health_check(self) -> Dict[str, Any]:
        """DeepSeek健康检查"""
        base_health = await super().health_check()
        base_health["provider"] = self.provider_name

        if base_health.get("api_status") == "healthy":
            base_health["deepseek_status"] = "healthy"
        else:
            base_health["deepseek_status"] = "unhealthy"

        return base_health

    @classmethod
    async def create_default(cls, api_key: str, **kwargs) -> 'DeepSeekQAGenerator':
        """
        创建默认配置的DeepSeek生成器

        Args:
            api_key: DeepSeek API密钥
            **kwargs: 其他配置参数

        Returns:
            DeepSeek问答生成器实例
        """
        generator = cls(
            api_key=api_key,
            model=kwargs.get('model', 'deepseek-chat'),
            timeout=kwargs.get('timeout', 60.0),
            max_retries=kwargs.get('max_retries', 3)
        )
        await generator.initialize()
        return generator

    def __repr__(self) -> str:
        return f"DeepSeekQAGenerator(model={self.model}, initialized={self._initialized})"