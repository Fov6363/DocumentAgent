import asyncio
import time
import logging
from typing import Dict, Any, Optional, List, AsyncIterator, Union
from contextlib import asynccontextmanager

from ..vector_stores.vector_manager import VectorStoreManager
from .base import BaseQAGenerator, QARequest, QAResponse, QAContext, QAStatus
from .openai_generator import OpenAIQAGenerator
from .deepseek_generator import DeepSeekQAGenerator
from .answer_evaluator import AnswerEvaluator, AnswerQuality
from .prompt_templates import PromptType, PromptTemplateFactory

logger = logging.getLogger(__name__)


class QAManager:
    """问答管理器 - 统一的问答接口"""

    def __init__(self,
                 vector_manager: VectorStoreManager,
                 qa_generator: BaseQAGenerator,
                 answer_evaluator: Optional[AnswerEvaluator] = None,
                 default_retrieval_k: int = 5,
                 similarity_threshold: float = 0.0,
                 enable_evaluation: bool = True):
        """
        初始化QA管理器

        Args:
            vector_manager: 向量存储管理器
            qa_generator: 问答生成器
            answer_evaluator: 答案评估器
            default_retrieval_k: 默认检索数量
            similarity_threshold: 相似度阈值
            enable_evaluation: 是否启用答案评估
        """
        self.vector_manager = vector_manager
        self.qa_generator = qa_generator
        self.answer_evaluator = answer_evaluator or AnswerEvaluator()
        self.default_retrieval_k = default_retrieval_k
        self.similarity_threshold = similarity_threshold
        self.enable_evaluation = enable_evaluation

        # 统计信息
        self.stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "average_response_time": 0.0,
            "average_confidence": 0.0
        }

        self._initialized = False

    @classmethod
    async def create_openai_manager(cls,
                                  vector_manager: VectorStoreManager,
                                  openai_api_key: str,
                                  model: str = "gpt-3.5-turbo",
                                  base_url: Optional[str] = None,
                                  **kwargs) -> 'QAManager':
        """创建基于OpenAI的QA管理器"""
        qa_generator = OpenAIQAGenerator(
            api_key=openai_api_key,
            model=model,
            base_url=base_url,
            **kwargs.get('generator_config', {})
        )

        answer_evaluator = AnswerEvaluator(
            **kwargs.get('evaluator_config', {})
        )

        manager = cls(
            vector_manager=vector_manager,
            qa_generator=qa_generator,
            answer_evaluator=answer_evaluator,
            **kwargs.get('manager_config', {})
        )

        await manager.initialize()
        return manager

    @classmethod
    async def create_deepseek_manager(cls,
                                    vector_manager: VectorStoreManager,
                                    deepseek_api_key: str,
                                    model: str = "deepseek-chat",
                                    **kwargs) -> 'QAManager':
        """创建基于DeepSeek的QA管理器"""
        qa_generator = DeepSeekQAGenerator(
            api_key=deepseek_api_key,
            model=model,
            **kwargs.get('generator_config', {})
        )

        answer_evaluator = AnswerEvaluator(
            **kwargs.get('evaluator_config', {})
        )

        manager = cls(
            vector_manager=vector_manager,
            qa_generator=qa_generator,
            answer_evaluator=answer_evaluator,
            **kwargs.get('manager_config', {})
        )

        await manager.initialize()
        return manager

    async def initialize(self) -> None:
        """初始化管理器"""
        if self._initialized:
            return

        # 确保向量管理器已初始化
        if not self.vector_manager._initialized:
            await self.vector_manager.initialize()

        # 初始化QA生成器
        await self.qa_generator.initialize()

        self._initialized = True
        logger.info("QA Manager initialized successfully")

    async def ask_question(self,
                          question: str,
                          user_id: Optional[str] = None,
                          session_id: Optional[str] = None,
                          **kwargs) -> QAResponse:
        """
        提问接口

        Args:
            question: 用户问题
            user_id: 用户ID
            session_id: 会话ID
            **kwargs: 其他参数

        Returns:
            问答响应
        """
        # 创建请求对象
        request = QARequest(
            question=question,
            user_id=user_id,
            session_id=session_id,
            **kwargs
        )

        return await self.answer_question(request)

    async def answer_question(self, request: QARequest) -> QAResponse:
        """
        回答问题

        Args:
            request: 问答请求

        Returns:
            问答响应
        """
        start_time = time.time()
        self.stats["total_requests"] += 1

        try:
            # 检索相关文档
            context = await self._retrieve_context(request)

            # 生成答案
            response = await self.qa_generator.generate_answer(request, context)

            # 更新统计信息
            if response.is_successful():
                self.stats["successful_requests"] += 1

                # 答案质量评估
                if self.enable_evaluation:
                    try:
                        quality = await self.answer_evaluator.evaluate_answer(
                            request, response, context
                        )
                        response.metadata = response.metadata or {}
                        response.metadata["quality_evaluation"] = quality.to_dict()

                        # 更新置信度分数
                        if not response.confidence_score:
                            response.confidence_score = quality.overall_score

                    except Exception as e:
                        logger.warning(f"Answer evaluation failed: {e}")

            else:
                self.stats["failed_requests"] += 1

            # 更新响应时间统计
            processing_time = time.time() - start_time
            if not response.processing_time:
                response.processing_time = processing_time

            self._update_stats(response)

            return response

        except Exception as e:
            self.stats["failed_requests"] += 1
            processing_time = time.time() - start_time

            logger.error(f"Error answering question: {e}")

            return QAResponse(
                request_id=request.request_id,
                answer="",
                context=QAContext(retrieved_documents=[]),
                status=QAStatus.FAILED,
                processing_time=processing_time,
                error_message=str(e)
            )

    async def answer_question_stream(self,
                                   request: QARequest) -> AsyncIterator[str]:
        """
        流式回答问题

        Args:
            request: 问答请求

        Yields:
            答案片段
        """
        try:
            # 检索相关文档
            context = await self._retrieve_context(request)

            # 流式生成答案
            async for chunk in self.qa_generator.generate_answer_stream(request, context):
                yield chunk

        except Exception as e:
            logger.error(f"Error in stream answering: {e}")
            yield f"Error: {str(e)}"

    async def _retrieve_context(self, request: QARequest) -> QAContext:
        """检索相关文档上下文"""
        try:
            # 执行向量检索
            k = getattr(request, 'max_results', self.default_retrieval_k)
            results = await self.vector_manager.search(
                query=request.question,
                k=k,
                filter_metadata=request.context_filter,
                similarity_threshold=self.similarity_threshold
            )

            # 获取查询向量（可选）
            query_embedding = None
            try:
                query_embedding = await self.vector_manager.embedding_manager.embed_document(
                    request.question
                )
            except Exception as e:
                logger.warning(f"Failed to get query embedding: {e}")

            return QAContext(
                retrieved_documents=results,
                query_embedding=query_embedding,
                metadata={
                    "retrieval_k": k,
                    "similarity_threshold": self.similarity_threshold,
                    "filter": request.context_filter
                }
            )

        except Exception as e:
            logger.error(f"Error retrieving context: {e}")
            return QAContext(
                retrieved_documents=[],
                metadata={"error": str(e)}
            )

    async def batch_answer_questions(self,
                                   requests: List[QARequest],
                                   max_concurrent: int = 5) -> List[QAResponse]:
        """
        批量回答问题

        Args:
            requests: 问答请求列表
            max_concurrent: 最大并发数

        Returns:
            问答响应列表
        """
        semaphore = asyncio.Semaphore(max_concurrent)

        async def _answer_with_semaphore(request: QARequest) -> QAResponse:
            async with semaphore:
                return await self.answer_question(request)

        tasks = [_answer_with_semaphore(request) for request in requests]
        responses = await asyncio.gather(*tasks, return_exceptions=True)

        # 处理异常结果
        final_responses = []
        for i, response in enumerate(responses):
            if isinstance(response, Exception):
                final_responses.append(QAResponse(
                    request_id=requests[i].request_id,
                    answer="",
                    context=QAContext(retrieved_documents=[]),
                    status=QAStatus.FAILED,
                    error_message=str(response)
                ))
            else:
                final_responses.append(response)

        return final_responses

    async def evaluate_answer_quality(self,
                                    request: QARequest,
                                    response: QAResponse,
                                    context: Optional[QAContext] = None) -> AnswerQuality:
        """
        评估答案质量

        Args:
            request: 原始请求
            response: 生成的响应
            context: 问答上下文（如果未提供，会重新检索）

        Returns:
            答案质量评估结果
        """
        if context is None:
            context = await self._retrieve_context(request)

        return await self.answer_evaluator.evaluate_answer(request, response, context)

    async def get_similar_questions(self,
                                  question: str,
                                  k: int = 5) -> List[Dict[str, Any]]:
        """
        获取相似问题（基于历史记录）

        Args:
            question: 输入问题
            k: 返回数量

        Returns:
            相似问题列表
        """
        try:
            # 搜索相似的文档片段
            results = await self.vector_manager.search(
                query=question,
                k=k * 2,  # 多搜索一些以便过滤
                similarity_threshold=0.5
            )

            similar_questions = []
            seen_questions = set()

            for result in results:
                # 假设文档的metadata中包含原始问题
                original_question = result.document.metadata.get("original_question")
                if (original_question and
                    original_question not in seen_questions and
                    len(similar_questions) < k):

                    similar_questions.append({
                        "question": original_question,
                        "similarity": result.similarity_score,
                        "answer_preview": result.document.content[:200] + "..."
                    })
                    seen_questions.add(original_question)

            return similar_questions

        except Exception as e:
            logger.error(f"Error getting similar questions: {e}")
            return []

    async def update_qa_generator(self, generator: BaseQAGenerator) -> None:
        """更新QA生成器"""
        await generator.initialize()
        self.qa_generator = generator
        logger.info("QA generator updated successfully")

    async def update_vector_manager(self, vector_manager: VectorStoreManager) -> None:
        """更新向量管理器"""
        if not vector_manager._initialized:
            await vector_manager.initialize()
        self.vector_manager = vector_manager
        logger.info("Vector manager updated successfully")

    def _update_stats(self, response: QAResponse) -> None:
        """更新统计信息"""
        if response.processing_time:
            # 更新平均响应时间
            current_avg = self.stats["average_response_time"]
            total_requests = self.stats["total_requests"]
            self.stats["average_response_time"] = (
                (current_avg * (total_requests - 1) + response.processing_time) / total_requests
            )

        if response.confidence_score:
            # 更新平均置信度
            current_avg = self.stats["average_confidence"]
            successful_requests = self.stats["successful_requests"]
            if successful_requests > 0:
                self.stats["average_confidence"] = (
                    (current_avg * (successful_requests - 1) + response.confidence_score) / successful_requests
                )

    async def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = self.stats.copy()

        # 计算成功率
        total = stats["total_requests"]
        if total > 0:
            stats["success_rate"] = stats["successful_requests"] / total
            stats["failure_rate"] = stats["failed_requests"] / total
        else:
            stats["success_rate"] = 0.0
            stats["failure_rate"] = 0.0

        # 添加组件状态
        stats["vector_manager_status"] = await self.vector_manager.health_check()
        stats["qa_generator_status"] = await self.qa_generator.health_check()

        return stats

    async def reset_stats(self) -> None:
        """重置统计信息"""
        self.stats = {
            "total_requests": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "average_response_time": 0.0,
            "average_confidence": 0.0
        }

    async def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        try:
            # 检查各个组件
            vector_health = await self.vector_manager.health_check()
            generator_health = await self.qa_generator.health_check()

            # 检查整体状态
            overall_healthy = (
                self._initialized and
                vector_health.get("status") == "healthy" and
                generator_health.get("status") == "healthy"
            )

            return {
                "status": "healthy" if overall_healthy else "unhealthy",
                "initialized": self._initialized,
                "vector_manager": vector_health,
                "qa_generator": generator_health,
                "answer_evaluator": {
                    "status": "healthy",
                    "enabled": self.enable_evaluation
                },
                "stats": await self.get_stats()
            }

        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e)
            }

    @asynccontextmanager
    async def session_context(self, session_id: str):
        """会话上下文管理器（用于未来扩展对话记忆功能）"""
        # TODO: 实现会话状态管理
        try:
            logger.info(f"Starting session: {session_id}")
            yield self
        finally:
            logger.info(f"Ending session: {session_id}")

    async def clear_cache(self) -> None:
        """清理缓存（如果有的话）"""
        # TODO: 实现缓存清理逻辑
        logger.info("Cache cleared")

    async def export_conversation_history(self,
                                        session_id: Optional[str] = None,
                                        user_id: Optional[str] = None,
                                        format: str = "json") -> Dict[str, Any]:
        """
        导出对话历史（预留接口）

        Args:
            session_id: 会话ID
            user_id: 用户ID
            format: 导出格式

        Returns:
            导出的对话数据
        """
        # TODO: 实现对话历史导出功能
        return {
            "session_id": session_id,
            "user_id": user_id,
            "format": format,
            "conversations": [],
            "exported_at": time.time()
        }

    def __repr__(self) -> str:
        return f"QAManager(generator={self.qa_generator.__class__.__name__}, initialized={self._initialized})"