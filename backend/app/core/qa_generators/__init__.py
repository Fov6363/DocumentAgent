"""
问答生成模块

提供基于文档检索的问答功能，支持：
- 问题向量化和相关文档片段检索
- LLM调用和回答生成
- prompt模板设计
- 答案质量评估
"""

from .base import BaseQAGenerator, QARequest, QAResponse, QAContext
from .openai_generator import OpenAIQAGenerator
from .deepseek_generator import DeepSeekQAGenerator
from .prompt_templates import PromptTemplate, DefaultPromptTemplate, PromptType
from .answer_evaluator import AnswerEvaluator, AnswerQuality
from .qa_manager import QAManager

__all__ = [
    "BaseQAGenerator",
    "QARequest",
    "QAResponse",
    "QAContext",
    "OpenAIQAGenerator",
    "DeepSeekQAGenerator",
    "PromptTemplate",
    "DefaultPromptTemplate",
    "PromptType",
    "AnswerEvaluator",
    "AnswerQuality",
    "QAManager",
]