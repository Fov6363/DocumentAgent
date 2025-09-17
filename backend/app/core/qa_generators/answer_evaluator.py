from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum
import re
import math
import logging

from .base import QARequest, QAResponse, QAContext

logger = logging.getLogger(__name__)


class QualityDimension(Enum):
    """答案质量维度"""
    RELEVANCE = "relevance"          # 相关性
    COMPLETENESS = "completeness"    # 完整性
    ACCURACY = "accuracy"            # 准确性
    CLARITY = "clarity"              # 清晰性
    COHERENCE = "coherence"          # 连贯性
    FACTUALITY = "factuality"        # 事实性


@dataclass
class QualityScore:
    """质量分数"""
    dimension: QualityDimension
    score: float  # 0-1 之间
    explanation: str
    evidence: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dimension": self.dimension.value,
            "score": self.score,
            "explanation": self.explanation,
            "evidence": self.evidence
        }


@dataclass
class AnswerQuality:
    """答案质量评估结果"""
    overall_score: float                    # 总体分数 (0-1)
    dimension_scores: List[QualityScore]    # 各维度分数
    strengths: List[str]                    # 优点
    weaknesses: List[str]                   # 缺点
    suggestions: List[str]                  # 改进建议
    confidence: float                       # 评估置信度

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_score": self.overall_score,
            "dimension_scores": [score.to_dict() for score in self.dimension_scores],
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
            "suggestions": self.suggestions,
            "confidence": self.confidence,
            "grade": self.get_grade()
        }

    def get_grade(self) -> str:
        """获取等级评价"""
        if self.overall_score >= 0.9:
            return "优秀"
        elif self.overall_score >= 0.8:
            return "良好"
        elif self.overall_score >= 0.7:
            return "中等"
        elif self.overall_score >= 0.6:
            return "及格"
        else:
            return "需要改进"

    def get_dimension_score(self, dimension: QualityDimension) -> Optional[float]:
        """获取指定维度的分数"""
        for score in self.dimension_scores:
            if score.dimension == dimension:
                return score.score
        return None


class AnswerEvaluator:
    """答案质量评估器"""

    def __init__(self,
                 weights: Optional[Dict[QualityDimension, float]] = None,
                 language: str = "zh"):
        """
        初始化评估器

        Args:
            weights: 各维度权重 (默认均等权重)
            language: 评估语言
        """
        self.language = language

        # 设置默认权重
        self.weights = weights or {
            QualityDimension.RELEVANCE: 0.25,
            QualityDimension.COMPLETENESS: 0.20,
            QualityDimension.ACCURACY: 0.20,
            QualityDimension.CLARITY: 0.15,
            QualityDimension.COHERENCE: 0.10,
            QualityDimension.FACTUALITY: 0.10
        }

        # 验证权重总和为1
        weight_sum = sum(self.weights.values())
        if abs(weight_sum - 1.0) > 0.01:
            logger.warning(f"Weight sum is {weight_sum}, normalizing to 1.0")
            for dim in self.weights:
                self.weights[dim] /= weight_sum

    async def evaluate_answer(self,
                            request: QARequest,
                            response: QAResponse,
                            context: QAContext) -> AnswerQuality:
        """
        评估答案质量

        Args:
            request: 原始请求
            response: 生成的响应
            context: 问答上下文

        Returns:
            答案质量评估结果
        """
        if not response.is_successful():
            return AnswerQuality(
                overall_score=0.0,
                dimension_scores=[],
                strengths=[],
                weaknesses=["答案生成失败"],
                suggestions=["请检查输入参数和系统状态"],
                confidence=1.0
            )

        # 评估各个维度
        dimension_scores = []

        # 相关性评估
        relevance_score = await self._evaluate_relevance(request, response, context)
        dimension_scores.append(relevance_score)

        # 完整性评估
        completeness_score = await self._evaluate_completeness(request, response, context)
        dimension_scores.append(completeness_score)

        # 准确性评估
        accuracy_score = await self._evaluate_accuracy(request, response, context)
        dimension_scores.append(accuracy_score)

        # 清晰性评估
        clarity_score = await self._evaluate_clarity(request, response)
        dimension_scores.append(clarity_score)

        # 连贯性评估
        coherence_score = await self._evaluate_coherence(request, response)
        dimension_scores.append(coherence_score)

        # 事实性评估
        factuality_score = await self._evaluate_factuality(request, response, context)
        dimension_scores.append(factuality_score)

        # 计算总体分数
        overall_score = sum(
            score.score * self.weights[score.dimension]
            for score in dimension_scores
        )

        # 生成优缺点和建议
        strengths, weaknesses, suggestions = await self._generate_feedback(dimension_scores)

        # 计算评估置信度
        confidence = self._calculate_confidence(dimension_scores, context)

        return AnswerQuality(
            overall_score=overall_score,
            dimension_scores=dimension_scores,
            strengths=strengths,
            weaknesses=weaknesses,
            suggestions=suggestions,
            confidence=confidence
        )

    async def _evaluate_relevance(self,
                                request: QARequest,
                                response: QAResponse,
                                context: QAContext) -> QualityScore:
        """评估相关性"""
        question = request.question.lower()
        answer = response.answer.lower()

        # 关键词匹配分析
        question_words = set(re.findall(r'\w+', question))
        answer_words = set(re.findall(r'\w+', answer))

        # 计算词汇重叠度
        common_words = question_words.intersection(answer_words)
        word_overlap_ratio = len(common_words) / max(len(question_words), 1)

        # 分析问题类型和答案匹配度
        question_type_score = self._analyze_question_answer_match(question, answer)

        # 检查是否直接回答问题
        directness_score = self._analyze_answer_directness(question, answer)

        # 综合计算相关性分数
        relevance_score = min(1.0,
            0.4 * word_overlap_ratio +
            0.3 * question_type_score +
            0.3 * directness_score
        )

        explanation = f"词汇重叠度: {word_overlap_ratio:.2f}, 问题匹配度: {question_type_score:.2f}, 直接性: {directness_score:.2f}"

        return QualityScore(
            dimension=QualityDimension.RELEVANCE,
            score=relevance_score,
            explanation=explanation,
            evidence=f"共同关键词: {', '.join(list(common_words)[:5])}" if common_words else "无明显关键词重叠"
        )

    async def _evaluate_completeness(self,
                                   request: QARequest,
                                   response: QAResponse,
                                   context: QAContext) -> QualityScore:
        """评估完整性"""
        answer = response.answer
        question = request.question

        # 分析问题的复杂度
        question_complexity = self._analyze_question_complexity(question)

        # 分析答案长度合理性
        answer_length = len(answer)
        length_score = self._evaluate_answer_length(answer_length, question_complexity)

        # 检查答案结构完整性
        structure_score = self._evaluate_answer_structure(answer)

        # 检查是否覆盖问题的各个方面
        coverage_score = self._evaluate_question_coverage(question, answer)

        # 综合计算完整性分数
        completeness_score = (length_score + structure_score + coverage_score) / 3

        explanation = f"长度适当性: {length_score:.2f}, 结构完整性: {structure_score:.2f}, 问题覆盖度: {coverage_score:.2f}"

        return QualityScore(
            dimension=QualityDimension.COMPLETENESS,
            score=completeness_score,
            explanation=explanation,
            evidence=f"答案长度: {answer_length}字符, 问题复杂度: {question_complexity}"
        )

    async def _evaluate_accuracy(self,
                               request: QARequest,
                               response: QAResponse,
                               context: QAContext) -> QualityScore:
        """评估准确性"""
        answer = response.answer

        # 检查答案与上下文的一致性
        context_consistency = self._check_context_consistency(answer, context)

        # 检查答案中的不确定表达
        uncertainty_penalty = self._analyze_uncertainty_expressions(answer)

        # 检查数字和事实的一致性
        factual_consistency = self._check_factual_consistency(answer, context)

        # 综合计算准确性分数
        accuracy_score = min(1.0, max(0.0,
            0.4 * context_consistency +
            0.3 * factual_consistency +
            0.3 * (1.0 - uncertainty_penalty)
        ))

        explanation = f"上下文一致性: {context_consistency:.2f}, 事实一致性: {factual_consistency:.2f}, 确定性: {1.0 - uncertainty_penalty:.2f}"

        return QualityScore(
            dimension=QualityDimension.ACCURACY,
            score=accuracy_score,
            explanation=explanation
        )

    async def _evaluate_clarity(self,
                              request: QARequest,
                              response: QAResponse) -> QualityScore:
        """评估清晰性"""
        answer = response.answer

        # 检查句子结构清晰度
        sentence_clarity = self._analyze_sentence_clarity(answer)

        # 检查专业术语使用合理性
        terminology_score = self._analyze_terminology_usage(answer)

        # 检查逻辑流程清晰度
        logic_flow = self._analyze_logic_flow(answer)

        # 综合计算清晰性分数
        clarity_score = (sentence_clarity + terminology_score + logic_flow) / 3

        explanation = f"句子清晰度: {sentence_clarity:.2f}, 术语使用: {terminology_score:.2f}, 逻辑流程: {logic_flow:.2f}"

        return QualityScore(
            dimension=QualityDimension.CLARITY,
            score=clarity_score,
            explanation=explanation
        )

    async def _evaluate_coherence(self,
                                request: QARequest,
                                response: QAResponse) -> QualityScore:
        """评估连贯性"""
        answer = response.answer

        # 检查上下文连贯性
        contextual_coherence = self._analyze_contextual_coherence(answer)

        # 检查逻辑连贯性
        logical_coherence = self._analyze_logical_coherence(answer)

        # 检查主题一致性
        thematic_consistency = self._analyze_thematic_consistency(answer)

        # 综合计算连贯性分数
        coherence_score = (contextual_coherence + logical_coherence + thematic_consistency) / 3

        explanation = f"上下文连贯: {contextual_coherence:.2f}, 逻辑连贯: {logical_coherence:.2f}, 主题一致: {thematic_consistency:.2f}"

        return QualityScore(
            dimension=QualityDimension.COHERENCE,
            score=coherence_score,
            explanation=explanation
        )

    async def _evaluate_factuality(self,
                                 request: QARequest,
                                 response: QAResponse,
                                 context: QAContext) -> QualityScore:
        """评估事实性"""
        answer = response.answer

        # 检查答案是否基于提供的文档
        document_grounding = self._check_document_grounding(answer, context)

        # 检查是否包含明显的编造内容
        hallucination_check = self._check_hallucination(answer, context)

        # 检查引用和来源的使用
        citation_usage = self._analyze_citation_usage(answer, response.sources)

        # 综合计算事实性分数
        factuality_score = (document_grounding + hallucination_check + citation_usage) / 3

        explanation = f"文档依据: {document_grounding:.2f}, 无编造内容: {hallucination_check:.2f}, 引用使用: {citation_usage:.2f}"

        return QualityScore(
            dimension=QualityDimension.FACTUALITY,
            score=factuality_score,
            explanation=explanation
        )

    # 辅助方法实现
    def _analyze_question_answer_match(self, question: str, answer: str) -> float:
        """分析问题和答案的匹配度"""
        # 简单的类型匹配分析
        question_types = {
            "what": ["什么", "what"],
            "how": ["如何", "怎么", "怎样", "how"],
            "why": ["为什么", "为啥", "why"],
            "when": ["什么时候", "何时", "when"],
            "where": ["哪里", "何地", "where"],
            "who": ["谁", "who"],
        }

        for q_type, keywords in question_types.items():
            if any(keyword in question for keyword in keywords):
                # 检查答案是否适合这种问题类型
                return 0.8  # 简化实现

        return 0.6  # 默认匹配度

    def _analyze_answer_directness(self, question: str, answer: str) -> float:
        """分析答案的直接性"""
        # 检查答案是否直接回答问题
        if any(phrase in answer for phrase in ["根据", "基于", "according to", "based on"]):
            return 0.9
        elif any(phrase in answer for phrase in ["我不知道", "不确定", "无法确定", "i don't know", "uncertain"]):
            return 0.3
        else:
            return 0.7

    def _analyze_question_complexity(self, question: str) -> float:
        """分析问题复杂度"""
        # 简单的复杂度评估
        word_count = len(question.split())
        if word_count > 20:
            return 1.0  # 高复杂度
        elif word_count > 10:
            return 0.7  # 中等复杂度
        else:
            return 0.4  # 低复杂度

    def _evaluate_answer_length(self, length: int, complexity: float) -> float:
        """评估答案长度的合理性"""
        expected_length = 100 + complexity * 300  # 根据复杂度调整期望长度

        if length < expected_length * 0.3:
            return 0.3  # 太短
        elif length > expected_length * 3:
            return 0.6  # 太长
        else:
            return 1.0  # 长度合适

    def _evaluate_answer_structure(self, answer: str) -> float:
        """评估答案结构"""
        # 检查是否有结构性元素
        structure_indicators = 0

        # 检查分点或列表
        if re.search(r'[1-9]\.|•|·|·', answer):
            structure_indicators += 1

        # 检查段落分隔
        if '\n\n' in answer or answer.count('\n') > 2:
            structure_indicators += 1

        # 检查总结性语句
        if any(phrase in answer for phrase in ["总之", "综上", "总结", "in summary", "in conclusion"]):
            structure_indicators += 1

        return min(1.0, structure_indicators / 3)

    def _evaluate_question_coverage(self, question: str, answer: str) -> float:
        """评估问题覆盖度"""
        # 简化实现：检查问题中的关键概念是否在答案中出现
        question_concepts = re.findall(r'\w+', question.lower())
        answer_lower = answer.lower()

        covered_concepts = sum(1 for concept in question_concepts if concept in answer_lower)
        coverage_ratio = covered_concepts / max(len(question_concepts), 1)

        return min(1.0, coverage_ratio)

    def _check_context_consistency(self, answer: str, context: QAContext) -> float:
        """检查与上下文的一致性"""
        if not context.retrieved_documents:
            return 0.5  # 没有上下文时给中等分数

        context_texts = context.get_context_texts()
        context_content = " ".join(context_texts).lower()
        answer_lower = answer.lower()

        # 简单的内容重叠检查
        answer_words = set(re.findall(r'\w+', answer_lower))
        context_words = set(re.findall(r'\w+', context_content))

        overlap = answer_words.intersection(context_words)
        consistency = len(overlap) / max(len(answer_words), 1)

        return min(1.0, consistency * 2)  # 放大系数以提高分数

    def _analyze_uncertainty_expressions(self, answer: str) -> float:
        """分析不确定表达的使用"""
        uncertainty_words = [
            "可能", "也许", "大概", "估计", "或许", "似乎", "看起来",
            "might", "maybe", "probably", "perhaps", "seems", "appears"
        ]

        uncertainty_count = sum(1 for word in uncertainty_words if word in answer.lower())
        total_words = len(answer.split())

        # 适度的不确定表达是好的，过多则有问题
        uncertainty_ratio = uncertainty_count / max(total_words, 1)

        if uncertainty_ratio < 0.02:
            return 0.1  # 过于绝对
        elif uncertainty_ratio < 0.05:
            return 0.0  # 适度不确定
        else:
            return min(0.5, uncertainty_ratio * 10)  # 过度不确定

    def _check_factual_consistency(self, answer: str, context: QAContext) -> float:
        """检查事实一致性"""
        # 简化实现：检查数字和专有名词的一致性
        if not context.retrieved_documents:
            return 0.7  # 没有参考文档时给较高分数

        # 提取答案中的数字
        answer_numbers = set(re.findall(r'\d+(?:\.\d+)?', answer))

        # 提取上下文中的数字
        context_texts = context.get_context_texts()
        context_numbers = set()
        for text in context_texts:
            context_numbers.update(re.findall(r'\d+(?:\.\d+)?', text))

        if not answer_numbers:
            return 0.8  # 没有数字时给较高分数

        # 检查数字是否在上下文中出现过
        consistent_numbers = answer_numbers.intersection(context_numbers)
        consistency = len(consistent_numbers) / len(answer_numbers)

        return max(0.5, consistency)  # 至少给0.5的基础分数

    def _analyze_sentence_clarity(self, answer: str) -> float:
        """分析句子清晰度"""
        sentences = re.split(r'[.!?。！？]', answer)
        if not sentences:
            return 0.0

        clarity_scores = []
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            # 检查句子长度
            length_score = 1.0 if len(sentence) < 100 else 0.5

            # 检查句子复杂度（简化：逗号数量）
            comma_count = sentence.count(',') + sentence.count('，')
            complexity_score = 1.0 if comma_count < 3 else 0.7

            clarity_scores.append((length_score + complexity_score) / 2)

        return sum(clarity_scores) / len(clarity_scores) if clarity_scores else 0.5

    def _analyze_terminology_usage(self, answer: str) -> float:
        """分析专业术语使用合理性"""
        # 简化实现：检查是否过度使用复杂词汇
        complex_words = 0
        total_words = 0

        for word in answer.split():
            word_clean = re.sub(r'[^\w]', '', word)
            if len(word_clean) > 8:  # 认为超过8个字符的词为复杂词汇
                complex_words += 1
            total_words += 1

        if total_words == 0:
            return 0.0

        complexity_ratio = complex_words / total_words

        # 适度的复杂词汇是好的
        if complexity_ratio < 0.1:
            return 0.8  # 可能过于简化
        elif complexity_ratio < 0.3:
            return 1.0  # 合适的复杂度
        else:
            return max(0.3, 1.0 - complexity_ratio)  # 过于复杂

    def _analyze_logic_flow(self, answer: str) -> float:
        """分析逻辑流程"""
        # 检查逻辑连接词的使用
        logic_connectors = [
            "因为", "所以", "因此", "然而", "但是", "而且", "另外", "首先", "其次", "最后",
            "because", "therefore", "however", "but", "and", "also", "first", "second", "finally"
        ]

        connector_count = sum(1 for connector in logic_connectors if connector in answer.lower())
        sentences_count = len(re.split(r'[.!?。！？]', answer))

        if sentences_count <= 1:
            return 0.7  # 单句答案

        logic_ratio = connector_count / max(sentences_count - 1, 1)
        return min(1.0, logic_ratio + 0.5)  # 有逻辑连接词加分

    def _analyze_contextual_coherence(self, answer: str) -> float:
        """分析上下文连贯性"""
        # 简化实现：检查代词和指代的使用
        pronouns = ["这", "那", "它", "他", "她", "this", "that", "it", "he", "she"]
        pronoun_count = sum(1 for pronoun in pronouns if pronoun in answer)

        # 适度的代词使用表示良好的连贯性
        words_count = len(answer.split())
        if words_count == 0:
            return 0.0

        pronoun_ratio = pronoun_count / words_count

        if 0.02 <= pronoun_ratio <= 0.08:
            return 1.0
        elif pronoun_ratio < 0.02:
            return 0.7
        else:
            return max(0.3, 1.0 - pronoun_ratio * 5)

    def _analyze_logical_coherence(self, answer: str) -> float:
        """分析逻辑连贯性"""
        # 检查是否存在逻辑矛盾的表述
        contradictions = [
            ("是", "不是"), ("有", "没有"), ("可以", "不可以"), ("会", "不会"),
            ("is", "is not"), ("can", "cannot"), ("will", "will not")
        ]

        contradiction_count = 0
        answer_lower = answer.lower()

        for pos, neg in contradictions:
            if pos in answer_lower and neg in answer_lower:
                contradiction_count += 1

        # 矛盾越多，连贯性越差
        if contradiction_count == 0:
            return 1.0
        elif contradiction_count <= 2:
            return 0.7
        else:
            return 0.3

    def _analyze_thematic_consistency(self, answer: str) -> float:
        """分析主题一致性"""
        # 简化实现：检查主题词的重复和一致性
        words = re.findall(r'\w+', answer.lower())
        if not words:
            return 0.0

        word_freq = {}
        for word in words:
            if len(word) > 3:  # 只考虑长度大于3的词
                word_freq[word] = word_freq.get(word, 0) + 1

        # 计算主题词的重复度
        if not word_freq:
            return 0.5

        total_significant_words = sum(word_freq.values())
        max_freq = max(word_freq.values())

        # 主题一致性 = 最高频词频率 / 总显著词数
        consistency = max_freq / total_significant_words
        return min(1.0, consistency * 3)  # 放大系数

    def _check_document_grounding(self, answer: str, context: QAContext) -> float:
        """检查答案是否基于文档"""
        if not context.retrieved_documents:
            return 0.5

        context_texts = context.get_context_texts()
        context_content = " ".join(context_texts).lower()
        answer_lower = answer.lower()

        # 检查答案中的内容是否在文档中出现
        answer_phrases = [phrase.strip() for phrase in answer_lower.split('.') if len(phrase.strip()) > 10]

        grounded_phrases = 0
        for phrase in answer_phrases:
            # 简化：检查短语中的关键词是否在文档中
            phrase_words = set(re.findall(r'\w+', phrase))
            context_words = set(re.findall(r'\w+', context_content))

            overlap = phrase_words.intersection(context_words)
            if len(overlap) / max(len(phrase_words), 1) > 0.3:
                grounded_phrases += 1

        if not answer_phrases:
            return 0.7

        return grounded_phrases / len(answer_phrases)

    def _check_hallucination(self, answer: str, context: QAContext) -> float:
        """检查编造内容"""
        # 简化实现：检查是否包含明显不可能出现在文档中的具体信息

        # 检查具体的数字、日期、人名等
        specific_info_patterns = [
            r'\d{4}年\d{1,2}月\d{1,2}日',  # 具体日期
            r'\d+\.\d+%',  # 精确百分比
            r'[A-Z][a-z]+ [A-Z][a-z]+',  # 可能的人名
        ]

        specific_info_count = 0
        for pattern in specific_info_patterns:
            specific_info_count += len(re.findall(pattern, answer))

        if specific_info_count == 0:
            return 1.0  # 没有具体信息，不太可能编造

        # 如果有具体信息但没有文档支持，可能是编造的
        if not context.retrieved_documents:
            return max(0.3, 1.0 - specific_info_count * 0.1)

        return 0.8  # 有文档支持时给较高分数

    def _analyze_citation_usage(self, answer: str, sources: List[str]) -> float:
        """分析引用和来源使用"""
        if not sources:
            return 0.7  # 没有来源时给中等分数

        # 检查答案中是否提到来源或引用
        citation_indicators = [
            "根据", "基于", "来源", "引用", "参考",
            "according to", "based on", "source", "cited", "reference"
        ]

        citation_count = sum(1 for indicator in citation_indicators if indicator in answer.lower())

        if citation_count > 0:
            return 1.0
        else:
            return 0.6  # 没有明确引用但有来源信息

    async def _generate_feedback(self, dimension_scores: List[QualityScore]) -> tuple:
        """生成反馈建议"""
        strengths = []
        weaknesses = []
        suggestions = []

        for score in dimension_scores:
            if score.score >= 0.8:
                strengths.append(f"{score.dimension.value}表现优秀 ({score.score:.2f})")
            elif score.score <= 0.5:
                weaknesses.append(f"{score.dimension.value}需要改进 ({score.score:.2f})")

                # 生成具体建议
                if score.dimension == QualityDimension.RELEVANCE:
                    suggestions.append("建议更直接地回答问题，提高答案与问题的相关性")
                elif score.dimension == QualityDimension.COMPLETENESS:
                    suggestions.append("建议提供更完整的答案，覆盖问题的各个方面")
                elif score.dimension == QualityDimension.ACCURACY:
                    suggestions.append("建议基于文档内容回答，减少不确定表达")
                elif score.dimension == QualityDimension.CLARITY:
                    suggestions.append("建议使用更清晰的表达，简化复杂句子")
                elif score.dimension == QualityDimension.COHERENCE:
                    suggestions.append("建议改善逻辑连贯性，使用适当的连接词")
                elif score.dimension == QualityDimension.FACTUALITY:
                    suggestions.append("建议更好地基于提供的文档，避免编造信息")

        return strengths, weaknesses, suggestions

    def _calculate_confidence(self,
                            dimension_scores: List[QualityScore],
                            context: QAContext) -> float:
        """计算评估置信度"""
        # 基于多个因素计算置信度

        # 1. 评估分数的一致性
        scores = [score.score for score in dimension_scores]
        score_variance = sum((s - sum(scores)/len(scores))**2 for s in scores) / len(scores)
        consistency_factor = max(0.5, 1.0 - score_variance)

        # 2. 上下文质量
        context_factor = 1.0
        if context.retrieved_documents:
            avg_similarity = sum(r.similarity_score for r in context.retrieved_documents) / len(context.retrieved_documents)
            context_factor = min(1.0, avg_similarity * 2)
        else:
            context_factor = 0.5

        # 3. 评估方法的可靠性（简化为固定值）
        method_reliability = 0.7

        # 综合置信度
        confidence = (consistency_factor + context_factor + method_reliability) / 3
        return round(confidence, 3)

    def update_weights(self, weights: Dict[QualityDimension, float]) -> bool:
        """更新评估权重"""
        weight_sum = sum(weights.values())
        if abs(weight_sum - 1.0) > 0.01:
            return False

        self.weights = weights
        return True

    def get_weights(self) -> Dict[QualityDimension, float]:
        """获取当前权重"""
        return self.weights.copy()

    def get_evaluation_config(self) -> Dict[str, Any]:
        """获取评估配置信息"""
        return {
            "weights": {dim.value: weight for dim, weight in self.weights.items()},
            "language": self.language,
            "supported_dimensions": [dim.value for dim in QualityDimension]
        }