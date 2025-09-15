import re
import math
from typing import List, Dict, Any, Tuple
from .base import TextChunk


class ChunkEvaluator:
    """分块质量评估器"""
    
    def __init__(self):
        self.quality_weights = {
            'length_consistency': 0.2,
            'semantic_coherence': 0.3,
            'boundary_quality': 0.2,
            'information_density': 0.15,
            'overlap_efficiency': 0.15
        }
    
    def evaluate_chunks(self, chunks: List[TextChunk], original_text: str = None) -> Dict[str, Any]:
        """
        全面评估文本块质量
        
        Args:
            chunks: 要评估的文本块列表
            original_text: 原始文本（用于某些评估指标）
            
        Returns:
            包含各种质量指标的字典
        """
        if not chunks:
            return self._empty_evaluation()
        
        evaluation = {
            'total_chunks': len(chunks),
            'length_stats': self._evaluate_length_consistency(chunks),
            'semantic_coherence': self._evaluate_semantic_coherence(chunks),
            'boundary_quality': self._evaluate_boundary_quality(chunks),
            'information_density': self._evaluate_information_density(chunks),
            'overlap_efficiency': self._evaluate_overlap_efficiency(chunks),
            'overall_score': 0.0
        }
        
        # 计算总体质量分数
        evaluation['overall_score'] = self._calculate_overall_score(evaluation)
        
        # 添加改进建议
        evaluation['recommendations'] = self._generate_recommendations(evaluation)
        
        return evaluation
    
    def _evaluate_length_consistency(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """评估长度一致性"""
        lengths = [chunk.length for chunk in chunks]
        
        if not lengths:
            return {'score': 0.0, 'details': {}}
        
        mean_length = sum(lengths) / len(lengths)
        variance = sum((l - mean_length) ** 2 for l in lengths) / len(lengths)
        std_dev = math.sqrt(variance)
        
        # 计算变异系数（CV）
        cv = std_dev / mean_length if mean_length > 0 else float('inf')
        
        # CV越小，一致性越好，分数越高
        consistency_score = max(0, 1 - cv)
        
        return {
            'score': consistency_score,
            'details': {
                'mean_length': mean_length,
                'std_deviation': std_dev,
                'coefficient_variation': cv,
                'min_length': min(lengths),
                'max_length': max(lengths),
                'length_range': max(lengths) - min(lengths)
            }
        }
    
    def _evaluate_semantic_coherence(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """评估语义连贯性"""
        coherence_scores = []
        
        for chunk in chunks:
            score = self._calculate_chunk_coherence(chunk.content)
            coherence_scores.append(score)
        
        avg_coherence = sum(coherence_scores) / len(coherence_scores) if coherence_scores else 0
        
        return {
            'score': avg_coherence,
            'details': {
                'average_coherence': avg_coherence,
                'coherence_variance': self._calculate_variance(coherence_scores),
                'high_coherence_chunks': sum(1 for s in coherence_scores if s > 0.7),
                'low_coherence_chunks': sum(1 for s in coherence_scores if s < 0.3)
            }
        }
    
    def _calculate_chunk_coherence(self, text: str) -> float:
        """计算单个文本块的连贯性分数"""
        # 基于多个指标的简化连贯性评估
        
        # 1. 句子长度变化（过大变化表明连贯性差）
        sentences = re.split(r'[.!?。！？]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) < 2:
            return 0.8  # 单句或很短文本给予中等分数
        
        sentence_lengths = [len(s) for s in sentences]
        length_variance = self._calculate_variance(sentence_lengths)
        length_score = max(0, 1 - length_variance / 10000)  # 标准化
        
        # 2. 代词和连接词使用（表明句子间连接）
        connectives = ['然而', '但是', '因此', '所以', '而且', '另外', '此外', 
                      'however', 'but', 'therefore', 'moreover', 'furthermore']
        pronouns = ['它', '他', '她', '这', '那', 'it', 'he', 'she', 'this', 'that']
        
        connective_count = sum(text.lower().count(word) for word in connectives)
        pronoun_count = sum(text.lower().count(word) for word in pronouns)
        
        words = text.split()
        connection_score = min(1.0, (connective_count + pronoun_count) / len(words) * 10) if words else 0
        
        # 3. 主题词一致性（重复词汇表明主题一致）
        word_freq = {}
        for word in words:
            word_lower = word.lower().strip('.,!?;:')
            if len(word_lower) > 3:  # 只考虑较长的词
                word_freq[word_lower] = word_freq.get(word_lower, 0) + 1
        
        if words:
            repeated_words = sum(1 for count in word_freq.values() if count > 1)
            topic_score = min(1.0, repeated_words / len(set(words)) * 2)
        else:
            topic_score = 0
        
        # 综合分数
        overall_coherence = (length_score * 0.3 + connection_score * 0.4 + topic_score * 0.3)
        return min(1.0, overall_coherence)
    
    def _evaluate_boundary_quality(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """评估边界质量"""
        boundary_scores = []
        
        for i, chunk in enumerate(chunks):
            score = self._calculate_boundary_score(chunk, i, len(chunks))
            boundary_scores.append(score)
        
        avg_boundary_quality = sum(boundary_scores) / len(boundary_scores) if boundary_scores else 0
        
        return {
            'score': avg_boundary_quality,
            'details': {
                'average_boundary_quality': avg_boundary_quality,
                'good_boundaries': sum(1 for s in boundary_scores if s > 0.7),
                'poor_boundaries': sum(1 for s in boundary_scores if s < 0.3)
            }
        }
    
    def _calculate_boundary_score(self, chunk: TextChunk, index: int, total_chunks: int) -> float:
        """计算边界质量分数"""
        content = chunk.content
        
        # 检查开头和结尾是否在合适的位置
        start_score = self._evaluate_start_boundary(content)
        end_score = self._evaluate_end_boundary(content)
        
        # 对于中间的块，开头和结尾都重要
        if 0 < index < total_chunks - 1:
            boundary_score = (start_score + end_score) / 2
        elif index == 0:
            boundary_score = end_score  # 第一个块主要看结尾
        else:
            boundary_score = start_score  # 最后一个块主要看开头
        
        return boundary_score
    
    def _evaluate_start_boundary(self, text: str) -> float:
        """评估开始边界质量"""
        if not text:
            return 0.0
        
        # 好的开始：完整句子开头、段落开头、大写字母开头
        first_char = text[0]
        
        score = 0.5  # 基础分数
        
        if first_char.isupper() or first_char.isdigit():
            score += 0.3
        
        if text.startswith(('\n', '  ')):  # 段落开头
            score += 0.2
        
        # 检查是否以完整单词开始
        first_word = text.split()[0] if text.split() else ""
        if len(first_word) > 2:
            score += 0.1
        
        return min(1.0, score)
    
    def _evaluate_end_boundary(self, text: str) -> float:
        """评估结束边界质量"""
        if not text:
            return 0.0
        
        score = 0.5  # 基础分数
        
        # 好的结尾：句号、问号、感叹号结尾
        if text.rstrip().endswith(('.', '!', '?', '。', '！', '？')):
            score += 0.4
        
        # 段落结尾
        if text.endswith('\n'):
            score += 0.1
        
        return min(1.0, score)
    
    def _evaluate_information_density(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """评估信息密度"""
        density_scores = []
        
        for chunk in chunks:
            density = self._calculate_information_density(chunk.content)
            density_scores.append(density)
        
        avg_density = sum(density_scores) / len(density_scores) if density_scores else 0
        
        return {
            'score': avg_density,
            'details': {
                'average_density': avg_density,
                'high_density_chunks': sum(1 for d in density_scores if d > 0.6),
                'low_density_chunks': sum(1 for d in density_scores if d < 0.3),
                'density_variance': self._calculate_variance(density_scores)
            }
        }
    
    def _calculate_information_density(self, text: str) -> float:
        """计算信息密度"""
        if not text.strip():
            return 0.0
        
        words = text.split()
        if not words:
            return 0.0
        
        # 计算不同指标
        # 1. 独特词汇比例
        unique_words = len(set(word.lower() for word in words))
        uniqueness_ratio = unique_words / len(words)
        
        # 2. 长词比例（可能包含更多信息）
        long_words = sum(1 for word in words if len(word) > 5)
        long_word_ratio = long_words / len(words)
        
        # 3. 数字和专有名词比例
        special_tokens = sum(1 for word in words if word[0].isupper() or any(c.isdigit() for c in word))
        special_ratio = special_tokens / len(words)
        
        # 4. 非停用词比例（简化版本）
        stop_words = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
                     'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with'}
        content_words = sum(1 for word in words if word.lower() not in stop_words)
        content_ratio = content_words / len(words)
        
        # 综合计算信息密度
        density = (uniqueness_ratio * 0.3 + long_word_ratio * 0.2 + 
                  special_ratio * 0.2 + content_ratio * 0.3)
        
        return min(1.0, density)
    
    def _evaluate_overlap_efficiency(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """评估重叠效率"""
        if not chunks:
            return {'score': 1.0, 'details': {}}
        
        overlapped_chunks = [c for c in chunks if c.overlap_prev > 0 or c.overlap_next > 0]
        
        if not overlapped_chunks:
            return {'score': 1.0, 'details': {'no_overlaps': True}}
        
        # 计算重叠效率指标
        total_overlap = sum(c.overlap_prev + c.overlap_next for c in chunks)
        total_content = sum(c.length for c in chunks)
        overlap_ratio = total_overlap / total_content if total_content > 0 else 0
        
        # 理想重叠比例在5%-15%之间
        if 0.05 <= overlap_ratio <= 0.15:
            efficiency_score = 1.0
        elif overlap_ratio < 0.05:
            efficiency_score = overlap_ratio / 0.05
        else:
            efficiency_score = max(0, 1 - (overlap_ratio - 0.15) / 0.1)
        
        return {
            'score': efficiency_score,
            'details': {
                'overlap_ratio': overlap_ratio,
                'overlapped_chunks': len(overlapped_chunks),
                'efficiency_score': efficiency_score
            }
        }
    
    def _calculate_overall_score(self, evaluation: Dict[str, Any]) -> float:
        """计算总体质量分数"""
        score = 0.0
        
        for metric, weight in self.quality_weights.items():
            if metric in evaluation and 'score' in evaluation[metric]:
                score += evaluation[metric]['score'] * weight
        
        return min(1.0, score)
    
    def _generate_recommendations(self, evaluation: Dict[str, Any]) -> List[str]:
        """生成改进建议"""
        recommendations = []
        
        # 基于各项指标生成建议
        if evaluation['length_stats']['score'] < 0.5:
            recommendations.append("考虑调整分块策略以提高长度一致性")
        
        if evaluation['semantic_coherence']['score'] < 0.5:
            recommendations.append("使用语义分块策略以提高内容连贯性")
        
        if evaluation['boundary_quality']['score'] < 0.5:
            recommendations.append("优化分块边界，尽量在句子或段落边界处分割")
        
        if evaluation['information_density']['score'] < 0.4:
            recommendations.append("检查是否包含过多低信息密度的内容")
        
        if evaluation['overlap_efficiency']['score'] < 0.5:
            recommendations.append("调整重叠策略以提高效率")
        
        return recommendations
    
    def _calculate_variance(self, values: List[float]) -> float:
        """计算方差"""
        if len(values) <= 1:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance
    
    def _empty_evaluation(self) -> Dict[str, Any]:
        """空的评估结果"""
        return {
            'total_chunks': 0,
            'length_stats': {'score': 0.0, 'details': {}},
            'semantic_coherence': {'score': 0.0, 'details': {}},
            'boundary_quality': {'score': 0.0, 'details': {}},
            'information_density': {'score': 0.0, 'details': {}},
            'overlap_efficiency': {'score': 0.0, 'details': {}},
            'overall_score': 0.0,
            'recommendations': ['没有文本块可供评估']
        }