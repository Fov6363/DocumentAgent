import re
from typing import List, Dict, Any, Tuple
from .base import BaseTextChunker, TextChunk


class SemanticChunker(BaseTextChunker):
    """语义分块器 - 基于语义边界进行分块"""
    
    def __init__(self, chunk_size: int = 1000, **kwargs):
        super().__init__(chunk_size, **kwargs)
        self.prefer_semantic_boundaries = kwargs.get('prefer_semantic_boundaries', True)
        self.boundary_weights = kwargs.get('boundary_weights', {
            'paragraph': 3.0,
            'sentence': 2.0,
            'clause': 1.5,
            'phrase': 1.0
        })
        
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """
        基于语义边界分割文本
        
        Args:
            text: 要分割的文本
            metadata: 文档元数据
            
        Returns:
            TextChunk对象列表
        """
        if metadata is None:
            metadata = {}
        
        # 识别语义边界
        boundaries = self._identify_semantic_boundaries(text)
        
        # 基于边界和长度限制进行分块
        chunks = self._create_chunks_from_boundaries(text, boundaries, metadata)
        
        # 合并过小的块
        chunks = self.merge_small_chunks(chunks)
        
        return chunks
    
    def _identify_semantic_boundaries(self, text: str) -> List[Tuple[int, str, float]]:
        """
        识别文本中的语义边界
        
        Returns:
            [(position, boundary_type, weight), ...] 的列表
        """
        boundaries = []
        
        # 段落边界（双换行）
        for match in re.finditer(r'\n\s*\n', text):
            boundaries.append((match.start(), 'paragraph', self.boundary_weights['paragraph']))
        
        # 句子边界
        sentence_patterns = [
            r'[.!?]+\s+',  # 英文句子结束
            r'[。！？]+\s*',  # 中文句子结束
            r'\n(?=[A-Z\u4e00-\u9fa5])',  # 换行后跟大写字母或中文
        ]
        
        for pattern in sentence_patterns:
            for match in re.finditer(pattern, text):
                boundaries.append((match.end(), 'sentence', self.boundary_weights['sentence']))
        
        # 从句边界（分号、冒号）
        for match in re.finditer(r'[;:]\s+', text):
            boundaries.append((match.end(), 'clause', self.boundary_weights['clause']))
        
        # 短语边界（逗号）
        for match in re.finditer(r',\s+', text):
            boundaries.append((match.end(), 'phrase', self.boundary_weights['phrase']))
        
        # 列表项边界
        list_patterns = [
            r'\n\s*[-*+]\s+',  # 无序列表
            r'\n\s*\d+\.\s+',  # 有序列表
        ]
        
        for pattern in list_patterns:
            for match in re.finditer(pattern, text):
                boundaries.append((match.start(), 'list_item', self.boundary_weights['sentence']))
        
        # 标题边界
        for match in re.finditer(r'\n#+\s+', text):
            boundaries.append((match.start(), 'heading', self.boundary_weights['paragraph'] * 1.5))
        
        # 按位置排序并去重
        boundaries = sorted(set(boundaries), key=lambda x: x[0])
        
        return boundaries
    
    def _create_chunks_from_boundaries(self, text: str, boundaries: List[Tuple[int, str, float]], 
                                     metadata: Dict[str, Any]) -> List[TextChunk]:
        """基于语义边界创建文本块"""
        chunks = []
        start_pos = 0
        
        while start_pos < len(text):
            # 寻找最佳分割点
            end_pos = self._find_optimal_split_point(text, boundaries, start_pos)
            
            # 创建文本块
            chunk_content = text[start_pos:end_pos].strip()
            
            if chunk_content:
                # 分析块的语义特征
                semantic_features = self._analyze_semantic_features(chunk_content)
                
                chunk = TextChunk(
                    content=chunk_content,
                    start_index=start_pos,
                    end_index=end_pos,
                    chunk_id="",
                    metadata={
                        **metadata,
                        "chunk_method": "semantic",
                        "semantic_features": semantic_features
                    }
                )
                chunks.append(chunk)
            
            start_pos = end_pos
            
            # 防止无限循环
            if end_pos == start_pos:
                start_pos += 1
        
        return chunks
    
    def _find_optimal_split_point(self, text: str, boundaries: List[Tuple[int, str, float]], 
                                 start_pos: int) -> int:
        """找到最优分割点"""
        max_end = min(start_pos + self.max_chunk_size, len(text))
        preferred_end = start_pos + self.chunk_size
        
        # 如果文本剩余部分很短，直接返回结尾
        if max_end - start_pos <= self.chunk_size:
            return max_end
        
        # 找到在合理范围内的边界点
        candidate_boundaries = [
            (pos, boundary_type, weight) for pos, boundary_type, weight in boundaries
            if start_pos + self.min_chunk_size <= pos <= max_end
        ]
        
        if not candidate_boundaries:
            # 没有合适的边界，使用固定长度分割
            return min(preferred_end, max_end)
        
        # 计算每个边界点的得分
        best_pos = preferred_end
        best_score = float('-inf')
        
        for pos, boundary_type, weight in candidate_boundaries:
            # 基于距离首选长度的远近计算得分
            distance_penalty = abs(pos - preferred_end) / self.chunk_size
            score = weight - distance_penalty
            
            if score > best_score:
                best_score = score
                best_pos = pos
        
        return min(best_pos, max_end)
    
    def _analyze_semantic_features(self, text: str) -> Dict[str, Any]:
        """分析文本块的语义特征"""
        features = {
            "has_headings": bool(re.search(r'^#+\s+', text, re.MULTILINE)),
            "has_lists": bool(re.search(r'^\s*[-*+]\s+|^\s*\d+\.\s+', text, re.MULTILINE)),
            "has_code": bool(re.search(r'```|`[^`]+`', text)),
            "sentence_count": len(re.findall(r'[.!?。！？]+', text)),
            "paragraph_count": len(re.split(r'\n\s*\n', text)),
            "avg_sentence_length": 0,
            "semantic_density": 0
        }
        
        # 计算平均句子长度
        sentences = re.split(r'[.!?。！？]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if sentences:
            features["avg_sentence_length"] = sum(len(s) for s in sentences) / len(sentences)
        
        # 估算语义密度（关键词密度的简化版本）
        words = text.split()
        if words:
            # 计算长词（可能是关键词）的比例
            long_words = [w for w in words if len(w) > 4]
            features["semantic_density"] = len(long_words) / len(words) if words else 0
        
        return features
    
    def get_chunker_info(self) -> Dict[str, Any]:
        """获取分块器信息"""
        return {
            "type": "semantic",
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "min_chunk_size": self.min_chunk_size,
            "max_chunk_size": self.max_chunk_size,
            "prefer_semantic_boundaries": self.prefer_semantic_boundaries,
            "boundary_weights": self.boundary_weights
        }