from typing import List, Dict, Any
from .base import BaseTextChunker, TextChunk


class OverlapChunker(BaseTextChunker):
    """重叠分块处理器 - 为现有分块添加重叠处理"""
    
    def __init__(self, base_chunker: BaseTextChunker, overlap_size: int = 100, **kwargs):
        super().__init__(base_chunker.chunk_size, **kwargs)
        self.base_chunker = base_chunker
        self.overlap_size = overlap_size
        self.overlap_strategy = kwargs.get('overlap_strategy', 'symmetric')  # symmetric, forward, backward
        
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """
        基于基础分块器的结果添加重叠处理
        
        Args:
            text: 要分割的文本
            metadata: 文档元数据
            
        Returns:
            带重叠的TextChunk对象列表
        """
        if metadata is None:
            metadata = {}
        
        # 使用基础分块器获得初始分块
        base_chunks = self.base_chunker.chunk_text(text, metadata)
        
        if not base_chunks:
            return base_chunks
        
        # 添加重叠处理
        overlapped_chunks = self._add_overlaps(base_chunks, text)
        
        return overlapped_chunks
    
    def _add_overlaps(self, chunks: List[TextChunk], original_text: str) -> List[TextChunk]:
        """为文本块添加重叠内容"""
        if len(chunks) <= 1:
            return chunks
        
        overlapped_chunks = []
        
        for i, chunk in enumerate(chunks):
            new_content = chunk.content
            new_start = chunk.start_index
            new_end = chunk.end_index
            overlap_prev = 0
            overlap_next = 0
            
            # 添加前向重叠
            if i > 0 and self.overlap_strategy in ['symmetric', 'backward']:
                prev_chunk = chunks[i - 1]
                overlap_prev = self._calculate_overlap_size(chunk, prev_chunk)
                
                if overlap_prev > 0:
                    overlap_start = max(0, chunk.start_index - overlap_prev)
                    overlap_content = original_text[overlap_start:chunk.start_index]
                    
                    if overlap_content.strip():
                        new_content = overlap_content + new_content
                        new_start = overlap_start
            
            # 添加后向重叠
            if i < len(chunks) - 1 and self.overlap_strategy in ['symmetric', 'forward']:
                next_chunk = chunks[i + 1]
                overlap_next = self._calculate_overlap_size(chunk, next_chunk)
                
                if overlap_next > 0:
                    overlap_end = min(len(original_text), chunk.end_index + overlap_next)
                    overlap_content = original_text[chunk.end_index:overlap_end]
                    
                    if overlap_content.strip():
                        new_content = new_content + overlap_content
                        new_end = overlap_end
            
            # 创建新的文本块
            new_chunk = TextChunk(
                content=new_content,
                start_index=new_start,
                end_index=new_end,
                chunk_id="",  # 将重新生成
                metadata={
                    **chunk.metadata,
                    "has_overlap": overlap_prev > 0 or overlap_next > 0,
                    "overlap_method": self.overlap_strategy
                },
                overlap_prev=overlap_prev,
                overlap_next=overlap_next
            )
            
            overlapped_chunks.append(new_chunk)
        
        return overlapped_chunks
    
    def _calculate_overlap_size(self, current_chunk: TextChunk, adjacent_chunk: TextChunk) -> int:
        """计算两个相邻块之间的重叠大小"""
        # 基于块的大小和配置的重叠大小计算实际重叠
        base_overlap = min(self.overlap_size, current_chunk.length // 4, adjacent_chunk.length // 4)
        
        # 确保重叠不会太大
        max_overlap = min(current_chunk.length, adjacent_chunk.length) // 2
        
        return min(base_overlap, max_overlap)
    
    def create_sliding_window_chunks(self, text: str, window_size: int = None, 
                                   step_size: int = None, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """
        创建滑动窗口分块（另一种重叠策略）
        
        Args:
            text: 要分割的文本
            window_size: 窗口大小，默认为chunk_size
            step_size: 步长，默认为window_size的一半
            metadata: 文档元数据
            
        Returns:
            滑动窗口TextChunk对象列表
        """
        if window_size is None:
            window_size = self.chunk_size
        if step_size is None:
            step_size = window_size // 2
        if metadata is None:
            metadata = {}
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + window_size, len(text))
            chunk_content = text[start:end].strip()
            
            if chunk_content and len(chunk_content) >= self.min_chunk_size:
                # 计算重叠信息
                overlap_prev = min(start, step_size) if start > 0 else 0
                overlap_next = min(len(text) - end, step_size) if end < len(text) else 0
                
                chunk = TextChunk(
                    content=chunk_content,
                    start_index=start,
                    end_index=end,
                    chunk_id="",
                    metadata={
                        **metadata,
                        "chunk_method": "sliding_window",
                        "window_size": window_size,
                        "step_size": step_size
                    },
                    overlap_prev=overlap_prev,
                    overlap_next=overlap_next
                )
                chunks.append(chunk)
            
            start += step_size
            
            # 如果步长过小，防止无限循环
            if step_size == 0:
                start = end
        
        return chunks
    
    def optimize_overlaps(self, chunks: List[TextChunk]) -> List[TextChunk]:
        """优化重叠内容，移除冗余"""
        if len(chunks) <= 1:
            return chunks
        
        optimized_chunks = []
        
        for i, chunk in enumerate(chunks):
            optimized_content = chunk.content
            
            # 检查与前一个块的重叠是否有意义
            if i > 0 and chunk.overlap_prev > 0:
                prev_chunk = optimized_chunks[-1]
                # 如果重叠内容太相似，可以减少重叠
                overlap_content = chunk.content[:chunk.overlap_prev]
                if self._is_redundant_overlap(overlap_content, prev_chunk.content):
                    # 减少重叠
                    optimized_content = chunk.content[chunk.overlap_prev // 2:]
                    chunk.overlap_prev = chunk.overlap_prev // 2
            
            optimized_chunk = TextChunk(
                content=optimized_content,
                start_index=chunk.start_index,
                end_index=chunk.end_index,
                chunk_id=chunk.chunk_id,
                metadata=chunk.metadata,
                overlap_prev=chunk.overlap_prev,
                overlap_next=chunk.overlap_next
            )
            
            optimized_chunks.append(optimized_chunk)
        
        return optimized_chunks
    
    def _is_redundant_overlap(self, overlap_content: str, prev_content: str) -> bool:
        """判断重叠内容是否冗余"""
        # 简单的相似度检查
        overlap_words = set(overlap_content.lower().split())
        prev_words = set(prev_content.lower().split())
        
        if not overlap_words:
            return True
        
        # 如果重叠内容的大部分词汇在前一个块中已经出现，认为是冗余的
        common_words = overlap_words.intersection(prev_words)
        similarity = len(common_words) / len(overlap_words)
        
        return similarity > 0.8  # 80%以上重复认为冗余
    
    def get_overlap_statistics(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """获取重叠统计信息"""
        if not chunks:
            return {"total_chunks": 0, "overlapped_chunks": 0, "avg_overlap_ratio": 0}
        
        overlapped_chunks = [c for c in chunks if c.overlap_prev > 0 or c.overlap_next > 0]
        total_overlap_chars = sum(c.overlap_prev + c.overlap_next for c in chunks)
        total_chars = sum(c.length for c in chunks)
        
        return {
            "total_chunks": len(chunks),
            "overlapped_chunks": len(overlapped_chunks),
            "overlap_ratio": len(overlapped_chunks) / len(chunks),
            "avg_overlap_chars": total_overlap_chars / len(chunks) if chunks else 0,
            "total_overlap_ratio": total_overlap_chars / total_chars if total_chars > 0 else 0
        }
    
    def get_chunker_info(self) -> Dict[str, Any]:
        """获取分块器信息"""
        return {
            "type": "overlap",
            "base_chunker": self.base_chunker.get_chunker_info(),
            "overlap_size": self.overlap_size,
            "overlap_strategy": self.overlap_strategy
        }