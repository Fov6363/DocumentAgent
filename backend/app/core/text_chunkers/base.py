from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import hashlib


@dataclass
class TextChunk:
    """文本块数据模型"""
    content: str                    # 文本内容
    start_index: int               # 在原文中的开始位置
    end_index: int                 # 在原文中的结束位置
    chunk_id: str                  # 唯一标识符
    metadata: Dict[str, Any]       # 元数据
    overlap_prev: int = 0          # 与前一个块的重叠字符数
    overlap_next: int = 0          # 与后一个块的重叠字符数
    
    def __post_init__(self):
        """初始化后处理"""
        if not self.chunk_id:
            # 生成基于内容的唯一ID
            content_hash = hashlib.md5(self.content.encode()).hexdigest()[:8]
            self.chunk_id = f"chunk_{content_hash}_{self.start_index}"
    
    @property
    def length(self) -> int:
        """获取文本块长度"""
        return len(self.content)
    
    @property
    def word_count(self) -> int:
        """获取单词数量"""
        return len(self.content.split())
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "content": self.content,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "chunk_id": self.chunk_id,
            "metadata": self.metadata,
            "overlap_prev": self.overlap_prev,
            "overlap_next": self.overlap_next,
            "length": self.length,
            "word_count": self.word_count
        }


class BaseTextChunker(ABC):
    """文本分块器基础抽象类"""
    
    def __init__(self, chunk_size: int = 1000, **kwargs):
        self.chunk_size = chunk_size
        self.chunk_overlap = kwargs.get('chunk_overlap', 0)
        self.min_chunk_size = kwargs.get('min_chunk_size', 100)
        self.max_chunk_size = kwargs.get('max_chunk_size', chunk_size * 2)
        
    @abstractmethod
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """
        将文本分割为块
        
        Args:
            text: 要分割的文本
            metadata: 文档元数据
            
        Returns:
            TextChunk对象列表
        """
        pass
    
    def validate_chunk(self, chunk: TextChunk) -> bool:
        """验证文本块是否符合要求"""
        if not chunk.content.strip():
            return False
        
        if len(chunk.content) < self.min_chunk_size:
            return False
            
        if len(chunk.content) > self.max_chunk_size:
            return False
            
        return True
    
    def merge_small_chunks(self, chunks: List[TextChunk]) -> List[TextChunk]:
        """合并过小的文本块"""
        if not chunks:
            return chunks
            
        merged_chunks = []
        current_chunk = chunks[0]
        
        for next_chunk in chunks[1:]:
            # 如果当前块太小，尝试与下一个块合并
            if (len(current_chunk.content) < self.min_chunk_size and 
                len(current_chunk.content + next_chunk.content) <= self.max_chunk_size):
                
                # 合并块
                merged_content = current_chunk.content + "\n" + next_chunk.content
                current_chunk = TextChunk(
                    content=merged_content,
                    start_index=current_chunk.start_index,
                    end_index=next_chunk.end_index,
                    chunk_id="",  # 将重新生成
                    metadata={**current_chunk.metadata, **next_chunk.metadata}
                )
            else:
                merged_chunks.append(current_chunk)
                current_chunk = next_chunk
        
        merged_chunks.append(current_chunk)
        return merged_chunks
    
    def get_chunk_statistics(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """获取分块统计信息"""
        if not chunks:
            return {
                "total_chunks": 0,
                "total_length": 0,
                "avg_chunk_length": 0,
                "min_chunk_length": 0,
                "max_chunk_length": 0
            }
        
        lengths = [chunk.length for chunk in chunks]
        
        return {
            "total_chunks": len(chunks),
            "total_length": sum(lengths),
            "avg_chunk_length": sum(lengths) / len(lengths),
            "min_chunk_length": min(lengths),
            "max_chunk_length": max(lengths)
        }