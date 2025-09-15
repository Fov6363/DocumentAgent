import re
from typing import List, Dict, Any
from .base import BaseTextChunker, TextChunk


class FixedLengthChunker(BaseTextChunker):
    """固定长度文本分块器"""
    
    def __init__(self, chunk_size: int = 1000, **kwargs):
        super().__init__(chunk_size, **kwargs)
        self.split_on_sentences = kwargs.get('split_on_sentences', True)
        self.preserve_paragraphs = kwargs.get('preserve_paragraphs', True)
        
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        """
        按固定长度分割文本
        
        Args:
            text: 要分割的文本
            metadata: 文档元数据
            
        Returns:
            TextChunk对象列表
        """
        if metadata is None:
            metadata = {}
            
        chunks = []
        
        if self.preserve_paragraphs:
            # 按段落分割，然后在段落内按长度分块
            paragraphs = self._split_paragraphs(text)
            current_position = 0
            
            for paragraph in paragraphs:
                if not paragraph.strip():
                    current_position += len(paragraph)
                    continue
                    
                para_chunks = self._chunk_paragraph(
                    paragraph, current_position, metadata
                )
                chunks.extend(para_chunks)
                current_position += len(paragraph)
        else:
            # 直接按长度分割整个文本
            chunks = self._chunk_by_length(text, 0, metadata)
        
        # 合并过小的块
        chunks = self.merge_small_chunks(chunks)
        
        return chunks
    
    def _split_paragraphs(self, text: str) -> List[str]:
        """分割段落"""
        # 按双换行符分割段落
        paragraphs = re.split(r'\n\s*\n', text)
        return paragraphs
    
    def _chunk_paragraph(self, paragraph: str, start_pos: int, metadata: Dict[str, Any]) -> List[TextChunk]:
        """在段落内进行分块"""
        if len(paragraph) <= self.chunk_size:
            # 段落足够小，作为一个块
            return [TextChunk(
                content=paragraph.strip(),
                start_index=start_pos,
                end_index=start_pos + len(paragraph),
                chunk_id="",
                metadata={**metadata, "type": "paragraph"}
            )]
        
        return self._chunk_by_length(paragraph, start_pos, metadata)
    
    def _chunk_by_length(self, text: str, start_pos: int, metadata: Dict[str, Any]) -> List[TextChunk]:
        """按固定长度分割文本"""
        chunks = []
        current_pos = 0
        
        while current_pos < len(text):
            # 计算当前块的结束位置
            end_pos = min(current_pos + self.chunk_size, len(text))
            
            # 如果启用了句子分割，尝试在句子边界处分割
            if self.split_on_sentences and end_pos < len(text):
                end_pos = self._find_sentence_boundary(text, current_pos, end_pos)
            
            # 提取文本块内容
            chunk_content = text[current_pos:end_pos].strip()
            
            if chunk_content:  # 只添加非空块
                chunk = TextChunk(
                    content=chunk_content,
                    start_index=start_pos + current_pos,
                    end_index=start_pos + end_pos,
                    chunk_id="",
                    metadata={**metadata, "chunk_method": "fixed_length"}
                )
                chunks.append(chunk)
            
            current_pos = end_pos
            
            # 如果当前位置没有推进，强制前进避免无限循环
            if end_pos == current_pos and current_pos < len(text):
                current_pos += 1
        
        return chunks
    
    def _find_sentence_boundary(self, text: str, start: int, preferred_end: int) -> int:
        """寻找句子边界作为分割点"""
        # 在首选结束位置附近寻找句子结束标记
        search_start = max(start, preferred_end - 200)  # 向前搜索最多200字符
        search_text = text[search_start:preferred_end + 200]  # 向后搜索最多200字符
        
        # 句子结束标记
        sentence_endings = ['. ', '! ', '? ', '。', '！', '？', '\n\n']
        
        best_pos = preferred_end
        best_distance = float('inf')
        
        for ending in sentence_endings:
            pos = search_text.rfind(ending, 0, preferred_end - search_start)
            if pos != -1:
                actual_pos = search_start + pos + len(ending)
                distance = abs(actual_pos - preferred_end)
                
                # 选择距离首选位置最近的句子边界
                if distance < best_distance and actual_pos > start:
                    best_distance = distance
                    best_pos = actual_pos
        
        # 确保不会超出文本范围，且有实际内容
        return min(best_pos, len(text))
    
    def get_chunker_info(self) -> Dict[str, Any]:
        """获取分块器信息"""
        return {
            "type": "fixed_length",
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "min_chunk_size": self.min_chunk_size,
            "max_chunk_size": self.max_chunk_size,
            "split_on_sentences": self.split_on_sentences,
            "preserve_paragraphs": self.preserve_paragraphs
        }