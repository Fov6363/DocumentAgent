from typing import List, Dict, Any, Optional, Union
from .base import BaseTextChunker, TextChunk
from .fixed_length_chunker import FixedLengthChunker
from .semantic_chunker import SemanticChunker
from .overlap_chunker import OverlapChunker
from .chunk_evaluator import ChunkEvaluator


class ChunkManager:
    """文本分块管理器 - 统一分块处理入口"""
    
    def __init__(self):
        self.evaluator = ChunkEvaluator()
        self.available_strategies = {
            'fixed_length': FixedLengthChunker,
            'semantic': SemanticChunker,
            'overlap': OverlapChunker
        }
    
    def chunk_text(self, 
                   text: str, 
                   strategy: str = 'fixed_length',
                   chunk_size: int = 1000,
                   **kwargs) -> Dict[str, Any]:
        """
        使用指定策略对文本进行分块
        
        Args:
            text: 要分块的文本
            strategy: 分块策略 ('fixed_length', 'semantic', 'overlap')
            chunk_size: 块大小
            **kwargs: 其他参数
            
        Returns:
            包含分块结果和评估信息的字典
        """
        metadata = kwargs.get('metadata', {})
        
        # 创建分块器
        chunker = self._create_chunker(strategy, chunk_size, **kwargs)
        
        # 执行分块
        chunks = chunker.chunk_text(text, metadata)
        
        # 评估分块质量
        evaluation = self.evaluator.evaluate_chunks(chunks, text)
        
        # 获取统计信息
        statistics = chunker.get_chunk_statistics(chunks)
        
        return {
            'chunks': [chunk.to_dict() for chunk in chunks],
            'chunker_info': chunker.get_chunker_info(),
            'statistics': statistics,
            'evaluation': evaluation,
            'total_original_length': len(text),
            'total_chunks': len(chunks)
        }
    
    def compare_strategies(self, 
                          text: str, 
                          strategies: List[str] = None,
                          chunk_size: int = 1000,
                          **kwargs) -> Dict[str, Any]:
        """
        比较不同分块策略的效果
        
        Args:
            text: 要分块的文本
            strategies: 要比较的策略列表
            chunk_size: 块大小
            **kwargs: 其他参数
            
        Returns:
            各策略比较结果
        """
        if strategies is None:
            strategies = list(self.available_strategies.keys())
        
        comparison_results = {}
        
        for strategy in strategies:
            try:
                result = self.chunk_text(text, strategy, chunk_size, **kwargs)
                comparison_results[strategy] = {
                    'chunks_count': result['total_chunks'],
                    'overall_score': result['evaluation']['overall_score'],
                    'statistics': result['statistics'],
                    'evaluation_summary': {
                        'length_consistency': result['evaluation']['length_stats']['score'],
                        'semantic_coherence': result['evaluation']['semantic_coherence']['score'],
                        'boundary_quality': result['evaluation']['boundary_quality']['score'],
                        'information_density': result['evaluation']['information_density']['score']
                    }
                }
            except Exception as e:
                comparison_results[strategy] = {
                    'error': str(e),
                    'overall_score': 0.0
                }
        
        # 找出最佳策略
        best_strategy = max(comparison_results.keys(), 
                          key=lambda x: comparison_results[x].get('overall_score', 0))
        
        return {
            'comparison': comparison_results,
            'best_strategy': best_strategy,
            'best_score': comparison_results[best_strategy].get('overall_score', 0)
        }
    
    def optimize_chunking(self, 
                         text: str, 
                         target_chunk_count: int = None,
                         max_chunk_size: int = None,
                         min_quality_score: float = 0.7) -> Dict[str, Any]:
        """
        自动优化分块参数
        
        Args:
            text: 要分块的文本
            target_chunk_count: 目标分块数量
            max_chunk_size: 最大块大小
            min_quality_score: 最小质量分数要求
            
        Returns:
            优化后的分块结果
        """
        text_length = len(text)
        
        # 根据目标确定搜索范围
        if target_chunk_count:
            base_chunk_size = text_length // target_chunk_count
            chunk_sizes = [int(base_chunk_size * factor) for factor in [0.8, 1.0, 1.2]]
        else:
            chunk_sizes = [500, 800, 1000, 1200, 1500]
        
        if max_chunk_size:
            chunk_sizes = [size for size in chunk_sizes if size <= max_chunk_size]
        
        best_result = None
        best_score = 0
        
        for chunk_size in chunk_sizes:
            for strategy in ['semantic', 'fixed_length']:
                try:
                    result = self.chunk_text(text, strategy, chunk_size)
                    score = result['evaluation']['overall_score']
                    
                    if score >= min_quality_score and score > best_score:
                        best_score = score
                        best_result = result
                        best_result['optimized_params'] = {
                            'strategy': strategy,
                            'chunk_size': chunk_size
                        }
                        
                except Exception:
                    continue
        
        if best_result is None:
            # 如果没有满足要求的结果，返回默认的最佳结果
            best_result = self.chunk_text(text, 'fixed_length', 1000)
            best_result['optimized_params'] = {
                'strategy': 'fixed_length',
                'chunk_size': 1000,
                'note': 'Default fallback - no configuration met quality requirements'
            }
        
        return best_result
    
    def create_adaptive_chunks(self, 
                              text: str, 
                              document_type: str = 'general',
                              **kwargs) -> Dict[str, Any]:
        """
        根据文档类型创建自适应分块
        
        Args:
            text: 要分块的文本
            document_type: 文档类型 ('academic', 'technical', 'narrative', 'general')
            **kwargs: 其他参数
            
        Returns:
            自适应分块结果
        """
        # 根据文档类型调整参数
        type_configs = {
            'academic': {
                'strategy': 'semantic',
                'chunk_size': 1200,
                'split_on_sentences': True,
                'preserve_paragraphs': True
            },
            'technical': {
                'strategy': 'fixed_length',
                'chunk_size': 800,
                'split_on_sentences': True,
                'preserve_paragraphs': False
            },
            'narrative': {
                'strategy': 'semantic',
                'chunk_size': 1500,
                'split_on_sentences': True,
                'preserve_paragraphs': True
            },
            'general': {
                'strategy': 'fixed_length',
                'chunk_size': 1000,
                'split_on_sentences': True,
                'preserve_paragraphs': True
            }
        }
        
        config = type_configs.get(document_type, type_configs['general'])
        config.update(kwargs)  # 允许覆盖默认配置
        
        strategy = config.pop('strategy')
        return self.chunk_text(text, strategy, **config)
    
    def merge_chunks(self, chunks: List[TextChunk], merge_threshold: int = 200) -> List[TextChunk]:
        """
        合并过小的文本块
        
        Args:
            chunks: 要合并的文本块列表
            merge_threshold: 合并阈值（小于此长度的块会被合并）
            
        Returns:
            合并后的文本块列表
        """
        if not chunks:
            return chunks
        
        merged_chunks = []
        current_chunk = chunks[0]
        
        for next_chunk in chunks[1:]:
            if (current_chunk.length < merge_threshold and 
                current_chunk.length + next_chunk.length < merge_threshold * 3):
                
                # 合并块
                merged_content = current_chunk.content + "\n\n" + next_chunk.content
                current_chunk = TextChunk(
                    content=merged_content,
                    start_index=current_chunk.start_index,
                    end_index=next_chunk.end_index,
                    chunk_id="",  # 重新生成
                    metadata={
                        **current_chunk.metadata,
                        **next_chunk.metadata,
                        "merged": True
                    }
                )
            else:
                merged_chunks.append(current_chunk)
                current_chunk = next_chunk
        
        merged_chunks.append(current_chunk)
        return merged_chunks
    
    def split_large_chunks(self, chunks: List[TextChunk], max_size: int = 2000) -> List[TextChunk]:
        """
        分割过大的文本块
        
        Args:
            chunks: 要分割的文本块列表
            max_size: 最大块大小
            
        Returns:
            分割后的文本块列表
        """
        split_chunks = []
        
        for chunk in chunks:
            if chunk.length <= max_size:
                split_chunks.append(chunk)
            else:
                # 使用固定长度分块器分割大块
                splitter = FixedLengthChunker(
                    chunk_size=max_size,
                    split_on_sentences=True
                )
                sub_chunks = splitter.chunk_text(chunk.content, chunk.metadata)
                
                # 调整子块的位置信息
                for sub_chunk in sub_chunks:
                    sub_chunk.start_index += chunk.start_index
                    sub_chunk.end_index += chunk.start_index
                    sub_chunk.metadata.update({"parent_chunk_id": chunk.chunk_id})
                
                split_chunks.extend(sub_chunks)
        
        return split_chunks
    
    def _create_chunker(self, strategy: str, chunk_size: int, **kwargs) -> BaseTextChunker:
        """创建分块器实例"""
        if strategy not in self.available_strategies:
            raise ValueError(f"不支持的分块策略: {strategy}")
        
        chunker_class = self.available_strategies[strategy]
        
        if strategy == 'overlap':
            # 重叠分块器需要基础分块器
            base_strategy = kwargs.get('base_strategy', 'fixed_length')
            base_chunker = self._create_chunker(base_strategy, chunk_size, **kwargs)
            return OverlapChunker(base_chunker, **kwargs)
        else:
            return chunker_class(chunk_size, **kwargs)
    
    def get_available_strategies(self) -> List[str]:
        """获取可用的分块策略"""
        return list(self.available_strategies.keys())
    
    def get_strategy_info(self, strategy: str) -> Dict[str, Any]:
        """获取策略信息"""
        if strategy not in self.available_strategies:
            return {"error": "策略不存在"}
        
        # 创建一个示例分块器来获取信息
        chunker = self._create_chunker(strategy, 1000)
        return chunker.get_chunker_info()