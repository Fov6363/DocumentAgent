from typing import Dict, Any, List, Optional
from pathlib import Path
from .pdf_processor import PDFProcessor
from .markdown_processor import MarkdownProcessor
from .txt_processor import TxtProcessor
from .web_processor import WebProcessor
from .document_cleaner import DocumentCleaner


class DocumentManager:
    """文档处理管理器 - 统一文档处理入口"""
    
    def __init__(self):
        self.processors = {
            'pdf': PDFProcessor(),
            'markdown': MarkdownProcessor(),
            'txt': TxtProcessor(),
            'web': WebProcessor()
        }
        self.cleaner = DocumentCleaner()
    
    def process_document(self, source: str, source_type: str = None, clean_options: Dict[str, bool] = None) -> Dict[str, Any]:
        """
        处理文档
        
        Args:
            source: 文件路径或URL
            source_type: 文档类型 ('pdf', 'markdown', 'txt', 'web')，如果为None会自动检测
            clean_options: 文本清洗选项
            
        Returns:
            包含处理结果的字典
        """
        if source_type is None:
            source_type = self._detect_source_type(source)
        
        if source_type not in self.processors:
            raise ValueError(f"不支持的文档类型: {source_type}")
        
        processor = self.processors[source_type]
        
        # 处理文档
        result = processor.process_document(source)
        
        # 清洗文本
        if clean_options is not None:
            result['cleaned_text'] = self.cleaner.clean_text(result['text'], clean_options)
        else:
            result['cleaned_text'] = self.cleaner.clean_text(result['text'])
        
        # 预处理用于向量化的文本
        result['processed_text'] = self.cleaner.preprocess_for_embedding(result['text'])
        
        # 提取文档结构
        result['structure'] = self.cleaner.extract_structure(result['text'])
        
        return result
    
    def process_multiple_documents(self, sources: List[Dict[str, str]], clean_options: Dict[str, bool] = None) -> List[Dict[str, Any]]:
        """
        批量处理文档
        
        Args:
            sources: 文档源列表，每个元素包含 'source' 和可选的 'type'
            clean_options: 文本清洗选项
            
        Returns:
            处理结果列表
        """
        results = []
        
        for source_info in sources:
            try:
                source = source_info['source']
                source_type = source_info.get('type')
                
                result = self.process_document(source, source_type, clean_options)
                result['success'] = True
                results.append(result)
                
            except Exception as e:
                results.append({
                    'source': source_info['source'],
                    'success': False,
                    'error': str(e)
                })
        
        return results
    
    def get_supported_types(self) -> List[str]:
        """获取支持的文档类型列表"""
        return list(self.processors.keys())
    
    def _detect_source_type(self, source: str) -> str:
        """自动检测文档类型"""
        # 检查是否为URL
        if self.processors['web'].can_process(source):
            return 'web'
        
        # 检查文件扩展名
        file_path = Path(source)
        if not file_path.exists():
            raise FileNotFoundError(f"文件不存在: {source}")
        
        extension = file_path.suffix.lower()
        
        # 根据扩展名映射到处理器
        extension_mapping = {
            '.pdf': 'pdf',
            '.md': 'markdown',
            '.markdown': 'markdown',
            '.txt': 'txt',
            '.text': 'txt'
        }
        
        if extension in extension_mapping:
            return extension_mapping[extension]
        
        # 默认按文本文件处理
        return 'txt'
    
    def validate_source(self, source: str, source_type: str = None) -> bool:
        """验证文档源是否有效"""
        try:
            if source_type is None:
                source_type = self._detect_source_type(source)
            
            if source_type not in self.processors:
                return False
            
            processor = self.processors[source_type]
            return processor.can_process(source)
            
        except Exception:
            return False
    
    def get_document_info(self, source: str, source_type: str = None) -> Dict[str, Any]:
        """获取文档基本信息（不提取全文）"""
        if source_type is None:
            source_type = self._detect_source_type(source)
        
        if source_type not in self.processors:
            raise ValueError(f"不支持的文档类型: {source_type}")
        
        processor = self.processors[source_type]
        
        # 只提取元数据
        metadata = processor.extract_metadata(source)
        metadata['source_type'] = source_type
        metadata['source'] = source
        
        return metadata