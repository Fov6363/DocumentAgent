from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path


class BaseDocumentProcessor(ABC):
    """文档处理器基础抽象类"""
    
    def __init__(self):
        self.supported_extensions = set()
    
    @abstractmethod
    def can_process(self, file_path: str) -> bool:
        """判断是否支持处理该文件类型"""
        pass
    
    @abstractmethod
    def extract_text(self, file_path: str) -> str:
        """提取文档文本内容"""
        pass
    
    @abstractmethod
    def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        """提取文档元数据"""
        pass
    
    def process_document(self, file_path: str) -> Dict[str, Any]:
        """处理文档，返回文本内容和元数据"""
        if not self.can_process(file_path):
            raise ValueError(f"不支持的文件类型: {file_path}")
        
        text = self.extract_text(file_path)
        metadata = self.extract_metadata(file_path)
        
        return {
            "text": text,
            "metadata": metadata,
            "file_path": file_path
        }
    
    def _get_file_extension(self, file_path: str) -> str:
        """获取文件扩展名"""
        return Path(file_path).suffix.lower()