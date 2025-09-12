import chardet
from typing import Dict, Any
from pathlib import Path
from .base import BaseDocumentProcessor


class TxtProcessor(BaseDocumentProcessor):
    """TXT文本处理器"""
    
    def __init__(self):
        super().__init__()
        self.supported_extensions = {'.txt', '.text'}
    
    def can_process(self, file_path: str) -> bool:
        """判断是否为TXT文件"""
        return self._get_file_extension(file_path) in self.supported_extensions
    
    def extract_text(self, file_path: str) -> str:
        """从TXT文件中提取文本"""
        try:
            # 检测文件编码
            encoding = self._detect_encoding(file_path)
            
            with open(file_path, 'r', encoding=encoding) as file:
                content = file.read()
            
            return content
            
        except Exception as e:
            raise Exception(f"TXT文件读取失败: {str(e)}")
    
    def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        """提取TXT文件元数据"""
        metadata = {
            "file_type": "txt",
            "file_name": Path(file_path).name,
            "file_size": Path(file_path).stat().st_size,
            "encoding": None,
            "line_count": 0,
            "word_count": 0,
            "char_count": 0,
            "empty_lines": 0,
            "max_line_length": 0
        }
        
        try:
            # 检测编码
            encoding = self._detect_encoding(file_path)
            metadata["encoding"] = encoding
            
            with open(file_path, 'r', encoding=encoding) as file:
                lines = file.readlines()
            
            # 统计信息
            metadata["line_count"] = len(lines)
            metadata["empty_lines"] = sum(1 for line in lines if not line.strip())
            
            content = ''.join(lines)
            metadata["char_count"] = len(content)
            metadata["word_count"] = len(content.split())
            
            if lines:
                metadata["max_line_length"] = max(len(line.rstrip('\n\r')) for line in lines)
            
        except Exception as e:
            print(f"提取TXT元数据时出错: {str(e)}")
        
        return metadata
    
    def _detect_encoding(self, file_path: str) -> str:
        """检测文件编码"""
        try:
            with open(file_path, 'rb') as file:
                raw_data = file.read()
                result = chardet.detect(raw_data)
                encoding = result.get('encoding', 'utf-8')
                
                # 如果检测到的编码置信度太低，使用utf-8
                if result.get('confidence', 0) < 0.7:
                    encoding = 'utf-8'
                    
                return encoding
                
        except Exception:
            # 检测失败时默认使用utf-8
            return 'utf-8'