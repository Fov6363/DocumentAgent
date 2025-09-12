import PyPDF2
from typing import Dict, Any
from pathlib import Path
from .base import BaseDocumentProcessor


class PDFProcessor(BaseDocumentProcessor):
    """PDF文档处理器"""
    
    def __init__(self):
        super().__init__()
        self.supported_extensions = {'.pdf'}
    
    def can_process(self, file_path: str) -> bool:
        """判断是否为PDF文件"""
        return self._get_file_extension(file_path) in self.supported_extensions
    
    def extract_text(self, file_path: str) -> str:
        """从PDF文件中提取文本"""
        text = ""
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text += page.extract_text() + "\n"
                    
        except Exception as e:
            raise Exception(f"PDF文件读取失败: {str(e)}")
        
        return text.strip()
    
    def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        """提取PDF文件元数据"""
        metadata = {
            "file_type": "pdf",
            "file_name": Path(file_path).name,
            "file_size": Path(file_path).stat().st_size,
            "pages": 0,
            "title": None,
            "author": None,
            "subject": None,
            "creator": None,
            "creation_date": None
        }
        
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                # 页数
                metadata["pages"] = len(pdf_reader.pages)
                
                # PDF元信息
                if pdf_reader.metadata:
                    pdf_meta = pdf_reader.metadata
                    metadata["title"] = pdf_meta.get('/Title', None)
                    metadata["author"] = pdf_meta.get('/Author', None) 
                    metadata["subject"] = pdf_meta.get('/Subject', None)
                    metadata["creator"] = pdf_meta.get('/Creator', None)
                    metadata["creation_date"] = pdf_meta.get('/CreationDate', None)
                    
        except Exception as e:
            print(f"提取PDF元数据时出错: {str(e)}")
        
        return metadata