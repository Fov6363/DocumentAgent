import re
from typing import Dict, Any, List
from .base import BaseDocumentProcessor


class DocumentCleaner:
    """文档内容清洗和预处理器"""
    
    def __init__(self):
        self.min_line_length = 3  # 最小行长度
        self.min_paragraph_length = 10  # 最小段落长度
    
    def clean_text(self, text: str, options: Dict[str, bool] = None) -> str:
        """清洗文本内容"""
        if options is None:
            options = {
                "remove_extra_whitespace": True,
                "remove_empty_lines": True,
                "remove_special_chars": False,
                "normalize_unicode": True,
                "remove_urls": False,
                "remove_emails": False,
                "standardize_quotes": True,
                "remove_short_lines": True
            }
        
        cleaned_text = text
        
        # Unicode标准化
        if options.get("normalize_unicode", True):
            cleaned_text = self._normalize_unicode(cleaned_text)
        
        # 移除多余空白字符
        if options.get("remove_extra_whitespace", True):
            cleaned_text = self._remove_extra_whitespace(cleaned_text)
        
        # 标准化引号
        if options.get("standardize_quotes", True):
            cleaned_text = self._standardize_quotes(cleaned_text)
        
        # 移除URL
        if options.get("remove_urls", False):
            cleaned_text = self._remove_urls(cleaned_text)
        
        # 移除邮箱
        if options.get("remove_emails", False):
            cleaned_text = self._remove_emails(cleaned_text)
        
        # 移除特殊字符
        if options.get("remove_special_chars", False):
            cleaned_text = self._remove_special_chars(cleaned_text)
        
        # 移除空行
        if options.get("remove_empty_lines", True):
            cleaned_text = self._remove_empty_lines(cleaned_text)
        
        # 移除过短的行
        if options.get("remove_short_lines", True):
            cleaned_text = self._remove_short_lines(cleaned_text)
        
        return cleaned_text.strip()
    
    def preprocess_for_embedding(self, text: str) -> str:
        """为向量化预处理文本"""
        # 清洗选项，更适合向量化
        options = {
            "remove_extra_whitespace": True,
            "remove_empty_lines": True,
            "remove_special_chars": False,
            "normalize_unicode": True,
            "remove_urls": True,
            "remove_emails": True,
            "standardize_quotes": True,
            "remove_short_lines": True
        }
        
        cleaned_text = self.clean_text(text, options)
        
        # 移除代码块（对于某些文档类型）
        cleaned_text = self._remove_code_blocks(cleaned_text)
        
        # 移除表格标记
        cleaned_text = self._clean_table_markup(cleaned_text)
        
        return cleaned_text
    
    def extract_structure(self, text: str) -> Dict[str, Any]:
        """提取文档结构信息"""
        structure = {
            "paragraphs": [],
            "headings": [],
            "lists": [],
            "code_blocks": [],
            "tables": []
        }
        
        lines = text.split('\n')
        current_paragraph = []
        
        for line in lines:
            line = line.strip()
            if not line:
                if current_paragraph:
                    paragraph_text = ' '.join(current_paragraph)
                    if len(paragraph_text) >= self.min_paragraph_length:
                        structure["paragraphs"].append(paragraph_text)
                    current_paragraph = []
                continue
            
            # 检测标题（Markdown格式）
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', line)
            if heading_match:
                level = len(heading_match.group(1))
                text = heading_match.group(2)
                structure["headings"].append({"level": level, "text": text})
                continue
            
            # 检测列表项
            if re.match(r'^[\*\-\+]\s+', line) or re.match(r'^\d+\.\s+', line):
                structure["lists"].append(line)
                continue
            
            # 检测代码块
            if line.startswith('```'):
                structure["code_blocks"].append(line)
                continue
            
            # 普通文本行
            current_paragraph.append(line)
        
        # 处理最后的段落
        if current_paragraph:
            paragraph_text = ' '.join(current_paragraph)
            if len(paragraph_text) >= self.min_paragraph_length:
                structure["paragraphs"].append(paragraph_text)
        
        return structure
    
    def _normalize_unicode(self, text: str) -> str:
        """Unicode标准化"""
        import unicodedata
        return unicodedata.normalize('NFKC', text)
    
    def _remove_extra_whitespace(self, text: str) -> str:
        """移除多余的空白字符"""
        # 移除行内多余空格
        text = re.sub(r'\s+', ' ', text)
        # 移除行尾空格
        text = re.sub(r' +\n', '\n', text)
        # 标准化换行
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        return text
    
    def _standardize_quotes(self, text: str) -> str:
        """标准化引号"""
        # 转换各种引号为标准引号
        text = re.sub(r'["""]', '"', text)
        text = re.sub(r"[''']", "'", text)
        return text
    
    def _remove_urls(self, text: str) -> str:
        """移除URL"""
        url_pattern = r'https?://\S+|www\.\S+'
        return re.sub(url_pattern, '', text)
    
    def _remove_emails(self, text: str) -> str:
        """移除邮箱地址"""
        email_pattern = r'\S+@\S+\.\S+'
        return re.sub(email_pattern, '', text)
    
    def _remove_special_chars(self, text: str) -> str:
        """移除特殊字符（保留基本标点）"""
        # 保留基本标点和字母数字
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)\[\]\"\']+', '', text)
        return text
    
    def _remove_empty_lines(self, text: str) -> str:
        """移除空行"""
        lines = text.split('\n')
        non_empty_lines = [line for line in lines if line.strip()]
        return '\n'.join(non_empty_lines)
    
    def _remove_short_lines(self, text: str) -> str:
        """移除过短的行"""
        lines = text.split('\n')
        filtered_lines = []
        
        for line in lines:
            # 保留标题、列表项等特殊格式
            if (re.match(r'^#+\s', line) or  # 标题
                re.match(r'^[\*\-\+]\s', line) or  # 无序列表
                re.match(r'^\d+\.\s', line) or  # 有序列表
                len(line.strip()) >= self.min_line_length):
                filtered_lines.append(line)
        
        return '\n'.join(filtered_lines)
    
    def _remove_code_blocks(self, text: str) -> str:
        """移除代码块"""
        # 移除三重反引号代码块
        text = re.sub(r'```[\s\S]*?```', '', text)
        # 移除行内代码
        text = re.sub(r'`[^`]+`', '', text)
        return text
    
    def _clean_table_markup(self, text: str) -> str:
        """清理表格标记"""
        # 移除Markdown表格分隔符
        text = re.sub(r'\|[\s\-\|:]*\|', '', text)
        # 移除剩余的表格边界
        text = re.sub(r'^\||\|$', '', text, flags=re.MULTILINE)
        return text