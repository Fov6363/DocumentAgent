import re
import markdown
from typing import Dict, Any
from pathlib import Path
from .base import BaseDocumentProcessor


class MarkdownProcessor(BaseDocumentProcessor):
    """Markdown文档处理器"""
    
    def __init__(self):
        super().__init__()
        self.supported_extensions = {'.md', '.markdown'}
    
    def can_process(self, file_path: str) -> bool:
        """判断是否为Markdown文件"""
        return self._get_file_extension(file_path) in self.supported_extensions
    
    def extract_text(self, file_path: str) -> str:
        """从Markdown文件中提取纯文本"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            # 保留原始markdown格式的内容
            return content
            
        except Exception as e:
            raise Exception(f"Markdown文件读取失败: {str(e)}")
    
    def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        """提取Markdown文件元数据"""
        metadata = {
            "file_type": "markdown",
            "file_name": Path(file_path).name,
            "file_size": Path(file_path).stat().st_size,
            "headers": [],
            "links": [],
            "images": [],
            "code_blocks": 0,
            "word_count": 0,
            "frontmatter": {}
        }
        
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            # 提取frontmatter
            frontmatter_match = re.match(r'^---\n(.*?)\n---\n', content, re.DOTALL)
            if frontmatter_match:
                frontmatter_text = frontmatter_match.group(1)
                # 简单解析YAML frontmatter
                for line in frontmatter_text.split('\n'):
                    if ':' in line:
                        key, value = line.split(':', 1)
                        metadata["frontmatter"][key.strip()] = value.strip()
            
            # 提取标题
            headers = re.findall(r'^(#{1,6})\s+(.+)$', content, re.MULTILINE)
            metadata["headers"] = [{"level": len(h[0]), "text": h[1]} for h in headers]
            
            # 提取链接
            links = re.findall(r'\[([^\]]+)\]\(([^)]+)\)', content)
            metadata["links"] = [{"text": link[0], "url": link[1]} for link in links]
            
            # 提取图片
            images = re.findall(r'!\[([^\]]*)\]\(([^)]+)\)', content)
            metadata["images"] = [{"alt": img[0], "src": img[1]} for img in images]
            
            # 统计代码块数量
            code_blocks = len(re.findall(r'```[\s\S]*?```', content))
            metadata["code_blocks"] = code_blocks
            
            # 单词计数
            plain_text = re.sub(r'[#*`_\[\]()]', '', content)
            words = plain_text.split()
            metadata["word_count"] = len(words)
            
        except Exception as e:
            print(f"提取Markdown元数据时出错: {str(e)}")
        
        return metadata
    
    def convert_to_html(self, file_path: str) -> str:
        """将Markdown转换为HTML"""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            md = markdown.Markdown(extensions=['tables', 'codehilite', 'toc'])
            html = md.convert(content)
            return html
            
        except Exception as e:
            raise Exception(f"Markdown转HTML失败: {str(e)}")