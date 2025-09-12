import requests
from bs4 import BeautifulSoup
from typing import Dict, Any
from urllib.parse import urljoin, urlparse
from .base import BaseDocumentProcessor


class WebProcessor(BaseDocumentProcessor):
    """网页内容处理器"""
    
    def __init__(self):
        super().__init__()
        self.supported_extensions = set()  # 网页不基于文件扩展名
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
    
    def can_process(self, url: str) -> bool:
        """判断是否为有效的URL"""
        try:
            parsed = urlparse(url)
            return bool(parsed.netloc) and parsed.scheme in ['http', 'https']
        except:
            return False
    
    def extract_text(self, url: str) -> str:
        """从网页中提取文本内容"""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # 移除脚本和样式标签
            for script in soup(["script", "style", "nav", "header", "footer", "aside"]):
                script.decompose()
            
            # 提取主要内容
            text_content = self._extract_main_content(soup)
            
            return text_content.strip()
            
        except Exception as e:
            raise Exception(f"网页内容提取失败: {str(e)}")
    
    def extract_metadata(self, url: str) -> Dict[str, Any]:
        """提取网页元数据"""
        metadata = {
            "file_type": "web",
            "url": url,
            "title": None,
            "description": None,
            "keywords": None,
            "author": None,
            "language": None,
            "content_length": 0,
            "links": [],
            "images": [],
            "headings": []
        }
        
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # 基本元信息
            metadata["title"] = self._get_title(soup)
            metadata["description"] = self._get_meta_content(soup, "description")
            metadata["keywords"] = self._get_meta_content(soup, "keywords")
            metadata["author"] = self._get_meta_content(soup, "author")
            metadata["language"] = soup.get("lang") or self._get_meta_content(soup, "language")
            
            # 内容统计
            text_content = self._extract_main_content(soup)
            metadata["content_length"] = len(text_content)
            
            # 提取链接
            links = []
            for link in soup.find_all('a', href=True):
                href = link.get('href')
                text = link.get_text(strip=True)
                if href and text:
                    absolute_url = urljoin(url, href)
                    links.append({"text": text, "url": absolute_url})
            metadata["links"] = links[:20]  # 限制数量
            
            # 提取图片
            images = []
            for img in soup.find_all('img', src=True):
                src = img.get('src')
                alt = img.get('alt', '')
                if src:
                    absolute_url = urljoin(url, src)
                    images.append({"alt": alt, "src": absolute_url})
            metadata["images"] = images[:10]  # 限制数量
            
            # 提取标题结构
            headings = []
            for i in range(1, 7):
                for heading in soup.find_all(f'h{i}'):
                    text = heading.get_text(strip=True)
                    if text:
                        headings.append({"level": i, "text": text})
            metadata["headings"] = headings
            
        except Exception as e:
            print(f"提取网页元数据时出错: {str(e)}")
        
        return metadata
    
    def _extract_main_content(self, soup: BeautifulSoup) -> str:
        """提取网页主要内容"""
        # 尝试找到主要内容区域
        main_selectors = [
            'main', 'article', '.content', '#content', 
            '.main-content', '.post-content', '.entry-content'
        ]
        
        main_content = None
        for selector in main_selectors:
            main_content = soup.select_one(selector)
            if main_content:
                break
        
        # 如果找不到主要内容区域，使用body
        if not main_content:
            main_content = soup.find('body') or soup
        
        # 提取文本
        text = main_content.get_text(separator='\n', strip=True)
        
        # 清理多余的空白
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        return '\n'.join(lines)
    
    def _get_title(self, soup: BeautifulSoup) -> str:
        """获取网页标题"""
        title_tag = soup.find('title')
        if title_tag:
            return title_tag.get_text(strip=True)
        
        # 尝试Open Graph标题
        og_title = soup.find('meta', property='og:title')
        if og_title:
            return og_title.get('content', '')
        
        # 尝试h1标签
        h1 = soup.find('h1')
        if h1:
            return h1.get_text(strip=True)
        
        return ""
    
    def _get_meta_content(self, soup: BeautifulSoup, name: str) -> str:
        """获取meta标签内容"""
        meta = soup.find('meta', attrs={'name': name})
        if meta:
            return meta.get('content', '')
        
        meta = soup.find('meta', attrs={'property': f'og:{name}'})
        if meta:
            return meta.get('content', '')
        
        return ""