# 文档处理模块 (Document Processors)

## 概述

文档处理模块提供了统一的文档解析、清洗和预处理功能，支持多种文档格式的处理。

## 功能特性

- ✅ PDF文档解析
- ✅ Markdown文档解析  
- ✅ TXT文本解析
- ✅ 网页内容抓取解析
- ✅ 文档内容清洗和预处理
- ✅ 统一的文档处理管理接口

## 模块结构

```
document_processors/
├── __init__.py              # 模块导出
├── base.py                  # 基础抽象类
├── pdf_processor.py         # PDF处理器
├── markdown_processor.py    # Markdown处理器
├── txt_processor.py         # TXT处理器
├── web_processor.py         # 网页处理器
├── document_cleaner.py      # 文档清洗器
└── document_manager.py      # 文档管理器
```

## 使用示例

### 基本用法

```python
from app.core.document_processors import DocumentManager

# 创建文档管理器
manager = DocumentManager()

# 处理单个文档
result = manager.process_document('document.pdf')

# 获取处理结果
text = result['text']                    # 原始文本
cleaned_text = result['cleaned_text']    # 清洗后文本  
processed_text = result['processed_text'] # 预处理文本
metadata = result['metadata']            # 元数据
structure = result['structure']          # 文档结构
```

### 批量处理

```python
sources = [
    {'source': 'doc1.pdf', 'type': 'pdf'},
    {'source': 'doc2.md', 'type': 'markdown'},
    {'source': 'https://example.com', 'type': 'web'}
]

results = manager.process_multiple_documents(sources)
```

### 自定义清洗选项

```python
clean_options = {
    "remove_extra_whitespace": True,
    "remove_empty_lines": True,
    "remove_special_chars": False,
    "normalize_unicode": True,
    "remove_urls": True,
    "remove_emails": True,
    "standardize_quotes": True,
    "remove_short_lines": True
}

result = manager.process_document('document.txt', clean_options=clean_options)
```

## 支持的文档格式

### PDF文档
- 文件扩展名: `.pdf`
- 功能: 文本提取、页数统计、元数据提取
- 依赖: PyPDF2

### Markdown文档  
- 文件扩展名: `.md`, `.markdown`
- 功能: 标题提取、链接提取、图片提取、代码块统计
- 依赖: markdown

### TXT文本
- 文件扩展名: `.txt`, `.text`
- 功能: 编码检测、行数统计、字符统计
- 依赖: chardet

### 网页内容
- 支持: HTTP/HTTPS URL
- 功能: 内容抓取、元数据提取、链接提取
- 依赖: requests, BeautifulSoup4

## 文档清洗功能

### 基础清洗
- 移除多余空白字符
- 移除空行
- Unicode标准化
- 引号标准化

### 高级清洗
- URL移除
- 邮箱地址移除
- 特殊字符过滤
- 短行过滤

### 预处理功能
- 代码块移除
- 表格标记清理
- 结构信息提取

## API参考

### DocumentManager

#### 方法

- `process_document(source, source_type=None, clean_options=None)`: 处理单个文档
- `process_multiple_documents(sources, clean_options=None)`: 批量处理文档
- `get_supported_types()`: 获取支持的文档类型
- `validate_source(source, source_type=None)`: 验证文档源
- `get_document_info(source, source_type=None)`: 获取文档基本信息

#### 返回格式

```python
{
    "text": "原始文本内容",
    "cleaned_text": "清洗后文本内容", 
    "processed_text": "预处理文本内容",
    "metadata": {
        "file_type": "文档类型",
        "file_name": "文件名",
        "file_size": "文件大小",
        # ... 其他元数据
    },
    "structure": {
        "paragraphs": ["段落列表"],
        "headings": [{"level": 1, "text": "标题"}],
        "lists": ["列表项"],
        # ... 其他结构信息
    },
    "file_path": "文件路径"
}
```

## 扩展开发

### 添加新的文档处理器

1. 继承 `BaseDocumentProcessor` 类
2. 实现必要的抽象方法：
   - `can_process(file_path)`: 判断是否支持处理
   - `extract_text(file_path)`: 提取文本内容  
   - `extract_metadata(file_path)`: 提取元数据

3. 在 `DocumentManager` 中注册新处理器

### 示例

```python
from .base import BaseDocumentProcessor

class CustomProcessor(BaseDocumentProcessor):
    def __init__(self):
        super().__init__()
        self.supported_extensions = {'.custom'}
    
    def can_process(self, file_path: str) -> bool:
        return self._get_file_extension(file_path) in self.supported_extensions
    
    def extract_text(self, file_path: str) -> str:
        # 实现文本提取逻辑
        pass
    
    def extract_metadata(self, file_path: str) -> Dict[str, Any]:
        # 实现元数据提取逻辑
        pass
```