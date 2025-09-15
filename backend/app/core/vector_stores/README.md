# 向量化存储模块

这个模块提供了完整的文档向量化、存储和检索功能，支持多种向量数据库和相似度计算方法。

## 功能特性

- 🚀 **多种Embedding提供者**：支持OpenAI、SentenceTransformers等
- 📊 **多种相似度计算**：余弦相似度、欧几里得距离、点积等
- 🔍 **高性能检索**：基于FAISS的快速相似度搜索
- 💾 **ChromaDB集成**：持久化向量存储
- 🔧 **灵活配置**：支持多种配置选项和优化策略
- 📝 **完整元数据**：支持复杂的元数据过滤和查询

## 快速开始

### 1. 安装依赖

```bash
pip install chromadb sentence-transformers numpy faiss-cpu openai
```

### 2. 基础使用

```python
import asyncio
from app.core.vector_stores import create_chroma_manager

async def main():
    # 创建向量管理器（使用本地模型）
    manager = await create_chroma_manager(
        collection_name="my_documents",
        persist_directory="./vector_db",
        openai_api_key=None  # 使用本地SentenceTransformers
    )

    # 添加文档
    doc_ids = await manager.add_documents([
        "人工智能是计算机科学的重要分支",
        "机器学习让计算机能从数据中学习"
    ])

    # 搜索相似文档
    results = await manager.search("什么是AI？", k=5)
    for result in results:
        print(f"[{result.similarity_score:.3f}] {result.document.content}")

asyncio.run(main())
```

### 3. 使用OpenAI Embedding

```python
# 使用OpenAI的embedding模型
manager = await create_chroma_manager(
    collection_name="openai_docs",
    openai_api_key="your-api-key",
    embedding_model="text-embedding-ada-002"
)
```

## 高级功能

### 与文本分块集成

```python
from app.core.text_chunkers import ChunkManager

# 分块长文档
chunk_manager = ChunkManager()
result = chunk_manager.chunk_text(
    text=long_document,
    strategy='semantic',
    chunk_size=1000
)

# 转换为TextChunk对象并存储
chunks = [TextChunk(**chunk) for chunk in result['chunks']]
await manager.add_text_chunks(
    chunks=chunks,
    source="长文档.pdf",
    metadata={"document_type": "academic"}
)
```

### 相似度计算优化

```python
from app.core.vector_stores.similarity import (
    SimilarityCalculator,
    SimilarityConfig,
    SimilarityMetric
)

# 创建高性能相似度计算器
config = SimilarityConfig(
    metric=SimilarityMetric.COSINE,
    use_faiss=True,
    faiss_index_type="IndexIVFFlat"
)
calculator = SimilarityCalculator(config)

# 构建FAISS索引加速搜索
await calculator.build_faiss_index(vectors, doc_ids)
results = await calculator.faiss_search(query_vector, k=10)
```

### 批量处理

```python
# 批量向量化
embedding_manager = manager.embedding_manager
embeddings = await embedding_manager.embed_documents([
    "文档1内容",
    "文档2内容",
    "文档3内容"
])

# 批量相似度计算
similarities = await embedding_manager.batch_cosine_similarity(
    query_vector, document_vectors
)
```

## 模块架构

```
vector_stores/
├── base.py                 # 抽象基类和数据模型
├── embeddings.py          # 向量化功能
├── chroma_store.py        # ChromaDB存储实现
├── similarity.py          # 相似度计算优化
├── vector_manager.py      # 统一管理接口
└── __init__.py           # 模块导出
```

### 核心组件

1. **BaseVectorStore**: 向量存储的抽象接口
2. **VectorDocument**: 向量文档数据模型
3. **EmbeddingManager**: 向量化管理器，支持多种提供者
4. **ChromaVectorStore**: ChromaDB的具体实现
5. **SimilarityCalculator**: 高性能相似度计算
6. **VectorStoreManager**: 统一的管理接口

## 配置选项

### Embedding配置

```python
from app.core.vector_stores.embeddings import EmbeddingConfig

config = EmbeddingConfig(
    model_name="text-embedding-ada-002",
    api_key="your-key",
    batch_size=100,
    max_retries=3,
    rate_limit_delay=0.1
)
```

### 相似度配置

```python
from app.core.vector_stores.similarity import SimilarityConfig, SimilarityMetric

config = SimilarityConfig(
    metric=SimilarityMetric.COSINE,
    normalize_vectors=True,
    use_faiss=True,
    faiss_index_type="IndexFlatIP"
)
```

## 性能优化建议

1. **使用FAISS索引**：对于大量文档，启用FAISS可显著提升搜索速度
2. **批量处理**：使用批量API可减少网络开销
3. **合理的chunk size**：根据应用场景选择合适的文本块大小
4. **缓存向量**：预计算并缓存常用查询的向量
5. **元数据过滤**：使用元数据过滤可减少搜索范围

## 测试

运行快速测试：
```bash
python quick_test.py
```

运行完整测试：
```bash
python test_vector_store.py
```

## 最佳实践

1. **文档预处理**：清理文本，去除无关字符
2. **合理分块**：使用语义分块保持内容完整性
3. **元数据设计**：设计有意义的元数据便于过滤和管理
4. **定期备份**：使用backup功能定期备份重要数据
5. **监控性能**：使用health_check监控系统状态

## 故障排除

### 常见问题

1. **ChromaDB初始化失败**
   - 检查persist_directory权限
   - 确保ChromaDB版本兼容

2. **OpenAI API错误**
   - 验证API密钥有效性
   - 检查网络连接和速率限制

3. **内存不足**
   - 减少batch_size
   - 使用FAISS索引优化内存使用

4. **搜索结果不准确**
   - 调整相似度阈值
   - 尝试不同的embedding模型
   - 优化文本预处理和分块策略

## 版本历史

- v1.0.0: 初始版本，支持基础向量存储和检索功能