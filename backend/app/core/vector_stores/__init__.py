"""
向量化存储模块

提供文档向量化、存储和检索功能，支持多种向量数据库和相似度计算方法。

主要组件:
- BaseVectorStore: 向量存储抽象基类
- VectorDocument: 向量文档数据模型
- EmbeddingManager: 向量化管理器
- ChromaVectorStore: ChromaDB向量存储实现
- SimilarityCalculator: 高性能相似度计算器
- VectorStoreManager: 统一管理接口
"""

from .base import (
    BaseVectorStore,
    VectorDocument,
    SearchResult
)

from .embeddings import (
    EmbeddingManager,
    EmbeddingConfig,
    BaseEmbeddingProvider,
    OpenAIEmbeddingProvider,
    SentenceTransformersProvider
)

from .chroma_store import ChromaVectorStore

from .similarity import (
    SimilarityCalculator,
    SimilarityConfig,
    SimilarityMetric,
    MultiMetricSimilarityCalculator,
    calculate_cosine_similarity,
    batch_cosine_similarity,
    create_similarity_calculator
)

from .vector_manager import VectorStoreManager

__all__ = [
    # Base classes
    "BaseVectorStore",
    "VectorDocument",
    "SearchResult",

    # Embedding components
    "EmbeddingManager",
    "EmbeddingConfig",
    "BaseEmbeddingProvider",
    "OpenAIEmbeddingProvider",
    "SentenceTransformersProvider",

    # Vector store implementations
    "ChromaVectorStore",

    # Similarity components
    "SimilarityCalculator",
    "SimilarityConfig",
    "SimilarityMetric",
    "MultiMetricSimilarityCalculator",
    "calculate_cosine_similarity",
    "batch_cosine_similarity",
    "create_similarity_calculator",

    # Manager
    "VectorStoreManager"
]

# Version info
__version__ = "1.0.0"

# Quick factory functions for common use cases
async def create_chroma_manager(collection_name: str = "default",
                              persist_directory: str = "./chroma_db",
                              openai_api_key: str = None,
                              embedding_model: str = "text-embedding-ada-002",
                              **kwargs) -> VectorStoreManager:
    """
    快速创建基于ChromaDB的向量管理器

    Args:
        collection_name: 集合名称
        persist_directory: 持久化目录
        openai_api_key: OpenAI API密钥
        embedding_model: 向量化模型名称
        **kwargs: 其他配置参数

    Returns:
        配置好的VectorStoreManager实例
    """
    return await VectorStoreManager.create_chroma_manager(
        collection_name=collection_name,
        persist_directory=persist_directory,
        openai_api_key=openai_api_key,
        embedding_model=embedding_model,
        **kwargs
    )


def create_local_embedding_manager(model_name: str = "all-MiniLM-L6-v2",
                                 **kwargs) -> EmbeddingManager:
    """
    创建本地向量化管理器

    Args:
        model_name: 模型名称
        **kwargs: 其他配置参数

    Returns:
        EmbeddingManager实例
    """
    return EmbeddingManager.create_local_provider(
        model_name=model_name,
        **kwargs
    )


def create_openai_embedding_manager(api_key: str,
                                  model_name: str = "text-embedding-ada-002",
                                  **kwargs) -> EmbeddingManager:
    """
    创建OpenAI向量化管理器

    Args:
        api_key: OpenAI API密钥
        model_name: 模型名称
        **kwargs: 其他配置参数

    Returns:
        EmbeddingManager实例
    """
    return EmbeddingManager.create_openai_provider(
        api_key=api_key,
        model_name=model_name,
        **kwargs
    )