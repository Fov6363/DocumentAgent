from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import uuid
from datetime import datetime


@dataclass
class VectorDocument:
    """向量文档数据模型"""
    id: str                                # 文档唯一标识
    content: str                          # 文档内容
    embedding: Optional[List[float]] = None  # 向量表示
    metadata: Optional[Dict[str, Any]] = None  # 文档元数据
    source: Optional[str] = None          # 文档来源
    chunk_index: Optional[int] = None     # 分块索引
    created_at: Optional[datetime] = None # 创建时间

    def __post_init__(self):
        """初始化后处理"""
        if not self.id:
            self.id = str(uuid.uuid4())
        if self.metadata is None:
            self.metadata = {}
        if self.created_at is None:
            self.created_at = datetime.now()

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "id": self.id,
            "content": self.content,
            "embedding": self.embedding,
            "metadata": self.metadata,
            "source": self.source,
            "chunk_index": self.chunk_index,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }


@dataclass
class SearchResult:
    """搜索结果数据模型"""
    document: VectorDocument           # 匹配的文档
    similarity_score: float           # 相似度分数
    rank: int                        # 排名

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "document": self.document.to_dict(),
            "similarity_score": self.similarity_score,
            "rank": self.rank
        }


class BaseVectorStore(ABC):
    """向量存储基础抽象类"""

    def __init__(self, collection_name: str = "default", **kwargs):
        self.collection_name = collection_name
        self.config = kwargs

    @abstractmethod
    async def initialize(self) -> None:
        """初始化向量存储"""
        pass

    @abstractmethod
    async def add_documents(self, documents: List[VectorDocument]) -> List[str]:
        """
        添加文档到向量存储

        Args:
            documents: 要添加的文档列表

        Returns:
            添加的文档ID列表
        """
        pass

    @abstractmethod
    async def add_document(self, document: VectorDocument) -> str:
        """
        添加单个文档到向量存储

        Args:
            document: 要添加的文档

        Returns:
            文档ID
        """
        pass

    @abstractmethod
    async def search_similar(self,
                           query_embedding: List[float],
                           k: int = 5,
                           filter_metadata: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """
        搜索相似文档

        Args:
            query_embedding: 查询向量
            k: 返回结果数量
            filter_metadata: 元数据过滤条件

        Returns:
            搜索结果列表
        """
        pass

    @abstractmethod
    async def search_by_text(self,
                           query_text: str,
                           k: int = 5,
                           filter_metadata: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """
        通过文本搜索相似文档

        Args:
            query_text: 查询文本
            k: 返回结果数量
            filter_metadata: 元数据过滤条件

        Returns:
            搜索结果列表
        """
        pass

    @abstractmethod
    async def get_document(self, doc_id: str) -> Optional[VectorDocument]:
        """
        获取指定文档

        Args:
            doc_id: 文档ID

        Returns:
            文档对象或None
        """
        pass

    @abstractmethod
    async def delete_document(self, doc_id: str) -> bool:
        """
        删除指定文档

        Args:
            doc_id: 文档ID

        Returns:
            删除是否成功
        """
        pass

    @abstractmethod
    async def delete_documents(self, doc_ids: List[str]) -> int:
        """
        批量删除文档

        Args:
            doc_ids: 文档ID列表

        Returns:
            成功删除的文档数量
        """
        pass

    @abstractmethod
    async def update_document(self, doc_id: str, document: VectorDocument) -> bool:
        """
        更新文档

        Args:
            doc_id: 文档ID
            document: 新的文档内容

        Returns:
            更新是否成功
        """
        pass

    @abstractmethod
    async def list_documents(self,
                           limit: int = 100,
                           offset: int = 0,
                           filter_metadata: Optional[Dict[str, Any]] = None) -> List[VectorDocument]:
        """
        列出文档

        Args:
            limit: 限制返回数量
            offset: 偏移量
            filter_metadata: 元数据过滤条件

        Returns:
            文档列表
        """
        pass

    @abstractmethod
    async def count_documents(self, filter_metadata: Optional[Dict[str, Any]] = None) -> int:
        """
        统计文档数量

        Args:
            filter_metadata: 元数据过滤条件

        Returns:
            文档数量
        """
        pass

    @abstractmethod
    async def clear_collection(self) -> None:
        """清空集合"""
        pass

    @abstractmethod
    async def get_collection_info(self) -> Dict[str, Any]:
        """
        获取集合信息

        Returns:
            集合信息字典
        """
        pass

    async def health_check(self) -> Dict[str, Any]:
        """
        健康检查

        Returns:
            健康状态信息
        """
        try:
            info = await self.get_collection_info()
            return {
                "status": "healthy",
                "collection_name": self.collection_name,
                "document_count": await self.count_documents(),
                "info": info
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "collection_name": self.collection_name
            }