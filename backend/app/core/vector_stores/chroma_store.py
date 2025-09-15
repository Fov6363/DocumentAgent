import chromadb
from chromadb.config import Settings
from typing import List, Dict, Any, Optional
import logging
import json
import asyncio
from datetime import datetime

from .base import BaseVectorStore, VectorDocument, SearchResult
from .embeddings import EmbeddingManager

logger = logging.getLogger(__name__)


class ChromaVectorStore(BaseVectorStore):
    """基于ChromaDB的向量存储实现"""

    def __init__(self,
                 collection_name: str = "default",
                 persist_directory: str = "./chroma_db",
                 embedding_manager: Optional[EmbeddingManager] = None,
                 **kwargs):
        super().__init__(collection_name, **kwargs)
        self.persist_directory = persist_directory
        self.embedding_manager = embedding_manager
        self.client = None
        self.collection = None

    async def initialize(self) -> None:
        """初始化ChromaDB连接和集合"""
        try:
            # 创建ChromaDB客户端
            self.client = chromadb.PersistentClient(
                path=self.persist_directory,
                settings=Settings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )

            # 获取或创建集合
            try:
                self.collection = self.client.get_collection(name=self.collection_name)
                logger.info(f"Loaded existing collection: {self.collection_name}")
            except ValueError:
                # 集合不存在，创建新集合
                if self.embedding_manager:
                    # 使用自定义embedding函数
                    self.collection = self.client.create_collection(
                        name=self.collection_name,
                        metadata={"created_at": datetime.now().isoformat()}
                    )
                else:
                    # 使用ChromaDB默认的embedding函数
                    self.collection = self.client.create_collection(
                        name=self.collection_name,
                        metadata={"created_at": datetime.now().isoformat()}
                    )
                logger.info(f"Created new collection: {self.collection_name}")

        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise

    async def add_documents(self, documents: List[VectorDocument]) -> List[str]:
        """批量添加文档"""
        if not documents:
            return []

        if self.collection is None:
            await self.initialize()

        try:
            ids = []
            contents = []
            metadatas = []
            embeddings = []

            for doc in documents:
                ids.append(doc.id)
                contents.append(doc.content)

                # 准备元数据，确保所有值都是JSON可序列化的
                metadata = self._prepare_metadata(doc)
                metadatas.append(metadata)

                # 处理向量
                if doc.embedding:
                    embeddings.append(doc.embedding)
                elif self.embedding_manager:
                    # 如果没有向量但有embedding_manager，生成向量
                    embedding = await self.embedding_manager.embed_document(doc.content)
                    embeddings.append(embedding)
                    doc.embedding = embedding  # 更新原文档

            # 批量添加到ChromaDB
            if embeddings and self.embedding_manager:
                # 使用预计算的embeddings
                self.collection.add(
                    ids=ids,
                    documents=contents,
                    metadatas=metadatas,
                    embeddings=embeddings
                )
            else:
                # 让ChromaDB自动生成embeddings
                self.collection.add(
                    ids=ids,
                    documents=contents,
                    metadatas=metadatas
                )

            logger.info(f"Successfully added {len(documents)} documents to collection")
            return ids

        except Exception as e:
            logger.error(f"Failed to add documents: {e}")
            raise

    async def add_document(self, document: VectorDocument) -> str:
        """添加单个文档"""
        return (await self.add_documents([document]))[0]

    async def search_similar(self,
                           query_embedding: List[float],
                           k: int = 5,
                           filter_metadata: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """使用向量搜索相似文档"""
        if self.collection is None:
            await self.initialize()

        try:
            # 构建查询条件
            where_clause = self._build_where_clause(filter_metadata)

            # 执行查询
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=where_clause,
                include=["documents", "metadatas", "distances"]
            )

            # 转换结果
            search_results = []
            if results["ids"] and results["ids"][0]:
                for i, doc_id in enumerate(results["ids"][0]):
                    # 创建VectorDocument
                    metadata = results["metadatas"][0][i]
                    vector_doc = VectorDocument(
                        id=doc_id,
                        content=results["documents"][0][i],
                        metadata=self._restore_metadata(metadata),
                        source=metadata.get("source"),
                        chunk_index=metadata.get("chunk_index")
                    )

                    # 计算相似度分数 (ChromaDB返回的是距离，需要转换)
                    distance = results["distances"][0][i]
                    similarity_score = max(0.0, 1.0 - distance)  # 简单的距离到相似度转换

                    search_results.append(SearchResult(
                        document=vector_doc,
                        similarity_score=similarity_score,
                        rank=i + 1
                    ))

            return search_results

        except Exception as e:
            logger.error(f"Failed to search similar documents: {e}")
            raise

    async def search_by_text(self,
                           query_text: str,
                           k: int = 5,
                           filter_metadata: Optional[Dict[str, Any]] = None) -> List[SearchResult]:
        """通过文本搜索相似文档"""
        if self.embedding_manager:
            # 使用自定义embedding
            query_embedding = await self.embedding_manager.embed_query(query_text)
            return await self.search_similar(query_embedding, k, filter_metadata)
        else:
            # 使用ChromaDB内置的文本查询
            if self.collection is None:
                await self.initialize()

            try:
                where_clause = self._build_where_clause(filter_metadata)

                results = self.collection.query(
                    query_texts=[query_text],
                    n_results=k,
                    where=where_clause,
                    include=["documents", "metadatas", "distances"]
                )

                # 转换结果
                search_results = []
                if results["ids"] and results["ids"][0]:
                    for i, doc_id in enumerate(results["ids"][0]):
                        metadata = results["metadatas"][0][i]
                        vector_doc = VectorDocument(
                            id=doc_id,
                            content=results["documents"][0][i],
                            metadata=self._restore_metadata(metadata),
                            source=metadata.get("source"),
                            chunk_index=metadata.get("chunk_index")
                        )

                        distance = results["distances"][0][i]
                        similarity_score = max(0.0, 1.0 - distance)

                        search_results.append(SearchResult(
                            document=vector_doc,
                            similarity_score=similarity_score,
                            rank=i + 1
                        ))

                return search_results

            except Exception as e:
                logger.error(f"Failed to search by text: {e}")
                raise

    async def get_document(self, doc_id: str) -> Optional[VectorDocument]:
        """获取指定文档"""
        if self.collection is None:
            await self.initialize()

        try:
            results = self.collection.get(
                ids=[doc_id],
                include=["documents", "metadatas", "embeddings"]
            )

            if results["ids"]:
                metadata = results["metadatas"][0]
                embedding = results["embeddings"][0] if results["embeddings"] else None

                return VectorDocument(
                    id=results["ids"][0],
                    content=results["documents"][0],
                    embedding=embedding,
                    metadata=self._restore_metadata(metadata),
                    source=metadata.get("source"),
                    chunk_index=metadata.get("chunk_index")
                )

            return None

        except Exception as e:
            logger.error(f"Failed to get document {doc_id}: {e}")
            return None

    async def delete_document(self, doc_id: str) -> bool:
        """删除指定文档"""
        if self.collection is None:
            await self.initialize()

        try:
            self.collection.delete(ids=[doc_id])
            logger.info(f"Deleted document: {doc_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to delete document {doc_id}: {e}")
            return False

    async def delete_documents(self, doc_ids: List[str]) -> int:
        """批量删除文档"""
        if self.collection is None:
            await self.initialize()

        try:
            self.collection.delete(ids=doc_ids)
            logger.info(f"Deleted {len(doc_ids)} documents")
            return len(doc_ids)

        except Exception as e:
            logger.error(f"Failed to delete documents: {e}")
            return 0

    async def update_document(self, doc_id: str, document: VectorDocument) -> bool:
        """更新文档"""
        if self.collection is None:
            await self.initialize()

        try:
            # ChromaDB没有直接的更新操作，需要先删除再添加
            await self.delete_document(doc_id)
            document.id = doc_id  # 确保使用指定的ID
            await self.add_document(document)
            logger.info(f"Updated document: {doc_id}")
            return True

        except Exception as e:
            logger.error(f"Failed to update document {doc_id}: {e}")
            return False

    async def list_documents(self,
                           limit: int = 100,
                           offset: int = 0,
                           filter_metadata: Optional[Dict[str, Any]] = None) -> List[VectorDocument]:
        """列出文档"""
        if self.collection is None:
            await self.initialize()

        try:
            where_clause = self._build_where_clause(filter_metadata)

            # ChromaDB的get方法不直接支持offset，我们需要获取所有然后切片
            results = self.collection.get(
                where=where_clause,
                include=["documents", "metadatas", "embeddings"]
            )

            documents = []
            if results["ids"]:
                # 应用offset和limit
                start = min(offset, len(results["ids"]))
                end = min(start + limit, len(results["ids"]))

                for i in range(start, end):
                    metadata = results["metadatas"][i]
                    embedding = results["embeddings"][i] if results["embeddings"] else None

                    documents.append(VectorDocument(
                        id=results["ids"][i],
                        content=results["documents"][i],
                        embedding=embedding,
                        metadata=self._restore_metadata(metadata),
                        source=metadata.get("source"),
                        chunk_index=metadata.get("chunk_index")
                    ))

            return documents

        except Exception as e:
            logger.error(f"Failed to list documents: {e}")
            return []

    async def count_documents(self, filter_metadata: Optional[Dict[str, Any]] = None) -> int:
        """统计文档数量"""
        if self.collection is None:
            await self.initialize()

        try:
            where_clause = self._build_where_clause(filter_metadata)

            results = self.collection.get(where=where_clause)
            return len(results["ids"]) if results["ids"] else 0

        except Exception as e:
            logger.error(f"Failed to count documents: {e}")
            return 0

    async def clear_collection(self) -> None:
        """清空集合"""
        if self.collection is None:
            await self.initialize()

        try:
            # 获取所有文档ID并删除
            results = self.collection.get()
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
            logger.info(f"Cleared collection: {self.collection_name}")

        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            raise

    async def get_collection_info(self) -> Dict[str, Any]:
        """获取集合信息"""
        if self.collection is None:
            await self.initialize()

        try:
            count = await self.count_documents()
            metadata = self.collection.metadata or {}

            return {
                "name": self.collection_name,
                "count": count,
                "metadata": metadata,
                "persist_directory": self.persist_directory
            }

        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            return {"error": str(e)}

    def _prepare_metadata(self, doc: VectorDocument) -> Dict[str, Any]:
        """准备元数据，确保ChromaDB兼容"""
        metadata = {}

        if doc.metadata:
            for key, value in doc.metadata.items():
                # ChromaDB只支持特定类型的元数据值
                if isinstance(value, (str, int, float, bool)):
                    metadata[key] = value
                else:
                    # 复杂类型转换为JSON字符串
                    metadata[key] = json.dumps(value, default=str)

        # 添加文档的其他属性
        if doc.source:
            metadata["source"] = doc.source
        if doc.chunk_index is not None:
            metadata["chunk_index"] = doc.chunk_index
        if doc.created_at:
            metadata["created_at"] = doc.created_at.isoformat()

        return metadata

    def _restore_metadata(self, chroma_metadata: Dict[str, Any]) -> Dict[str, Any]:
        """从ChromaDB元数据恢复原始元数据"""
        metadata = {}

        for key, value in chroma_metadata.items():
            if key in ["source", "chunk_index", "created_at"]:
                continue  # 这些是文档属性，不放在metadata中

            # 尝试解析JSON字符串
            if isinstance(value, str) and (value.startswith("{") or value.startswith("[")):
                try:
                    metadata[key] = json.loads(value)
                except (json.JSONDecodeError, ValueError):
                    metadata[key] = value
            else:
                metadata[key] = value

        return metadata

    def _build_where_clause(self, filter_metadata: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """构建ChromaDB的where查询条件"""
        if not filter_metadata:
            return None

        where_clause = {}
        for key, value in filter_metadata.items():
            if isinstance(value, (str, int, float, bool)):
                where_clause[key] = {"$eq": value}
            elif isinstance(value, list):
                where_clause[key] = {"$in": value}
            elif isinstance(value, dict):
                # 支持范围查询等
                where_clause[key] = value

        return where_clause if where_clause else None