from typing import List, Dict, Any, Optional, Union
import asyncio
import logging
from datetime import datetime

from ..text_chunkers.base import TextChunk
from .base import BaseVectorStore, VectorDocument, SearchResult
from .chroma_store import ChromaVectorStore
from .embeddings import EmbeddingManager, EmbeddingConfig
from .similarity import SimilarityCalculator, SimilarityConfig, SimilarityMetric

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """向量存储统一管理器"""

    def __init__(self,
                 vector_store: BaseVectorStore,
                 embedding_manager: EmbeddingManager,
                 similarity_calculator: Optional[SimilarityCalculator] = None):
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager
        self.similarity_calculator = similarity_calculator or SimilarityCalculator()
        self._initialized = False

    @classmethod
    async def create_chroma_manager(cls,
                                  collection_name: str = "default",
                                  persist_directory: str = "./chroma_db",
                                  openai_api_key: Optional[str] = None,
                                  embedding_model: str = "text-embedding-ada-002",
                                  **kwargs) -> 'VectorStoreManager':
        """创建基于ChromaDB的向量管理器"""
        # 创建embedding管理器
        if openai_api_key:
            embedding_manager = EmbeddingManager.create_openai_provider(
                api_key=openai_api_key,
                model_name=embedding_model,
                **kwargs.get('embedding_config', {})
            )
        else:
            # 使用本地模型
            embedding_manager = EmbeddingManager.create_local_provider(
                model_name="all-MiniLM-L6-v2",
                **kwargs.get('embedding_config', {})
            )

        # 创建向量存储
        vector_store = ChromaVectorStore(
            collection_name=collection_name,
            persist_directory=persist_directory,
            embedding_manager=embedding_manager
        )

        # 创建相似度计算器
        similarity_config = SimilarityConfig(
            metric=SimilarityMetric.COSINE,
            use_faiss=kwargs.get('use_faiss', True)
        )
        similarity_calculator = SimilarityCalculator(similarity_config)

        manager = cls(vector_store, embedding_manager, similarity_calculator)
        await manager.initialize()
        return manager

    async def initialize(self) -> None:
        """初始化管理器"""
        if self._initialized:
            return

        await self.vector_store.initialize()
        self._initialized = True
        logger.info("Vector store manager initialized successfully")

    async def add_text_chunks(self,
                            chunks: List[TextChunk],
                            source: Optional[str] = None,
                            metadata: Optional[Dict[str, Any]] = None) -> List[str]:
        """
        添加文本块到向量存储

        Args:
            chunks: 文本块列表
            source: 文档来源
            metadata: 额外的元数据

        Returns:
            添加的文档ID列表
        """
        if not chunks:
            return []

        # 提取文本内容进行向量化
        texts = [chunk.content for chunk in chunks]
        embeddings = await self.embedding_manager.embed_documents(texts)

        # 转换为VectorDocument
        documents = []
        for i, chunk in enumerate(chunks):
            # 合并元数据
            combined_metadata = {}
            if metadata:
                combined_metadata.update(metadata)
            if chunk.metadata:
                combined_metadata.update(chunk.metadata)

            # 添加分块特有的元数据
            combined_metadata.update({
                "chunk_length": chunk.length,
                "word_count": chunk.word_count,
                "start_index": chunk.start_index,
                "end_index": chunk.end_index,
                "overlap_prev": chunk.overlap_prev,
                "overlap_next": chunk.overlap_next
            })

            doc = VectorDocument(
                id=chunk.chunk_id,
                content=chunk.content,
                embedding=embeddings[i],
                metadata=combined_metadata,
                source=source,
                chunk_index=i
            )
            documents.append(doc)

        # 批量添加到向量存储
        return await self.vector_store.add_documents(documents)

    async def add_documents(self,
                          texts: List[str],
                          metadatas: Optional[List[Dict[str, Any]]] = None,
                          sources: Optional[List[str]] = None,
                          doc_ids: Optional[List[str]] = None) -> List[str]:
        """
        添加原始文档到向量存储

        Args:
            texts: 文档文本列表
            metadatas: 元数据列表
            sources: 来源列表
            doc_ids: 文档ID列表

        Returns:
            添加的文档ID列表
        """
        if not texts:
            return []

        # 向量化文档
        embeddings = await self.embedding_manager.embed_documents(texts)

        # 创建VectorDocument对象
        documents = []
        for i, text in enumerate(texts):
            metadata = metadatas[i] if metadatas and i < len(metadatas) else {}
            source = sources[i] if sources and i < len(sources) else None
            doc_id = doc_ids[i] if doc_ids and i < len(doc_ids) else None

            doc = VectorDocument(
                id=doc_id,
                content=text,
                embedding=embeddings[i],
                metadata=metadata,
                source=source
            )
            documents.append(doc)

        return await self.vector_store.add_documents(documents)

    async def search(self,
                   query: str,
                   k: int = 5,
                   filter_metadata: Optional[Dict[str, Any]] = None,
                   similarity_threshold: float = 0.0) -> List[SearchResult]:
        """
        搜索相似文档

        Args:
            query: 查询文本
            k: 返回结果数量
            filter_metadata: 元数据过滤条件
            similarity_threshold: 相似度阈值

        Returns:
            搜索结果列表
        """
        results = await self.vector_store.search_by_text(query, k, filter_metadata)

        # 应用相似度阈值过滤
        if similarity_threshold > 0.0:
            results = [r for r in results if r.similarity_score >= similarity_threshold]

        return results

    async def search_with_embedding(self,
                                  query_embedding: List[float],
                                  k: int = 5,
                                  filter_metadata: Optional[Dict[str, Any]] = None,
                                  similarity_threshold: float = 0.0) -> List[SearchResult]:
        """
        使用预计算的embedding搜索

        Args:
            query_embedding: 查询向量
            k: 返回结果数量
            filter_metadata: 元数据过滤条件
            similarity_threshold: 相似度阈值

        Returns:
            搜索结果列表
        """
        results = await self.vector_store.search_similar(query_embedding, k, filter_metadata)

        # 应用相似度阈值过滤
        if similarity_threshold > 0.0:
            results = [r for r in results if r.similarity_score >= similarity_threshold]

        return results

    async def get_similar_documents(self,
                                  doc_id: str,
                                  k: int = 5,
                                  exclude_self: bool = True) -> List[SearchResult]:
        """
        获取与指定文档相似的其他文档

        Args:
            doc_id: 文档ID
            k: 返回结果数量
            exclude_self: 是否排除自身

        Returns:
            相似文档列表
        """
        # 获取文档
        doc = await self.vector_store.get_document(doc_id)
        if not doc or not doc.embedding:
            return []

        # 搜索相似文档
        results = await self.search_with_embedding(doc.embedding, k + (1 if exclude_self else 0))

        # 排除自身
        if exclude_self:
            results = [r for r in results if r.document.id != doc_id]

        return results[:k]

    async def update_document(self,
                            doc_id: str,
                            content: Optional[str] = None,
                            metadata: Optional[Dict[str, Any]] = None) -> bool:
        """
        更新文档

        Args:
            doc_id: 文档ID
            content: 新内容（如果提供）
            metadata: 新元数据（如果提供）

        Returns:
            更新是否成功
        """
        # 获取现有文档
        existing_doc = await self.vector_store.get_document(doc_id)
        if not existing_doc:
            return False

        # 准备更新的文档
        updated_doc = VectorDocument(
            id=doc_id,
            content=content if content is not None else existing_doc.content,
            metadata=metadata if metadata is not None else existing_doc.metadata,
            source=existing_doc.source,
            chunk_index=existing_doc.chunk_index,
            created_at=existing_doc.created_at
        )

        # 如果内容发生变化，重新生成向量
        if content is not None and content != existing_doc.content:
            updated_doc.embedding = await self.embedding_manager.embed_document(content)
        else:
            updated_doc.embedding = existing_doc.embedding

        return await self.vector_store.update_document(doc_id, updated_doc)

    async def delete_documents(self,
                             doc_ids: Union[str, List[str]],
                             filter_metadata: Optional[Dict[str, Any]] = None) -> int:
        """
        删除文档

        Args:
            doc_ids: 文档ID或ID列表
            filter_metadata: 元数据过滤条件（如果不提供doc_ids）

        Returns:
            成功删除的文档数量
        """
        if isinstance(doc_ids, str):
            success = await self.vector_store.delete_document(doc_ids)
            return 1 if success else 0

        if isinstance(doc_ids, list):
            return await self.vector_store.delete_documents(doc_ids)

        # 如果提供了filter_metadata，删除匹配的所有文档
        if filter_metadata:
            docs = await self.vector_store.list_documents(filter_metadata=filter_metadata)
            doc_ids_to_delete = [doc.id for doc in docs]
            return await self.vector_store.delete_documents(doc_ids_to_delete)

        return 0

    async def list_documents(self,
                           limit: int = 100,
                           offset: int = 0,
                           filter_metadata: Optional[Dict[str, Any]] = None,
                           include_embeddings: bool = False) -> List[VectorDocument]:
        """
        列出文档

        Args:
            limit: 限制返回数量
            offset: 偏移量
            filter_metadata: 元数据过滤条件
            include_embeddings: 是否包含向量数据

        Returns:
            文档列表
        """
        docs = await self.vector_store.list_documents(limit, offset, filter_metadata)

        # 如果不需要向量数据，清空以节省内存
        if not include_embeddings:
            for doc in docs:
                doc.embedding = None

        return docs

    async def get_collection_stats(self) -> Dict[str, Any]:
        """获取集合统计信息"""
        try:
            count = await self.vector_store.count_documents()
            info = await self.vector_store.get_collection_info()
            embedding_info = await self.embedding_manager.get_provider_info()
            similarity_info = await self.similarity_calculator.get_statistics()

            return {
                "document_count": count,
                "collection_info": info,
                "embedding_info": embedding_info,
                "similarity_info": similarity_info,
                "status": "healthy"
            }
        except Exception as e:
            return {
                "status": "error",
                "error": str(e)
            }

    async def health_check(self) -> Dict[str, Any]:
        """健康检查"""
        try:
            # 检查向量存储
            store_health = await self.vector_store.health_check()

            # 检查embedding
            test_embedding = await self.embedding_manager.embed_document("test")
            embedding_healthy = len(test_embedding) > 0

            # 综合状态
            overall_healthy = (
                store_health.get("status") == "healthy" and
                embedding_healthy
            )

            return {
                "status": "healthy" if overall_healthy else "unhealthy",
                "vector_store": store_health,
                "embedding": {
                    "status": "healthy" if embedding_healthy else "unhealthy",
                    "dimension": len(test_embedding) if embedding_healthy else 0
                },
                "initialized": self._initialized
            }
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e)
            }

    async def backup_collection(self, backup_path: str) -> bool:
        """备份集合（如果支持）"""
        try:
            # 获取所有文档
            all_docs = await self.vector_store.list_documents(limit=10000)

            # 序列化并保存
            import json
            backup_data = {
                "collection_name": self.vector_store.collection_name,
                "created_at": datetime.now().isoformat(),
                "document_count": len(all_docs),
                "documents": [doc.to_dict() for doc in all_docs]
            }

            with open(backup_path, 'w', encoding='utf-8') as f:
                json.dump(backup_data, f, ensure_ascii=False, indent=2)

            logger.info(f"Collection backed up to {backup_path}")
            return True

        except Exception as e:
            logger.error(f"Backup failed: {e}")
            return False

    async def restore_collection(self, backup_path: str, clear_existing: bool = False) -> bool:
        """从备份恢复集合"""
        try:
            import json

            with open(backup_path, 'r', encoding='utf-8') as f:
                backup_data = json.load(f)

            if clear_existing:
                await self.vector_store.clear_collection()

            # 恢复文档
            documents = []
            for doc_data in backup_data["documents"]:
                doc = VectorDocument(
                    id=doc_data["id"],
                    content=doc_data["content"],
                    embedding=doc_data.get("embedding"),
                    metadata=doc_data.get("metadata", {}),
                    source=doc_data.get("source"),
                    chunk_index=doc_data.get("chunk_index")
                )
                documents.append(doc)

            # 批量添加
            await self.vector_store.add_documents(documents)
            logger.info(f"Collection restored from {backup_path}")
            return True

        except Exception as e:
            logger.error(f"Restore failed: {e}")
            return False

    async def rebuild_embeddings(self,
                               batch_size: int = 100,
                               filter_metadata: Optional[Dict[str, Any]] = None) -> int:
        """重新构建所有文档的向量"""
        try:
            # 获取需要重建的文档
            all_docs = await self.vector_store.list_documents(
                limit=10000,
                filter_metadata=filter_metadata
            )

            if not all_docs:
                return 0

            rebuilt_count = 0

            # 分批处理
            for i in range(0, len(all_docs), batch_size):
                batch_docs = all_docs[i:i + batch_size]
                texts = [doc.content for doc in batch_docs]

                # 重新生成向量
                embeddings = await self.embedding_manager.embed_documents(texts)

                # 更新文档
                for doc, embedding in zip(batch_docs, embeddings):
                    doc.embedding = embedding
                    await self.vector_store.update_document(doc.id, doc)
                    rebuilt_count += 1

                logger.info(f"Rebuilt embeddings for {rebuilt_count}/{len(all_docs)} documents")

            return rebuilt_count

        except Exception as e:
            logger.error(f"Rebuild embeddings failed: {e}")
            return 0