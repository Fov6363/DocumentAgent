from abc import ABC, abstractmethod
from typing import List, Union, Optional
import asyncio
import openai
from openai import AsyncOpenAI
import numpy as np
from sentence_transformers import SentenceTransformer
import logging
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingConfig:
    """Embedding配置"""
    model_name: str = "text-embedding-ada-002"  # OpenAI默认模型
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    max_retries: int = 3
    batch_size: int = 100
    rate_limit_delay: float = 0.1  # 请求间隔


class BaseEmbeddingProvider(ABC):
    """Embedding提供者基类"""

    def __init__(self, config: EmbeddingConfig):
        self.config = config

    @abstractmethod
    async def embed_text(self, text: str) -> List[float]:
        """对单个文本进行向量化"""
        pass

    @abstractmethod
    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """对多个文本进行批量向量化"""
        pass

    @abstractmethod
    def get_embedding_dimension(self) -> int:
        """获取向量维度"""
        pass


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """OpenAI Embedding提供者"""

    def __init__(self, config: EmbeddingConfig):
        super().__init__(config)
        self.client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.api_base
        )
        self._dimension_cache = None

    async def embed_text(self, text: str) -> List[float]:
        """对单个文本进行向量化"""
        if not text.strip():
            return [0.0] * self.get_embedding_dimension()

        for attempt in range(self.config.max_retries):
            try:
                response = await self.client.embeddings.create(
                    model=self.config.model_name,
                    input=text,
                    encoding_format="float"
                )
                return response.data[0].embedding

            except openai.RateLimitError as e:
                if attempt < self.config.max_retries - 1:
                    wait_time = (2 ** attempt) * self.config.rate_limit_delay
                    logger.warning(f"Rate limit hit, waiting {wait_time}s before retry")
                    await asyncio.sleep(wait_time)
                else:
                    raise e

            except Exception as e:
                if attempt < self.config.max_retries - 1:
                    logger.warning(f"Embedding failed (attempt {attempt + 1}): {e}")
                    await asyncio.sleep(self.config.rate_limit_delay)
                else:
                    logger.error(f"All embedding attempts failed: {e}")
                    raise e

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """对多个文本进行批量向量化"""
        if not texts:
            return []

        # 过滤空文本
        non_empty_texts = []
        empty_indices = []
        for i, text in enumerate(texts):
            if text.strip():
                non_empty_texts.append(text)
            else:
                empty_indices.append(i)

        if not non_empty_texts:
            dimension = self.get_embedding_dimension()
            return [[0.0] * dimension] * len(texts)

        results = []
        batch_size = self.config.batch_size

        # 分批处理
        for i in range(0, len(non_empty_texts), batch_size):
            batch_texts = non_empty_texts[i:i + batch_size]
            batch_embeddings = await self._embed_batch(batch_texts)
            results.extend(batch_embeddings)

            # 添加延迟以避免超过速率限制
            if i + batch_size < len(non_empty_texts):
                await asyncio.sleep(self.config.rate_limit_delay)

        # 插入空文本的向量
        dimension = self.get_embedding_dimension()
        final_results = []
        result_index = 0

        for i in range(len(texts)):
            if i in empty_indices:
                final_results.append([0.0] * dimension)
            else:
                final_results.append(results[result_index])
                result_index += 1

        return final_results

    async def _embed_batch(self, texts: List[str]) -> List[List[float]]:
        """处理一批文本的向量化"""
        for attempt in range(self.config.max_retries):
            try:
                response = await self.client.embeddings.create(
                    model=self.config.model_name,
                    input=texts,
                    encoding_format="float"
                )
                return [item.embedding for item in response.data]

            except openai.RateLimitError as e:
                if attempt < self.config.max_retries - 1:
                    wait_time = (2 ** attempt) * self.config.rate_limit_delay
                    logger.warning(f"Rate limit hit in batch, waiting {wait_time}s")
                    await asyncio.sleep(wait_time)
                else:
                    raise e

            except Exception as e:
                if attempt < self.config.max_retries - 1:
                    logger.warning(f"Batch embedding failed (attempt {attempt + 1}): {e}")
                    await asyncio.sleep(self.config.rate_limit_delay)
                else:
                    raise e

    def get_embedding_dimension(self) -> int:
        """获取向量维度"""
        if self._dimension_cache is None:
            # 根据模型名称返回对应维度
            dimension_map = {
                "text-embedding-ada-002": 1536,
                "text-embedding-3-small": 1536,
                "text-embedding-3-large": 3072
            }
            self._dimension_cache = dimension_map.get(self.config.model_name, 1536)

        return self._dimension_cache


class SentenceTransformersProvider(BaseEmbeddingProvider):
    """SentenceTransformers本地Embedding提供者"""

    def __init__(self, config: EmbeddingConfig):
        super().__init__(config)
        self.model = SentenceTransformer(config.model_name)
        self._dimension_cache = None

    async def embed_text(self, text: str) -> List[float]:
        """对单个文本进行向量化"""
        if not text.strip():
            return [0.0] * self.get_embedding_dimension()

        # SentenceTransformers是同步的，在线程池中运行
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            lambda: self.model.encode([text])[0]
        )
        return embedding.tolist()

    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """对多个文本进行批量向量化"""
        if not texts:
            return []

        # 过滤空文本
        non_empty_texts = []
        empty_indices = []
        for i, text in enumerate(texts):
            if text.strip():
                non_empty_texts.append(text)
            else:
                empty_indices.append(i)

        if not non_empty_texts:
            dimension = self.get_embedding_dimension()
            return [[0.0] * dimension] * len(texts)

        # 在线程池中进行批量编码
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self.model.encode(non_empty_texts)
        )

        # 插入空文本的向量
        dimension = self.get_embedding_dimension()
        final_results = []
        result_index = 0

        for i in range(len(texts)):
            if i in empty_indices:
                final_results.append([0.0] * dimension)
            else:
                final_results.append(embeddings[result_index].tolist())
                result_index += 1

        return final_results

    def get_embedding_dimension(self) -> int:
        """获取向量维度"""
        if self._dimension_cache is None:
            self._dimension_cache = self.model.get_sentence_embedding_dimension()
        return self._dimension_cache


class EmbeddingManager:
    """Embedding管理器"""

    def __init__(self, provider: BaseEmbeddingProvider):
        self.provider = provider

    @classmethod
    def create_openai_provider(cls,
                             api_key: str,
                             model_name: str = "text-embedding-ada-002",
                             api_base: Optional[str] = None,
                             **kwargs) -> 'EmbeddingManager':
        """创建OpenAI Embedding管理器"""
        config = EmbeddingConfig(
            model_name=model_name,
            api_key=api_key,
            api_base=api_base,
            **kwargs
        )
        provider = OpenAIEmbeddingProvider(config)
        return cls(provider)

    @classmethod
    def create_local_provider(cls,
                            model_name: str = "all-MiniLM-L6-v2",
                            **kwargs) -> 'EmbeddingManager':
        """创建本地SentenceTransformers管理器"""
        config = EmbeddingConfig(model_name=model_name, **kwargs)
        provider = SentenceTransformersProvider(config)
        return cls(provider)

    async def embed_document(self, text: str) -> List[float]:
        """对文档进行向量化"""
        return await self.provider.embed_text(text)

    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """对多个文档进行批量向量化"""
        return await self.provider.embed_texts(texts)

    async def embed_query(self, query: str) -> List[float]:
        """对查询进行向量化"""
        return await self.provider.embed_text(query)

    def get_dimension(self) -> int:
        """获取向量维度"""
        return self.provider.get_embedding_dimension()

    async def cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """计算余弦相似度"""
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)

        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_product / (norm1 * norm2))

    async def batch_cosine_similarity(self,
                                    query_vec: List[float],
                                    doc_vecs: List[List[float]]) -> List[float]:
        """批量计算余弦相似度"""
        query_vec = np.array(query_vec)
        doc_vecs = np.array(doc_vecs)

        # 计算点积
        dot_products = np.dot(doc_vecs, query_vec)

        # 计算范数
        query_norm = np.linalg.norm(query_vec)
        doc_norms = np.linalg.norm(doc_vecs, axis=1)

        # 避免除零错误
        similarities = np.where(
            (doc_norms != 0) & (query_norm != 0),
            dot_products / (doc_norms * query_norm),
            0.0
        )

        return similarities.tolist()

    async def get_provider_info(self) -> dict:
        """获取提供者信息"""
        return {
            "provider_type": type(self.provider).__name__,
            "model_name": self.provider.config.model_name,
            "embedding_dimension": self.get_dimension(),
            "batch_size": self.provider.config.batch_size
        }