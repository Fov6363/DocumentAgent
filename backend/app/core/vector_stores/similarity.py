import numpy as np
from typing import List, Dict, Any, Tuple, Optional
import faiss
import asyncio
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)


class SimilarityMetric(Enum):
    """相似度度量方式"""
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    DOT_PRODUCT = "dot_product"
    MANHATTAN = "manhattan"


@dataclass
class SimilarityConfig:
    """相似度计算配置"""
    metric: SimilarityMetric = SimilarityMetric.COSINE
    normalize_vectors: bool = True
    use_faiss: bool = True
    faiss_index_type: str = "IndexFlatIP"  # IndexFlatIP, IndexFlatL2, IndexIVFFlat
    nprobe: int = 10  # 用于IVF索引的搜索参数


class SimilarityCalculator:
    """高性能相似度计算器"""

    def __init__(self, config: SimilarityConfig = None):
        self.config = config or SimilarityConfig()
        self.faiss_index = None
        self.document_ids = []
        self.dimension = None

    async def calculate_similarity(self,
                                 query_vector: List[float],
                                 document_vector: List[float]) -> float:
        """计算两个向量的相似度"""
        query_vec = np.array(query_vector, dtype=np.float32)
        doc_vec = np.array(document_vector, dtype=np.float32)

        if self.config.normalize_vectors:
            query_vec = self._normalize_vector(query_vec)
            doc_vec = self._normalize_vector(doc_vec)

        if self.config.metric == SimilarityMetric.COSINE:
            return self._cosine_similarity(query_vec, doc_vec)
        elif self.config.metric == SimilarityMetric.EUCLIDEAN:
            return self._euclidean_similarity(query_vec, doc_vec)
        elif self.config.metric == SimilarityMetric.DOT_PRODUCT:
            return float(np.dot(query_vec, doc_vec))
        elif self.config.metric == SimilarityMetric.MANHATTAN:
            return self._manhattan_similarity(query_vec, doc_vec)
        else:
            raise ValueError(f"Unsupported similarity metric: {self.config.metric}")

    async def batch_similarity(self,
                             query_vector: List[float],
                             document_vectors: List[List[float]]) -> List[float]:
        """批量计算相似度"""
        if not document_vectors:
            return []

        query_vec = np.array(query_vector, dtype=np.float32)
        doc_vecs = np.array(document_vectors, dtype=np.float32)

        if self.config.normalize_vectors:
            query_vec = self._normalize_vector(query_vec)
            doc_vecs = self._normalize_vectors(doc_vecs)

        if self.config.metric == SimilarityMetric.COSINE:
            return self._batch_cosine_similarity(query_vec, doc_vecs)
        elif self.config.metric == SimilarityMetric.EUCLIDEAN:
            return self._batch_euclidean_similarity(query_vec, doc_vecs)
        elif self.config.metric == SimilarityMetric.DOT_PRODUCT:
            return np.dot(doc_vecs, query_vec).tolist()
        elif self.config.metric == SimilarityMetric.MANHATTAN:
            return self._batch_manhattan_similarity(query_vec, doc_vecs)
        else:
            raise ValueError(f"Unsupported similarity metric: {self.config.metric}")

    async def build_faiss_index(self,
                              vectors: List[List[float]],
                              document_ids: List[str]) -> None:
        """构建FAISS索引以加速搜索"""
        if not self.config.use_faiss:
            logger.warning("FAISS is disabled in configuration")
            return

        try:
            import faiss
        except ImportError:
            logger.warning("FAISS not installed, falling back to numpy calculations")
            self.config.use_faiss = False
            return

        if not vectors:
            logger.warning("No vectors provided for FAISS index")
            return

        vectors_np = np.array(vectors, dtype=np.float32)
        self.dimension = vectors_np.shape[1]
        self.document_ids = document_ids

        if self.config.normalize_vectors:
            vectors_np = self._normalize_vectors(vectors_np)

        # 根据配置创建索引
        if self.config.faiss_index_type == "IndexFlatIP":
            # 内积索引，适用于归一化向量的余弦相似度
            self.faiss_index = faiss.IndexFlatIP(self.dimension)
        elif self.config.faiss_index_type == "IndexFlatL2":
            # L2距离索引
            self.faiss_index = faiss.IndexFlatL2(self.dimension)
        elif self.config.faiss_index_type == "IndexIVFFlat":
            # IVF索引，适用于大规模数据
            nlist = min(100, len(vectors) // 10)  # 聚类中心数量
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.faiss_index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
            self.faiss_index.train(vectors_np)
            self.faiss_index.nprobe = self.config.nprobe
        else:
            logger.warning(f"Unsupported FAISS index type: {self.config.faiss_index_type}")
            self.faiss_index = faiss.IndexFlatIP(self.dimension)

        # 添加向量到索引
        self.faiss_index.add(vectors_np)
        logger.info(f"Built FAISS index with {len(vectors)} vectors, dimension: {self.dimension}")

    async def faiss_search(self,
                         query_vector: List[float],
                         k: int = 10) -> List[Tuple[str, float]]:
        """使用FAISS进行快速相似搜索"""
        if not self.config.use_faiss or self.faiss_index is None:
            raise ValueError("FAISS index not initialized")

        query_vec = np.array([query_vector], dtype=np.float32)

        if self.config.normalize_vectors:
            query_vec = self._normalize_vectors(query_vec)

        # 执行搜索
        scores, indices = self.faiss_index.search(query_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.document_ids):
                doc_id = self.document_ids[idx]

                # 根据索引类型调整分数
                if self.config.faiss_index_type == "IndexFlatL2":
                    # L2距离转换为相似度
                    similarity = 1.0 / (1.0 + score)
                else:
                    # 内积分数
                    similarity = float(score)

                results.append((doc_id, similarity))

        return results

    def _normalize_vector(self, vector: np.ndarray) -> np.ndarray:
        """标准化单个向量"""
        norm = np.linalg.norm(vector)
        if norm == 0:
            return vector
        return vector / norm

    def _normalize_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """批量标准化向量"""
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # 避免除零错误
        norms = np.where(norms == 0, 1, norms)
        return vectors / norms

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算余弦相似度"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_product / (norm1 * norm2))

    def _batch_cosine_similarity(self, query_vec: np.ndarray, doc_vecs: np.ndarray) -> List[float]:
        """批量计算余弦相似度"""
        dot_products = np.dot(doc_vecs, query_vec)
        query_norm = np.linalg.norm(query_vec)
        doc_norms = np.linalg.norm(doc_vecs, axis=1)

        # 避免除零错误
        similarities = np.where(
            (doc_norms != 0) & (query_norm != 0),
            dot_products / (doc_norms * query_norm),
            0.0
        )

        return similarities.tolist()

    def _euclidean_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算欧几里得相似度"""
        distance = np.linalg.norm(vec1 - vec2)
        return 1.0 / (1.0 + distance)

    def _batch_euclidean_similarity(self, query_vec: np.ndarray, doc_vecs: np.ndarray) -> List[float]:
        """批量计算欧几里得相似度"""
        distances = np.linalg.norm(doc_vecs - query_vec, axis=1)
        similarities = 1.0 / (1.0 + distances)
        return similarities.tolist()

    def _manhattan_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """计算曼哈顿相似度"""
        distance = np.sum(np.abs(vec1 - vec2))
        return 1.0 / (1.0 + distance)

    def _batch_manhattan_similarity(self, query_vec: np.ndarray, doc_vecs: np.ndarray) -> List[float]:
        """批量计算曼哈顿相似度"""
        distances = np.sum(np.abs(doc_vecs - query_vec), axis=1)
        similarities = 1.0 / (1.0 + distances)
        return similarities.tolist()

    async def get_statistics(self) -> Dict[str, Any]:
        """获取计算器统计信息"""
        stats = {
            "metric": self.config.metric.value,
            "normalize_vectors": self.config.normalize_vectors,
            "use_faiss": self.config.use_faiss,
        }

        if self.faiss_index is not None:
            stats.update({
                "faiss_index_type": self.config.faiss_index_type,
                "indexed_vectors": self.faiss_index.ntotal,
                "dimension": self.dimension,
                "nprobe": self.config.nprobe if hasattr(self.faiss_index, 'nprobe') else None
            })

        return stats


class MultiMetricSimilarityCalculator:
    """多度量相似度计算器"""

    def __init__(self):
        self.calculators = {}

    def add_metric(self, name: str, config: SimilarityConfig) -> None:
        """添加度量方式"""
        self.calculators[name] = SimilarityCalculator(config)

    async def calculate_multi_similarity(self,
                                       query_vector: List[float],
                                       document_vector: List[float]) -> Dict[str, float]:
        """使用多种度量方式计算相似度"""
        results = {}

        for name, calculator in self.calculators.items():
            try:
                similarity = await calculator.calculate_similarity(query_vector, document_vector)
                results[name] = similarity
            except Exception as e:
                logger.error(f"Error calculating {name} similarity: {e}")
                results[name] = 0.0

        return results

    async def ensemble_similarity(self,
                                query_vector: List[float],
                                document_vector: List[float],
                                weights: Optional[Dict[str, float]] = None) -> float:
        """集成多种度量的相似度"""
        similarities = await self.calculate_multi_similarity(query_vector, document_vector)

        if not similarities:
            return 0.0

        if weights is None:
            # 平均权重
            weights = {name: 1.0 / len(similarities) for name in similarities.keys()}

        # 加权平均
        weighted_sum = sum(similarities[name] * weights.get(name, 0) for name in similarities.keys())
        total_weight = sum(weights.get(name, 0) for name in similarities.keys())

        return weighted_sum / total_weight if total_weight > 0 else 0.0


# 便捷函数
async def calculate_cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """快速计算余弦相似度"""
    calculator = SimilarityCalculator(SimilarityConfig(metric=SimilarityMetric.COSINE))
    return await calculator.calculate_similarity(vec1, vec2)


async def batch_cosine_similarity(query_vec: List[float], doc_vecs: List[List[float]]) -> List[float]:
    """快速批量计算余弦相似度"""
    calculator = SimilarityCalculator(SimilarityConfig(metric=SimilarityMetric.COSINE))
    return await calculator.batch_similarity(query_vec, doc_vecs)


# 用于兼容现有代码的工厂函数
def create_similarity_calculator(metric: str = "cosine",
                               use_faiss: bool = True,
                               normalize: bool = True) -> SimilarityCalculator:
    """创建相似度计算器的便捷函数"""
    metric_enum = SimilarityMetric(metric.lower())
    config = SimilarityConfig(
        metric=metric_enum,
        use_faiss=use_faiss,
        normalize_vectors=normalize
    )
    return SimilarityCalculator(config)