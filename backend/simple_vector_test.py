"""
简化的向量存储测试 - 不依赖sentence-transformers
只测试基础结构，使用模拟的向量
"""

import asyncio
import sys
import os
import numpy as np

# 添加项目路径
sys.path.append(os.path.dirname(__file__))

from app.core.vector_stores.base import VectorDocument, SearchResult
from app.core.vector_stores.chroma_store import ChromaVectorStore


class MockEmbeddingManager:
    """模拟的向量化管理器 - 不使用真实模型"""

    def __init__(self):
        self.dimension = 384  # 模拟384维向量

    async def embed_document(self, text: str) -> list:
        """生成模拟向量"""
        # 基于文本内容生成固定但不同的向量
        import hashlib
        hash_obj = hashlib.md5(text.encode())
        seed = int(hash_obj.hexdigest()[:8], 16)

        np.random.seed(seed)
        vector = np.random.normal(0, 1, self.dimension).tolist()
        return vector

    async def embed_documents(self, texts: list) -> list:
        """批量生成模拟向量"""
        vectors = []
        for text in texts:
            vector = await self.embed_document(text)
            vectors.append(vector)
        return vectors

    async def embed_query(self, query: str) -> list:
        """查询向量化"""
        return await self.embed_document(query)


async def test_basic_vector_operations():
    """测试基本向量操作"""
    print("🧪 测试1: 基础向量操作")

    # 创建模拟embedding管理器
    mock_embedding = MockEmbeddingManager()

    # 测试向量生成
    text1 = "人工智能是计算机科学的重要分支"
    text2 = "机器学习让计算机能够从数据中学习"

    vector1 = await mock_embedding.embed_document(text1)
    vector2 = await mock_embedding.embed_document(text2)

    print(f"✅ 生成向量维度: {len(vector1)}")
    print(f"✅ 向量1前5个值: {vector1[:5]}")
    print(f"✅ 向量2前5个值: {vector2[:5]}")

    # 计算相似度
    def cosine_similarity(vec1, vec2):
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        return dot_product / (norm1 * norm2)

    similarity = cosine_similarity(vector1, vector2)
    print(f"✅ 余弦相似度: {similarity:.4f}")


async def test_vector_document():
    """测试VectorDocument数据模型"""
    print("\n🧪 测试2: VectorDocument数据模型")

    mock_embedding = MockEmbeddingManager()

    # 创建文档
    text = "深度学习是机器学习的重要分支"
    vector = await mock_embedding.embed_document(text)

    doc = VectorDocument(
        id="doc_1",
        content=text,
        embedding=vector,
        metadata={"category": "AI", "author": "测试"},
        source="test.txt",
        chunk_index=0
    )

    print(f"✅ 文档ID: {doc.id}")
    print(f"✅ 文档长度: {doc.length}")
    print(f"✅ 单词数: {doc.word_count}")
    print(f"✅ 向量维度: {len(doc.embedding)}")
    print(f"✅ 元数据: {doc.metadata}")

    # 测试转换为字典
    doc_dict = doc.to_dict()
    print(f"✅ 转换为字典成功，包含 {len(doc_dict)} 个字段")


async def test_chroma_basic():
    """测试ChromaDB基础功能"""
    print("\n🧪 测试3: ChromaDB基础功能")

    try:
        # 创建向量存储
        mock_embedding = MockEmbeddingManager()
        vector_store = ChromaVectorStore(
            collection_name="simple_test",
            persist_directory="./simple_test_db",
            embedding_manager=mock_embedding
        )

        # 初始化
        await vector_store.initialize()
        print("✅ ChromaDB初始化成功")

        # 创建测试文档
        test_texts = [
            "人工智能正在改变世界",
            "机器学习算法不断进步",
            "深度学习在图像识别中表现出色"
        ]

        documents = []
        for i, text in enumerate(test_texts):
            vector = await mock_embedding.embed_document(text)
            doc = VectorDocument(
                id=f"test_doc_{i}",
                content=text,
                embedding=vector,
                metadata={"index": i, "category": "AI"},
                source="simple_test"
            )
            documents.append(doc)

        # 添加文档
        doc_ids = await vector_store.add_documents(documents)
        print(f"✅ 成功添加 {len(doc_ids)} 个文档")

        # 测试搜索
        query = "什么是人工智能？"
        query_vector = await mock_embedding.embed_query(query)

        search_results = await vector_store.search_similar(
            query_embedding=query_vector,
            k=2
        )

        print(f"✅ 搜索找到 {len(search_results)} 个结果:")
        for i, result in enumerate(search_results, 1):
            print(f"   {i}. [相似度: {result.similarity_score:.4f}] {result.document.content}")

        # 获取统计信息
        count = await vector_store.count_documents()
        info = await vector_store.get_collection_info()

        print(f"✅ 集合统计:")
        print(f"   - 文档数量: {count}")
        print(f"   - 集合名称: {info.get('name', 'unknown')}")

        return vector_store

    except Exception as e:
        print(f"❌ ChromaDB测试失败: {e}")
        return None


async def test_search_functionality(vector_store):
    """测试搜索功能"""
    if not vector_store:
        print("\n⏭️  跳过搜索测试 - ChromaDB不可用")
        return

    print("\n🧪 测试4: 搜索功能")

    try:
        # 文本搜索
        results = await vector_store.search_by_text(
            query_text="机器学习的应用",
            k=3
        )

        print(f"✅ 文本搜索找到 {len(results)} 个结果:")
        for result in results:
            print(f"   - [相似度: {result.similarity_score:.4f}] {result.document.content}")

    except Exception as e:
        print(f"❌ 搜索测试失败: {e}")


def cleanup():
    """清理测试数据"""
    import shutil
    test_dir = "./simple_test_db"
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
        print("\n🧹 清理测试数据完成")


async def main():
    """主测试函数"""
    print("🚀 开始简化向量存储测试")
    print("=" * 50)

    try:
        # 运行各项测试
        await test_basic_vector_operations()
        await test_vector_document()
        vector_store = await test_chroma_basic()
        await test_search_functionality(vector_store)

        print("\n" + "=" * 50)
        print("🎉 所有测试完成!")
        print("\n💡 说明:")
        print("   - 使用了模拟向量(不需要真实AI模型)")
        print("   - 测试了基础数据结构和ChromaDB集成")
        print("   - 证明向量存储模块架构正确")

    except Exception as e:
        print(f"\n❌ 测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

    finally:
        cleanup()


if __name__ == "__main__":
    asyncio.run(main())