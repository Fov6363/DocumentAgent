"""
向量化存储模块快速测试

这个简化的测试只使用本地依赖，不需要OpenAI API Key
"""

import asyncio
import sys
import os

# 添加项目路径
sys.path.append(os.path.dirname(__file__))

from app.core.vector_stores.embeddings import EmbeddingManager
from app.core.vector_stores.chroma_store import ChromaVectorStore
from app.core.vector_stores.base import VectorDocument


async def quick_test():
    """快速测试基本功能"""
    print("开始向量化存储模块快速测试...")

    try:
        # 1. 创建本地embedding管理器
        print("1. 创建本地向量化管理器...")
        embedding_manager = EmbeddingManager.create_local_provider(
            model_name="all-MiniLM-L6-v2"
        )

        # 2. 测试文本向量化
        print("2. 测试文本向量化...")
        test_text = "这是一个测试文档，用于验证向量化功能。"
        embedding = await embedding_manager.embed_document(test_text)
        print(f"   向量维度: {len(embedding)}")
        print(f"   向量前5个值: {embedding[:5]}")

        # 3. 创建ChromaDB向量存储
        print("3. 创建ChromaDB向量存储...")
        vector_store = ChromaVectorStore(
            collection_name="quick_test",
            persist_directory="./quick_test_db",
            embedding_manager=embedding_manager
        )

        await vector_store.initialize()
        print("   ChromaDB初始化成功")

        # 4. 添加测试文档
        print("4. 添加测试文档...")
        test_docs = [
            "人工智能是计算机科学的重要分支。",
            "机器学习让计算机能够从数据中学习。",
            "深度学习是机器学习的高级技术。"
        ]

        documents = []
        for i, text in enumerate(test_docs):
            doc = VectorDocument(
                id=f"doc_{i}",
                content=text,
                metadata={"index": i, "category": "AI"}
            )
            documents.append(doc)

        doc_ids = await vector_store.add_documents(documents)
        print(f"   成功添加 {len(doc_ids)} 个文档")

        # 5. 测试搜索功能
        print("5. 测试搜索功能...")
        search_results = await vector_store.search_by_text(
            query_text="什么是机器学习？",
            k=2
        )

        print(f"   找到 {len(search_results)} 个相关文档:")
        for i, result in enumerate(search_results):
            print(f"   {i+1}. [相似度: {result.similarity_score:.3f}] {result.document.content}")

        # 6. 获取集合信息
        print("6. 获取集合信息...")
        info = await vector_store.get_collection_info()
        print(f"   集合名称: {info['name']}")
        print(f"   文档数量: {info['count']}")

        print("\n✅ 快速测试完成！向量化存储模块工作正常。")

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # 清理测试数据
        print("清理测试数据...")
        import shutil
        if os.path.exists("./quick_test_db"):
            shutil.rmtree("./quick_test_db")
            print("清理完成")


if __name__ == "__main__":
    asyncio.run(quick_test())