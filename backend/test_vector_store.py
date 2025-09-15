"""
向量化存储模块测试示例

演示如何使用向量化存储模块进行文档处理、向量化、存储和检索。
"""

import asyncio
import logging
import os
from typing import List
from app.core.vector_stores import (
    VectorStoreManager,
    VectorDocument,
    create_chroma_manager,
    create_local_embedding_manager
)
from app.core.text_chunkers import ChunkManager

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def test_basic_functionality():
    """测试基本功能"""
    print("\n=== 测试基本向量存储功能 ===")

    # 创建本地向量管理器（不需要OpenAI API Key）
    print("创建向量存储管理器...")
    manager = await create_chroma_manager(
        collection_name="test_collection",
        persist_directory="./test_chroma_db",
        openai_api_key=None,  # 使用本地模型
        use_faiss=False  # 简化测试
    )

    # 测试文档添加
    print("添加测试文档...")
    test_docs = [
        "人工智能是计算机科学的一个分支，研究如何让机器模拟人类的智能行为。",
        "机器学习是人工智能的核心技术，通过算法让计算机从数据中学习。",
        "深度学习是机器学习的一个重要分支，使用神经网络进行复杂模式识别。",
        "自然语言处理是AI的重要应用，让计算机理解和生成人类语言。",
        "计算机视觉帮助机器理解和分析图像和视频内容。"
    ]

    metadatas = [
        {"category": "AI概念", "topic": "人工智能"},
        {"category": "技术", "topic": "机器学习"},
        {"category": "技术", "topic": "深度学习"},
        {"category": "应用", "topic": "NLP"},
        {"category": "应用", "topic": "计算机视觉"}
    ]

    doc_ids = await manager.add_documents(
        texts=test_docs,
        metadatas=metadatas,
        sources=["AI教程"] * len(test_docs)
    )

    print(f"成功添加 {len(doc_ids)} 个文档")

    # 测试搜索功能
    print("\n测试搜索功能...")
    search_results = await manager.search(
        query="什么是机器学习？",
        k=3
    )

    print(f"找到 {len(search_results)} 个相关文档:")
    for i, result in enumerate(search_results, 1):
        print(f"{i}. [相似度: {result.similarity_score:.3f}] {result.document.content}")
        print(f"   元数据: {result.document.metadata}")

    # 测试带过滤的搜索
    print("\n测试带过滤条件的搜索...")
    filtered_results = await manager.search(
        query="深度学习",
        k=5,
        filter_metadata={"category": "技术"}
    )

    print(f"在'技术'类别中找到 {len(filtered_results)} 个相关文档:")
    for result in filtered_results:
        print(f"- {result.document.content}")

    # 测试获取统计信息
    print("\n集合统计信息:")
    stats = await manager.get_collection_stats()
    print(f"- 文档数量: {stats['document_count']}")
    print(f"- 向量维度: {stats['embedding_info']['embedding_dimension']}")

    return manager


async def test_text_chunking_integration():
    """测试与文本分块模块的集成"""
    print("\n\n=== 测试与文本分块模块的集成 ===")

    # 创建向量管理器
    vector_manager = await create_chroma_manager(
        collection_name="chunked_docs",
        persist_directory="./test_chroma_db",
        openai_api_key=None
    )

    # 创建分块管理器
    chunk_manager = ChunkManager()

    # 测试文档
    long_document = """
    人工智能（Artificial Intelligence，简称AI）是计算机科学的一个重要分支，
    旨在创建能够模拟人类智能行为的机器和系统。人工智能的研究始于20世纪50年代，
    经历了多次发展浪潮和低谷期。

    机器学习是人工智能的核心技术之一，它通过算法让计算机系统能够从数据中学习
    并做出预测或决策，而不需要被明确编程来执行特定任务。机器学习的主要类型包括
    监督学习、无监督学习和强化学习。

    深度学习是机器学习的一个重要分支，它基于人工神经网络的多层结构。深度学习
    在图像识别、自然语言处理、语音识别等领域取得了突破性进展，推动了AI技术
    的快速发展。

    自然语言处理（NLP）是人工智能的重要应用领域，致力于让计算机理解、生成
    和处理人类语言。现代NLP系统能够进行文本分类、情感分析、机器翻译、
    问答系统等多种任务。
    """

    # 对文档进行分块
    print("对长文档进行语义分块...")
    chunk_result = chunk_manager.chunk_text(
        text=long_document,
        strategy='semantic',
        chunk_size=200
    )

    chunks = []
    for chunk_dict in chunk_result['chunks']:
        from app.core.text_chunkers.base import TextChunk
        chunk = TextChunk(
            content=chunk_dict['content'],
            start_index=chunk_dict['start_index'],
            end_index=chunk_dict['end_index'],
            chunk_id=chunk_dict['chunk_id'],
            metadata=chunk_dict['metadata']
        )
        chunks.append(chunk)

    print(f"文档分为 {len(chunks)} 个语义块")

    # 将分块添加到向量存储
    print("将分块添加到向量存储...")
    chunk_ids = await vector_manager.add_text_chunks(
        chunks=chunks,
        source="AI教程长文档",
        metadata={"document_type": "教程", "language": "中文"}
    )

    print(f"成功存储 {len(chunk_ids)} 个文本块")

    # 搜索相关块
    print("\n搜索相关文本块...")
    search_results = await vector_manager.search(
        query="深度学习在哪些领域有突破？",
        k=3
    )

    print("搜索结果:")
    for i, result in enumerate(search_results, 1):
        print(f"\n{i}. [相似度: {result.similarity_score:.3f}]")
        print(f"内容: {result.document.content}")
        print(f"来源: {result.document.source}")
        print(f"分块索引: {result.document.chunk_index}")

    return vector_manager


async def test_similarity_features():
    """测试相似度计算功能"""
    print("\n\n=== 测试相似度计算功能 ===")

    # 创建向量管理器
    manager = await create_chroma_manager(
        collection_name="similarity_test",
        persist_directory="./test_chroma_db",
        openai_api_key=None
    )

    # 添加一些相关文档
    docs = [
        "苹果是一种营养丰富的水果，含有维生素C和纤维。",
        "香蕉富含钾元素，对心脏健康有益。",
        "橙子含有大量维生素C，有助于增强免疫力。",
        "汽车是重要的交通工具，改变了人们的出行方式。",
        "自行车是环保的交通工具，有益健康。"
    ]

    doc_ids = await manager.add_documents(texts=docs)

    # 测试相似文档查找
    print("查找与第一个文档相似的其他文档...")
    similar_docs = await manager.get_similar_documents(
        doc_id=doc_ids[0],
        k=3,
        exclude_self=True
    )

    print(f"与 '{docs[0]}' 相似的文档:")
    for result in similar_docs:
        print(f"- [相似度: {result.similarity_score:.3f}] {result.document.content}")

    return manager


async def test_health_check():
    """测试健康检查功能"""
    print("\n\n=== 测试健康检查功能 ===")

    manager = await create_chroma_manager(
        collection_name="health_test",
        persist_directory="./test_chroma_db",
        openai_api_key=None
    )

    health_status = await manager.health_check()
    print("系统健康状态:")
    print(f"- 总体状态: {health_status['status']}")
    print(f"- 向量存储: {health_status['vector_store']['status']}")
    print(f"- 向量化服务: {health_status['embedding']['status']}")
    print(f"- 向量维度: {health_status['embedding']['dimension']}")


async def test_performance():
    """测试性能"""
    print("\n\n=== 性能测试 ===")

    manager = await create_chroma_manager(
        collection_name="performance_test",
        persist_directory="./test_chroma_db",
        openai_api_key=None
    )

    # 生成测试数据
    import time
    test_docs = []
    for i in range(100):
        doc = f"这是测试文档 {i}，内容包含人工智能、机器学习、深度学习等关键词。文档编号: {i}"
        test_docs.append(doc)

    # 测试批量添加性能
    start_time = time.time()
    doc_ids = await manager.add_documents(texts=test_docs)
    add_time = time.time() - start_time

    print(f"批量添加 {len(test_docs)} 个文档耗时: {add_time:.2f}秒")
    print(f"平均每个文档: {add_time/len(test_docs)*1000:.2f}毫秒")

    # 测试搜索性能
    start_time = time.time()
    for i in range(10):
        results = await manager.search(f"测试查询 {i}", k=5)
    search_time = time.time() - start_time

    print(f"执行10次搜索耗时: {search_time:.2f}秒")
    print(f"平均每次搜索: {search_time/10*1000:.2f}毫秒")


async def cleanup_test_data():
    """清理测试数据"""
    print("\n\n=== 清理测试数据 ===")
    import shutil
    import os

    test_dir = "./test_chroma_db"
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
        print("清理完成")
    else:
        print("没有需要清理的数据")


async def main():
    """主测试函数"""
    try:
        print("开始向量化存储模块测试")
        print("=" * 50)

        # 运行各项测试
        await test_basic_functionality()
        await test_text_chunking_integration()
        await test_similarity_features()
        await test_health_check()
        await test_performance()

        print("\n" + "=" * 50)
        print("所有测试完成!")

    except Exception as e:
        logger.error(f"测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # 清理测试数据
        await cleanup_test_data()


if __name__ == "__main__":
    # 运行测试
    asyncio.run(main())