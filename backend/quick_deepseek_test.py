#!/usr/bin/env python3
"""
快速 DeepSeek 测试
"""

import asyncio
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

async def main():
    print("🚀 快速DeepSeek测试开始...")

    # 检查环境变量
    deepseek_api_key = os.getenv('DEEPSEEK_API_KEY')
    if not deepseek_api_key:
        print("❌ 请设置 DEEPSEEK_API_KEY 环境变量")
        return

    print("✅ 找到 DEEPSEEK_API_KEY")

    try:
        # 导入组件
        from app.core.qa_generators import DeepSeekQAGenerator, QARequest
        print("✅ 成功导入 DeepSeek 组件")

        # 创建生成器
        generator = DeepSeekQAGenerator(
            api_key=deepseek_api_key,
            model="deepseek-chat",
            timeout=30.0
        )
        print("✅ 创建 DeepSeek 生成器")

        # 初始化
        await generator.initialize()
        print("✅ DeepSeek 生成器初始化成功")

        # 简单测试（不需要向量存储）
        from app.core.qa_generators.base import QAContext
        from app.core.vector_stores.base import SearchResult, VectorDocument

        # 创建测试上下文
        test_doc = VectorDocument(
            id="test-1",
            content="DeepSeek是由深度求索开发的大语言模型，具有优秀的中文理解和生成能力。",
            metadata={"source": "test"}
        )

        test_result = SearchResult(
            document=test_doc,
            similarity_score=0.95,
            rank=1
        )

        test_context = QAContext(retrieved_documents=[test_result])

        # 创建测试请求
        test_request = QARequest(
            question="什么是DeepSeek？",
            temperature=0.7,
            max_tokens=200
        )

        print("🤖 发送测试问题到 DeepSeek...")

        # 生成回答
        response = await generator.generate_answer(test_request, test_context)

        print(f"\n📝 DeepSeek 回答:")
        print(f"状态: {response.status.value}")

        if response.is_successful():
            print(f"答案: {response.answer}")
            print(f"置信度: {response.confidence_score}")
            print(f"处理时间: {response.processing_time:.2f}s")
            print("✅ DeepSeek 测试成功！")
        else:
            print(f"❌ 生成失败: {response.error_message}")

    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())