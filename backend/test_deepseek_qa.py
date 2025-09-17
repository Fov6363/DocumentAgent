#!/usr/bin/env python3
"""
DeepSeek问答生成模块测试脚本

测试包括：
1. DeepSeek基础问答功能
2. 流式问答
3. 答案质量评估
4. 批量处理
5. 不同Prompt模板
"""

import asyncio
import os
import sys
import time
from typing import List

# 添加项目根目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from app.core.vector_stores.vector_manager import VectorStoreManager
from app.core.qa_generators import QAManager, QARequest, DeepSeekQAGenerator
from app.core.text_chunkers.fixed_length_chunker import FixedLengthChunker


class DeepSeekQATester:
    """DeepSeek问答生成器测试类"""

    def __init__(self):
        self.vector_manager = None
        self.qa_manager = None

    async def setup(self):
        """初始化测试环境"""
        print("🔧 初始化DeepSeek测试环境...")

        # 检查环境变量
        deepseek_api_key = os.getenv('DEEPSEEK_API_KEY')
        openai_api_key = os.getenv('OPENAI_API_KEY')  # 用于embedding

        if not deepseek_api_key:
            print("❌ 请设置 DEEPSEEK_API_KEY 环境变量")
            return False

        if not openai_api_key:
            print("⚠️  未设置 OPENAI_API_KEY，将使用本地embedding模型")

        try:
            # 创建向量管理器
            if openai_api_key:
                # 使用OpenAI embedding
                self.vector_manager = await VectorStoreManager.create_chroma_manager(
                    collection_name="test_deepseek_collection",
                    persist_directory="./test_deepseek_chroma_db",
                    openai_api_key=openai_api_key,
                    embedding_model="text-embedding-ada-002"
                )
            else:
                # 使用本地embedding
                self.vector_manager = await VectorStoreManager.create_chroma_manager(
                    collection_name="test_deepseek_collection",
                    persist_directory="./test_deepseek_chroma_db"
                )

            # 创建DeepSeek QA管理器
            self.qa_manager = await QAManager.create_deepseek_manager(
                vector_manager=self.vector_manager,
                deepseek_api_key=deepseek_api_key,
                model="deepseek-chat",
                generator_config={
                    "temperature": 0.7,
                    "max_tokens": 1500,  # DeepSeek支持更长的输出
                    "timeout": 60.0
                },
                manager_config={
                    "default_retrieval_k": 3,
                    "similarity_threshold": 0.0,
                    "enable_evaluation": True
                }
            )

            print("✅ DeepSeek测试环境初始化成功")
            return True

        except Exception as e:
            print(f"❌ 初始化失败: {e}")
            return False

    async def setup_test_documents(self):
        """准备测试文档"""
        print("\n📚 准备测试文档...")

        # 中文技术文档内容
        documents = [
            {
                "content": """
人工智能（AI）是计算机科学的一个分支，致力于创建能够执行通常需要人类智能的任务的系统。

AI的核心技术包括：

1. 机器学习（Machine Learning）
   - 监督学习：使用标记数据训练模型
   - 无监督学习：从无标记数据中发现模式
   - 强化学习：通过奖励机制学习最优策略

2. 深度学习（Deep Learning）
   - 神经网络：模拟人脑神经元的计算模型
   - 卷积神经网络（CNN）：专门处理图像数据
   - 循环神经网络（RNN）：处理序列数据
   - Transformer：现代NLP的核心架构

3. 自然语言处理（NLP）
   - 文本分类和情感分析
   - 机器翻译和语言生成
   - 问答系统和对话机器人
   - 信息抽取和知识图谱

AI的应用领域非常广泛，包括医疗诊断、自动驾驶、金融风控、智能推荐等。
""",
                "source": "ai_overview.md",
                "metadata": {"topic": "人工智能", "type": "综述", "language": "zh"}
            },
            {
                "content": """
大语言模型（Large Language Models, LLMs）是近年来AI领域的重大突破。

主要的LLM架构和模型：

1. GPT系列（Generative Pre-trained Transformer）
   - GPT-1/2/3: 自回归语言建模的先驱
   - GPT-4: 多模态能力，支持文本和图像
   - ChatGPT: 基于人类反馈的强化学习优化

2. BERT系列（Bidirectional Encoder Representations）
   - BERT: 双向编码器，擅长理解任务
   - RoBERTa: BERT的优化版本
   - ALBERT: 参数共享的轻量化版本

3. T5（Text-to-Text Transfer Transformer）
   - 统一的文本到文本框架
   - 所有NLP任务都转换为生成任务

4. 中文大模型
   - ChatGLM: 清华大学开发的中英双语模型
   - ERNIE: 百度开发的知识增强模型
   - DeepSeek: 深度求索开发的高性能模型

LLM的训练通常分为预训练、指令微调、人类反馈强化学习等阶段。
""",
                "source": "llm_models.md",
                "metadata": {"topic": "大语言模型", "type": "技术详解", "language": "zh"}
            },
            {
                "content": """
DeepSeek是由深度求索（DeepSeek AI）开发的大语言模型系列。

DeepSeek的特点：

1. 技术优势
   - 自主研发的Transformer架构优化
   - 高效的训练算法和推理优化
   - 支持长上下文理解（32K tokens）
   - 多语言支持，中英文表现优异

2. 模型系列
   - DeepSeek-Chat: 对话优化版本
   - DeepSeek-Coder: 代码生成专业版
   - DeepSeek-Math: 数学推理专业版
   - DeepSeek-Reasoner: 推理能力增强版

3. 应用场景
   - 智能对话和客服
   - 代码生成和调试
   - 文档分析和摘要
   - 创意写作和翻译
   - 教育辅助和答疑

4. API服务
   - 兼容OpenAI格式的API接口
   - 支持流式和非流式输出
   - 灵活的计费模式
   - 企业级的稳定性保证

DeepSeek在多个评测基准上表现优异，是国产大模型的优秀代表。
""",
                "source": "deepseek_intro.md",
                "metadata": {"topic": "DeepSeek", "type": "产品介绍", "language": "zh"}
            }
        ]

        try:
            # 使用固定长度分块器处理文档
            chunker = FixedLengthChunker(chunk_size=400, overlap_size=50)

            for doc in documents:
                # 分块处理
                chunks = chunker.chunk_text(
                    doc["content"],
                    metadata=doc["metadata"]
                )

                # 添加到向量存储
                await self.vector_manager.add_text_chunks(
                    chunks,
                    source=doc["source"],
                    metadata=doc["metadata"]
                )

            print(f"✅ 成功添加 {len(documents)} 个测试文档")

        except Exception as e:
            print(f"❌ 添加测试文档失败: {e}")
            raise

    async def test_basic_deepseek_qa(self):
        """测试DeepSeek基础问答功能"""
        print("\n🤖 测试DeepSeek基础问答功能...")

        test_questions = [
            "什么是人工智能？请详细解释",
            "大语言模型的主要架构有哪些？",
            "DeepSeek模型有什么特点？",
            "比较一下GPT和BERT的区别",
            "DeepSeek在哪些场景下应用效果比较好？"
        ]

        for i, question in enumerate(test_questions, 1):
            print(f"\n问题 {i}: {question}")

            try:
                start_time = time.time()
                response = await self.qa_manager.ask_question(
                    question=question,
                    user_id="deepseek_test_user",
                    session_id="deepseek_test_session"
                )

                processing_time = time.time() - start_time

                print(f"✅ DeepSeek回答 ({processing_time:.2f}s):")
                print(f"   {response.answer}")
                print(f"📊 置信度: {response.confidence_score:.3f}")
                print(f"📚 参考来源: {', '.join(response.sources)}")

                # 显示质量评估结果
                if response.metadata and "quality_evaluation" in response.metadata:
                    quality = response.metadata["quality_evaluation"]
                    print(f"🎯 质量评估: {quality['grade']} ({quality['overall_score']:.3f})")

                # 显示DeepSeek特有信息
                provider = response.metadata.get("provider", "unknown")
                print(f"🔧 提供者: {provider}")

            except Exception as e:
                print(f"❌ DeepSeek问答失败: {e}")

    async def test_deepseek_stream(self):
        """测试DeepSeek流式问答"""
        print("\n🌊 测试DeepSeek流式问答...")

        question = "请详细分析DeepSeek模型相比其他大语言模型的技术优势"
        print(f"问题: {question}")
        print("DeepSeek流式答案:")

        try:
            request = QARequest(
                question=question,
                temperature=0.8,
                max_tokens=1200,
                stream=True
            )

            print("📝 ", end="", flush=True)
            start_time = time.time()

            async for chunk in self.qa_manager.answer_question_stream(request):
                print(chunk, end="", flush=True)

            processing_time = time.time() - start_time
            print(f"\n⏱️  DeepSeek流式生成完成 ({processing_time:.2f}s)")

        except Exception as e:
            print(f"\n❌ DeepSeek流式问答失败: {e}")

    async def test_deepseek_batch(self):
        """测试DeepSeek批量处理"""
        print("\n🚀 测试DeepSeek批量处理...")

        # 创建批量请求
        batch_questions = [
            "什么是ChatGPT？",
            "BERT模型的原理是什么？",
            "T5模型有什么特点？",
            "中文大模型有哪些代表？",
            "DeepSeek-Coder适合什么场景？"
        ]

        requests = [
            QARequest(
                question=q,
                max_tokens=300,
                temperature=0.6
            ) for q in batch_questions
        ]

        try:
            start_time = time.time()
            responses = await self.qa_manager.batch_answer_questions(
                requests,
                max_concurrent=2
            )
            processing_time = time.time() - start_time

            print(f"✅ DeepSeek批量处理完成 ({processing_time:.2f}s)")
            print(f"📊 处理 {len(requests)} 个问题，平均 {processing_time/len(requests):.2f}s/问题")

            for i, (q, response) in enumerate(zip(batch_questions, responses), 1):
                success_indicator = "✅" if response.is_successful() else "❌"
                provider = response.metadata.get("provider", "unknown") if response.metadata else "unknown"
                print(f"{success_indicator} 问题{i} ({provider}): {q[:30]}...")
                if response.is_successful():
                    print(f"   答案: {response.answer[:150]}...")
                    print(f"   置信度: {response.confidence_score:.3f}")
                else:
                    print(f"   错误: {response.error_message}")

        except Exception as e:
            print(f"❌ DeepSeek批量处理失败: {e}")

    async def test_deepseek_quality_evaluation(self):
        """测试DeepSeek答案质量评估"""
        print("\n🎯 测试DeepSeek答案质量评估...")

        question = "请分析大语言模型的发展趋势和挑战"

        try:
            request = QARequest(
                question=question,
                temperature=0.7,
                max_tokens=800
            )
            response = await self.qa_manager.answer_question(request)

            if not response.is_successful():
                print(f"❌ 问答失败: {response.error_message}")
                return

            print(f"问题: {question}")
            print(f"DeepSeek答案: {response.answer}")

            # 获取详细的质量评估
            if response.metadata and "quality_evaluation" in response.metadata:
                evaluation = response.metadata["quality_evaluation"]

                print(f"\n📈 DeepSeek答案质量评估:")
                print(f"   总体分数: {evaluation['overall_score']:.3f}")
                print(f"   等级评价: {evaluation['grade']}")
                print(f"   评估置信度: {evaluation['confidence']:.3f}")

                print(f"\n🎯 各维度分数:")
                for dim_score in evaluation['dimension_scores']:
                    print(f"   {dim_score['dimension']}: {dim_score['score']:.3f}")

                if evaluation.get('strengths'):
                    print(f"\n✅ DeepSeek答案优点:")
                    for strength in evaluation['strengths']:
                        print(f"   • {strength}")

                if evaluation.get('suggestions'):
                    print(f"\n💡 改进建议:")
                    for suggestion in evaluation['suggestions']:
                        print(f"   • {suggestion}")

        except Exception as e:
            print(f"❌ DeepSeek质量评估测试失败: {e}")

    async def test_deepseek_stats(self):
        """测试DeepSeek系统统计"""
        print("\n📊 DeepSeek系统统计信息...")

        try:
            # 获取统计信息
            stats = await self.qa_manager.get_stats()

            print(f"总请求数: {stats['total_requests']}")
            print(f"成功请求数: {stats['successful_requests']}")
            print(f"成功率: {stats['success_rate']:.2%}")
            print(f"平均响应时间: {stats['average_response_time']:.2f}s")
            print(f"平均置信度: {stats['average_confidence']:.3f}")

            # DeepSeek健康检查
            health = await self.qa_manager.health_check()
            print(f"\n🏥 DeepSeek系统健康状态: {health['status']}")

            if health.get('qa_generator'):
                gen_health = health['qa_generator']
                print(f"   DeepSeek生成器: {gen_health.get('status', 'unknown')}")
                print(f"   提供者: {gen_health.get('provider', 'unknown')}")

        except Exception as e:
            print(f"❌ 获取DeepSeek统计信息失败: {e}")

    async def cleanup(self):
        """清理测试环境"""
        print("\n🧹 清理DeepSeek测试环境...")
        try:
            # 清理向量数据库
            if self.vector_manager:
                await self.vector_manager.vector_store.clear_collection()
            print("✅ 清理完成")
        except Exception as e:
            print(f"⚠️  清理时出现错误: {e}")

    async def run_all_tests(self):
        """运行所有DeepSeek测试"""
        print("🚀 开始运行DeepSeek问答生成模块测试")
        print("=" * 50)

        # 初始化
        if not await self.setup():
            return

        try:
            # 准备测试数据
            await self.setup_test_documents()

            # 运行各项测试
            await self.test_basic_deepseek_qa()
            await self.test_deepseek_stream()
            await self.test_deepseek_batch()
            await self.test_deepseek_quality_evaluation()
            await self.test_deepseek_stats()

            print("\n🎉 所有DeepSeek测试完成！")

        except Exception as e:
            print(f"\n💥 DeepSeek测试过程中发生错误: {e}")
            import traceback
            traceback.print_exc()

        finally:
            # 清理环境
            await self.cleanup()


async def main():
    """主函数"""
    print("🧠 DeepSeek AI 问答系统测试")
    print("请确保已设置以下环境变量：")
    print("  - DEEPSEEK_API_KEY: DeepSeek API密钥")
    print("  - OPENAI_API_KEY: OpenAI API密钥（可选，用于embedding）")
    print()

    tester = DeepSeekQATester()
    await tester.run_all_tests()


if __name__ == "__main__":
    # 运行测试
    asyncio.run(main())