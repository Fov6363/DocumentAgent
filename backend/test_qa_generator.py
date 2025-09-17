#!/usr/bin/env python3
"""
问答生成模块测试脚本

测试包括：
1. 基础问答功能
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
from app.core.qa_generators import QAManager, QARequest, PromptType
from app.core.text_chunkers.fixed_length_chunker import FixedLengthChunker


class QAGeneratorTester:
    """问答生成器测试类"""

    def __init__(self):
        self.vector_manager = None
        self.qa_manager = None

    async def setup(self):
        """初始化测试环境"""
        print("🔧 初始化测试环境...")

        # 检查环境变量
        openai_api_key = os.getenv('OPENAI_API_KEY')
        deepseek_api_key = os.getenv('DEEPSEEK_API_KEY')

        if not openai_api_key and not deepseek_api_key:
            print("❌ 请设置 OPENAI_API_KEY 或 DEEPSEEK_API_KEY 环境变量")
            return False

        try:
            # 创建向量管理器
            self.vector_manager = await VectorStoreManager.create_chroma_manager(
                collection_name="test_qa_collection",
                persist_directory="./test_chroma_db",
                openai_api_key=openai_api_key,
                embedding_model="text-embedding-ada-002"
            )

            # 创建QA管理器（优先使用DeepSeek，回退到OpenAI）
            if deepseek_api_key:
                print("🧠 使用DeepSeek API服务")
                self.qa_manager = await QAManager.create_deepseek_manager(
                    vector_manager=self.vector_manager,
                    deepseek_api_key=deepseek_api_key,
                    model="deepseek-chat",
                    generator_config={
                        "temperature": 0.7,
                        "max_tokens": 1200,
                        "timeout": 60.0
                    },
                    manager_config={
                        "default_retrieval_k": 3,
                        "similarity_threshold": 0.0,
                        "enable_evaluation": True
                    }
                )
            else:
                print("🤖 使用OpenAI API服务")
                self.qa_manager = await QAManager.create_openai_manager(
                    vector_manager=self.vector_manager,
                    openai_api_key=openai_api_key,
                    model="gpt-3.5-turbo",
                    generator_config={
                        "temperature": 0.7,
                        "max_tokens": 1000,
                        "timeout": 60.0
                    },
                    manager_config={
                        "default_retrieval_k": 3,
                        "similarity_threshold": 0.0,
                        "enable_evaluation": True
                    }
                )

            print("✅ 测试环境初始化成功")
            return True

        except Exception as e:
            print(f"❌ 初始化失败: {e}")
            return False

    async def setup_test_documents(self):
        """准备测试文档"""
        print("\n📚 准备测试文档...")

        # 测试文档内容
        documents = [
            {
                "content": """
机器学习是人工智能的一个重要分支，它使计算机能够从数据中学习并做出预测或决策，而无需明确编程。
机器学习的主要类型包括：

1. 监督学习：使用标记的训练数据来学习输入和输出之间的映射关系
2. 无监督学习：在没有标记数据的情况下发现数据中的隐藏模式
3. 强化学习：通过与环境交互并获得奖励或惩罚来学习最优行为

机器学习的应用非常广泛，包括图像识别、自然语言处理、推荐系统、金融风险评估等领域。
""",
                "source": "machine_learning_basics.md",
                "metadata": {"topic": "机器学习", "type": "基础概念"}
            },
            {
                "content": """
深度学习是机器学习的一个子领域，它使用多层神经网络来学习数据的复杂模式。
深度学习的核心概念：

1. 神经网络：由相互连接的神经元组成的计算模型
2. 层次结构：通过多个隐藏层来学习数据的抽象表示
3. 反向传播：用于训练神经网络的主要算法
4. 激活函数：如ReLU、Sigmoid、Tanh等

深度学习在计算机视觉、语音识别、机器翻译等任务中取得了突破性进展。
CNN（卷积神经网络）特别适合图像处理，RNN（循环神经网络）适合序列数据处理。
""",
                "source": "deep_learning_intro.md",
                "metadata": {"topic": "深度学习", "type": "进阶概念"}
            },
            {
                "content": """
自然语言处理(NLP)是人工智能和语言学的交叉领域，旨在让计算机理解、解释和生成人类语言。

NLP的主要任务包括：
1. 文本分类：将文本分配到预定义的类别
2. 命名实体识别：识别文本中的人名、地名、组织名等
3. 情感分析：判断文本的情感倾向
4. 机器翻译：将一种语言翻译成另一种语言
5. 问答系统：根据问题提供准确答案

现代NLP主要使用Transformer架构，如BERT、GPT等预训练模型。
这些模型通过大规模语料训练，能够很好地理解语言的上下文和语义。
""",
                "source": "nlp_overview.md",
                "metadata": {"topic": "自然语言处理", "type": "应用领域"}
            }
        ]

        try:
            # 使用固定长度分块器处理文档
            chunker = FixedLengthChunker(chunk_size=300, overlap_size=50)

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

    async def test_basic_qa(self):
        """测试基础问答功能"""
        print("\n🤖 测试基础问答功能...")

        test_questions = [
            "什么是机器学习？",
            "深度学习的核心概念有哪些？",
            "NLP的主要任务包括什么？",
            "监督学习和无监督学习的区别是什么？"
        ]

        for i, question in enumerate(test_questions, 1):
            print(f"\n问题 {i}: {question}")

            try:
                start_time = time.time()
                response = await self.qa_manager.ask_question(
                    question=question,
                    user_id="test_user",
                    session_id="test_session"
                )

                processing_time = time.time() - start_time

                print(f"✅ 回答 ({processing_time:.2f}s):")
                print(f"   {response.answer[:200]}{'...' if len(response.answer) > 200 else ''}")
                print(f"📊 置信度: {response.confidence_score:.3f}")
                print(f"📚 参考来源: {', '.join(response.sources)}")

                # 显示质量评估结果
                if response.metadata and "quality_evaluation" in response.metadata:
                    quality = response.metadata["quality_evaluation"]
                    print(f"🎯 质量评估: {quality['grade']} ({quality['overall_score']:.3f})")

            except Exception as e:
                print(f"❌ 问答失败: {e}")

    async def test_stream_qa(self):
        """测试流式问答"""
        print("\n🌊 测试流式问答...")

        question = "详细解释一下深度学习的工作原理"
        print(f"问题: {question}")
        print("流式答案:")

        try:
            request = QARequest(
                question=question,
                temperature=0.8,
                max_tokens=800,
                stream=True
            )

            print("📝 ", end="", flush=True)
            start_time = time.time()

            async for chunk in self.qa_manager.answer_question_stream(request):
                print(chunk, end="", flush=True)

            processing_time = time.time() - start_time
            print(f"\n⏱️  流式生成完成 ({processing_time:.2f}s)")

        except Exception as e:
            print(f"\n❌ 流式问答失败: {e}")

    async def test_different_prompts(self):
        """测试不同的Prompt模板"""
        print("\n📝 测试不同的Prompt模板...")

        question = "机器学习和深度学习的关系"

        # 测试不同类型的prompt
        prompt_tests = [
            {
                "type": "分析型问答",
                "request": QARequest(
                    question=f"分析一下{question}，比较它们的优缺点",
                    temperature=0.6,
                    max_tokens=600
                )
            },
            {
                "type": "摘要生成",
                "request": QARequest(
                    question=f"请总结{question}的关键要点",
                    temperature=0.4,
                    max_tokens=300
                )
            }
        ]

        for test in prompt_tests:
            print(f"\n🎭 {test['type']}:")
            try:
                response = await self.qa_manager.answer_question(test["request"])
                print(f"答案: {response.answer[:300]}{'...' if len(response.answer) > 300 else ''}")
                print(f"置信度: {response.confidence_score:.3f}")
            except Exception as e:
                print(f"❌ 失败: {e}")

    async def test_batch_processing(self):
        """测试批量处理"""
        print("\n🚀 测试批量处理...")

        # 创建批量请求
        batch_questions = [
            "什么是CNN？",
            "什么是RNN？",
            "Transformer的优势是什么？",
            "BERT和GPT的区别？"
        ]

        requests = [
            QARequest(
                question=q,
                max_tokens=200,
                temperature=0.5
            ) for q in batch_questions
        ]

        try:
            start_time = time.time()
            responses = await self.qa_manager.batch_answer_questions(
                requests,
                max_concurrent=2
            )
            processing_time = time.time() - start_time

            print(f"✅ 批量处理完成 ({processing_time:.2f}s)")
            print(f"📊 处理 {len(requests)} 个问题，平均 {processing_time/len(requests):.2f}s/问题")

            for i, (q, response) in enumerate(zip(batch_questions, responses), 1):
                success_indicator = "✅" if response.is_successful() else "❌"
                print(f"{success_indicator} 问题{i}: {q[:30]}...")
                if response.is_successful():
                    print(f"   答案: {response.answer[:100]}...")
                else:
                    print(f"   错误: {response.error_message}")

        except Exception as e:
            print(f"❌ 批量处理失败: {e}")

    async def test_answer_evaluation(self):
        """测试答案质量评估"""
        print("\n🎯 测试答案质量评估...")

        question = "解释机器学习的三种主要类型"

        try:
            request = QARequest(question=question, temperature=0.7)
            response = await self.qa_manager.answer_question(request)

            if not response.is_successful():
                print(f"❌ 问答失败: {response.error_message}")
                return

            print(f"问题: {question}")
            print(f"答案: {response.answer}")

            # 获取详细的质量评估
            if response.metadata and "quality_evaluation" in response.metadata:
                evaluation = response.metadata["quality_evaluation"]

                print(f"\n📈 详细质量评估:")
                print(f"   总体分数: {evaluation['overall_score']:.3f}")
                print(f"   等级评价: {evaluation['grade']}")
                print(f"   评估置信度: {evaluation['confidence']:.3f}")

                print(f"\n🎯 各维度分数:")
                for dim_score in evaluation['dimension_scores']:
                    print(f"   {dim_score['dimension']}: {dim_score['score']:.3f} - {dim_score['explanation']}")

                if evaluation.get('strengths'):
                    print(f"\n✅ 优点:")
                    for strength in evaluation['strengths']:
                        print(f"   • {strength}")

                if evaluation.get('weaknesses'):
                    print(f"\n⚠️  需要改进:")
                    for weakness in evaluation['weaknesses']:
                        print(f"   • {weakness}")

                if evaluation.get('suggestions'):
                    print(f"\n💡 改进建议:")
                    for suggestion in evaluation['suggestions']:
                        print(f"   • {suggestion}")

        except Exception as e:
            print(f"❌ 质量评估测试失败: {e}")

    async def test_system_stats(self):
        """测试系统统计信息"""
        print("\n📊 系统统计信息...")

        try:
            # 获取统计信息
            stats = await self.qa_manager.get_stats()

            print(f"总请求数: {stats['total_requests']}")
            print(f"成功请求数: {stats['successful_requests']}")
            print(f"失败请求数: {stats['failed_requests']}")
            print(f"成功率: {stats['success_rate']:.2%}")
            print(f"平均响应时间: {stats['average_response_time']:.2f}s")
            print(f"平均置信度: {stats['average_confidence']:.3f}")

            # 健康检查
            health = await self.qa_manager.health_check()
            print(f"\n🏥 系统健康状态: {health['status']}")

            if health.get('vector_manager'):
                vm_health = health['vector_manager']
                print(f"   向量管理器: {vm_health.get('status', 'unknown')}")

            if health.get('qa_generator'):
                gen_health = health['qa_generator']
                print(f"   QA生成器: {gen_health.get('status', 'unknown')}")

        except Exception as e:
            print(f"❌ 获取统计信息失败: {e}")

    async def cleanup(self):
        """清理测试环境"""
        print("\n🧹 清理测试环境...")
        try:
            # 清理向量数据库
            if self.vector_manager:
                await self.vector_manager.vector_store.clear_collection()
            print("✅ 清理完成")
        except Exception as e:
            print(f"⚠️  清理时出现错误: {e}")

    async def run_all_tests(self):
        """运行所有测试"""
        print("🚀 开始运行问答生成模块测试")
        print("=" * 50)

        # 初始化
        if not await self.setup():
            return

        try:
            # 准备测试数据
            await self.setup_test_documents()

            # 运行各项测试
            await self.test_basic_qa()
            await self.test_stream_qa()
            await self.test_different_prompts()
            await self.test_batch_processing()
            await self.test_answer_evaluation()
            await self.test_system_stats()

            print("\n🎉 所有测试完成！")

        except Exception as e:
            print(f"\n💥 测试过程中发生错误: {e}")
            import traceback
            traceback.print_exc()

        finally:
            # 清理环境
            await self.cleanup()


async def main():
    """主函数"""
    tester = QAGeneratorTester()
    await tester.run_all_tests()


if __name__ == "__main__":
    # 运行测试
    asyncio.run(main())