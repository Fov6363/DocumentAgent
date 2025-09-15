#!/usr/bin/env python3
"""
文本分块模块测试程序
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from app.core.text_chunkers import ChunkManager


def create_test_text() -> str:
    """创建测试文本"""
    return """
# 人工智能技术发展概述

人工智能（Artificial Intelligence, AI）是计算机科学的一个重要分支，旨在开发能够执行通常需要人类智能才能完成的任务的计算机系统。

## 机器学习基础

机器学习是人工智能的核心技术之一。它使计算机能够在没有明确编程的情况下学习和改进。主要的机器学习方法包括：

1. 监督学习：使用标记的训练数据来训练模型
2. 无监督学习：在没有标记数据的情况下发现模式
3. 强化学习：通过试错和奖励机制来学习

监督学习算法包括线性回归、决策树、支持向量机和神经网络等。这些算法在分类和回归任务中表现出色。

## 深度学习革命

深度学习是机器学习的一个子领域，它使用多层神经网络来处理复杂的数据。深度学习在图像识别、自然语言处理和语音识别等领域取得了突破性进展。

卷积神经网络（CNN）特别适用于图像处理任务，而循环神经网络（RNN）则适用于序列数据处理。近年来，Transformer架构的出现进一步推动了自然语言处理领域的发展。

## 应用领域

人工智能技术已经广泛应用于各个领域：

- 医疗健康：疾病诊断、药物发现
- 金融服务：风险评估、算法交易
- 交通运输：自动驾驶、智能交通管理
- 教育科技：个性化学习、智能辅导

## 未来展望

人工智能技术将继续快速发展。通用人工智能（AGI）的实现仍然是一个长远目标，但在特定领域的人工智能应用将越来越成熟。

同时，我们也需要关注人工智能带来的伦理和社会问题，确保技术发展造福人类。
"""


def test_basic_chunking():
    """测试基础分块功能"""
    print("=== 基础分块功能测试 ===")
    
    manager = ChunkManager()
    test_text = create_test_text()
    
    # 测试固定长度分块
    result = manager.chunk_text(test_text, strategy='fixed_length', chunk_size=500)
    
    print(f"原文长度: {len(test_text)} 字符")
    print(f"分块数量: {result['total_chunks']}")
    print(f"分块质量评分: {result['evaluation']['overall_score']:.2f}")
    
    print("\n前3个分块内容:")
    for i, chunk in enumerate(result['chunks'][:3], 1):
        print(f"\n--- 块 {i} (长度: {chunk['length']}) ---")
        print(chunk['content'][:100] + "...")


def test_strategy_comparison():
    """测试策略比较"""
    print("\n=== 策略比较测试 ===")
    
    manager = ChunkManager()
    test_text = create_test_text()
    
    comparison = manager.compare_strategies(
        test_text, 
        strategies=['fixed_length', 'semantic'],
        chunk_size=400
    )
    
    print(f"最佳策略: {comparison['best_strategy']}")
    print(f"最佳分数: {comparison['best_score']:.2f}")
    
    print("\n各策略详细比较:")
    for strategy, results in comparison['comparison'].items():
        if 'error' not in results:
            print(f"\n{strategy}:")
            print(f"  分块数量: {results['chunks_count']}")
            print(f"  总体评分: {results['overall_score']:.2f}")
            print(f"  长度一致性: {results['evaluation_summary']['length_consistency']:.2f}")
            print(f"  语义连贯性: {results['evaluation_summary']['semantic_coherence']:.2f}")
            print(f"  边界质量: {results['evaluation_summary']['boundary_quality']:.2f}")


def test_adaptive_chunking():
    """测试自适应分块"""
    print("\n=== 自适应分块测试 ===")
    
    manager = ChunkManager()
    test_text = create_test_text()
    
    # 测试不同文档类型
    document_types = ['academic', 'technical', 'general']
    
    for doc_type in document_types:
        result = manager.create_adaptive_chunks(test_text, document_type=doc_type)
        print(f"\n{doc_type.capitalize()} 类型:")
        print(f"  策略: {result['chunker_info']['type']}")
        print(f"  分块大小: {result['chunker_info']['chunk_size']}")
        print(f"  分块数量: {result['total_chunks']}")
        print(f"  质量评分: {result['evaluation']['overall_score']:.2f}")


def test_optimization():
    """测试分块优化"""
    print("\n=== 分块优化测试 ===")
    
    manager = ChunkManager()
    test_text = create_test_text()
    
    # 测试自动优化
    optimized = manager.optimize_chunking(
        test_text, 
        target_chunk_count=5,
        min_quality_score=0.6
    )
    
    print(f"优化策略: {optimized['optimized_params']['strategy']}")
    print(f"优化块大小: {optimized['optimized_params']['chunk_size']}")
    print(f"实际分块数: {optimized['total_chunks']}")
    print(f"质量评分: {optimized['evaluation']['overall_score']:.2f}")
    
    # 显示建议
    recommendations = optimized['evaluation']['recommendations']
    if recommendations:
        print("\n优化建议:")
        for rec in recommendations:
            print(f"  - {rec}")


def test_overlap_chunking():
    """测试重叠分块"""
    print("\n=== 重叠分块测试 ===")
    
    manager = ChunkManager()
    test_text = create_test_text()
    
    # 使用重叠分块
    result = manager.chunk_text(
        test_text, 
        strategy='overlap',
        base_strategy='fixed_length',
        chunk_size=400,
        overlap_size=100
    )
    
    print(f"分块数量: {result['total_chunks']}")
    print(f"重叠效率评分: {result['evaluation']['overlap_efficiency']['score']:.2f}")
    
    # 检查重叠情况
    chunks_with_overlap = [c for c in result['chunks'] if c['overlap_prev'] > 0 or c['overlap_next'] > 0]
    print(f"有重叠的分块: {len(chunks_with_overlap)}")
    
    if chunks_with_overlap:
        first_overlap = chunks_with_overlap[0]
        print(f"示例重叠 - 前向: {first_overlap['overlap_prev']} 字符, 后向: {first_overlap['overlap_next']} 字符")


def main():
    """主测试函数"""
    print("文本分块模块测试")
    print("=" * 60)
    
    try:
        test_basic_chunking()
        test_strategy_comparison()
        test_adaptive_chunking()
        test_optimization()
        test_overlap_chunking()
        
        print("\n" + "=" * 60)
        print("所有测试完成！")
        
    except Exception as e:
        print(f"测试过程中出错: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()