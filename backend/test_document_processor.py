#!/usr/bin/env python3
"""
文档处理器测试示例
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'app'))

from app.core.document_processors import DocumentManager


def test_txt_processing():
    """测试TXT文档处理"""
    # 创建测试文档
    test_content = """
    这是一个测试文档。

    文档包含多个段落。
    
    每个段落都有不同的内容。
    
    # 标题测试
    
    这里有一些内容在标题下面。
    
    - 列表项1
    - 列表项2
    - 列表项3
    
    结束。
    """
    
    with open('test_document.txt', 'w', encoding='utf-8') as f:
        f.write(test_content)
    
    # 测试文档处理
    manager = DocumentManager()
    
    try:
        # 处理文档
        result = manager.process_document('test_document.txt')
        
        print("=== 文档处理结果 ===")
        print(f"文档类型: {result['metadata']['file_type']}")
        print(f"文件大小: {result['metadata']['file_size']} bytes")
        print(f"行数: {result['metadata']['line_count']}")
        print(f"字数: {result['metadata']['word_count']}")
        
        print("\n=== 原始内容 ===")
        print(result['text'][:200] + "...")
        
        print("\n=== 清洗后内容 ===")
        print(result['cleaned_text'][:200] + "...")
        
        print("\n=== 处理后内容 ===")
        print(result['processed_text'][:200] + "...")
        
        print("\n=== 文档结构 ===")
        print(f"段落数: {len(result['structure']['paragraphs'])}")
        print(f"标题数: {len(result['structure']['headings'])}")
        print(f"列表项数: {len(result['structure']['lists'])}")
        
        if result['structure']['headings']:
            print("标题:")
            for heading in result['structure']['headings']:
                print(f"  H{heading['level']}: {heading['text']}")
        
    finally:
        # 清理测试文件
        if os.path.exists('test_document.txt'):
            os.remove('test_document.txt')


def test_web_processing():
    """测试网页处理（示例）"""
    manager = DocumentManager()
    
    # 检查是否支持web处理
    print("=== 支持的文档类型 ===")
    print(manager.get_supported_types())
    
    # 验证URL（示例）
    test_url = "https://example.com"
    is_valid = manager.validate_source(test_url, 'web')
    print(f"\nURL {test_url} 有效性: {is_valid}")


if __name__ == "__main__":
    print("文档处理器测试")
    print("=" * 50)
    
    test_txt_processing()
    print("\n" + "=" * 50)
    test_web_processing()
    
    print("\n测试完成！")