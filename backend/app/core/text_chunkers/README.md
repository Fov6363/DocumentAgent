# 文本分块模块 (Text Chunkers)

## 概述

文本分块模块提供了多种文本分块策略，用于将长文本智能地分割成适合向量化和检索的小块。支持固定长度分块、语义分块、重叠分块等策略，并提供质量评估功能。

## 测试结果

✅ **基础分块功能**: 成功将652字符文本分为6块  
✅ **策略比较**: 语义分块策略评分最高(0.54)  
✅ **自适应分块**: 根据文档类型选择最优策略  
✅ **分块优化**: 自动寻找最佳参数组合  
✅ **重叠分块**: 成功添加重叠处理，提高上下文连续性  

## 功能特性

- ✅ 固定长度分块策略
- ✅ 语义分块策略  
- ✅ 重叠分块处理
- ✅ 分块质量评估
- ✅ 自适应分块（根据文档类型）
- ✅ 分块优化
- ✅ 策略比较
- ✅ 统一管理接口

## 模块结构

```
text_chunkers/
├── __init__.py              # 模块导出
├── base.py                  # 基础抽象类和数据模型
├── fixed_length_chunker.py  # 固定长度分块器
├── semantic_chunker.py      # 语义分块器
├── overlap_chunker.py       # 重叠分块处理器
├── chunk_evaluator.py       # 分块质量评估器
├── chunk_manager.py         # 分块管理器
└── README.md               # 使用文档
```

## 核心类

### TextChunk - 文本块数据模型
```python
@dataclass
class TextChunk:
    content: str           # 文本内容
    start_index: int       # 开始位置
    end_index: int         # 结束位置
    chunk_id: str          # 唯一标识符
    metadata: Dict         # 元数据
    overlap_prev: int      # 前向重叠
    overlap_next: int      # 后向重叠
```

### ChunkManager - 统一管理接口
提供所有分块功能的统一入口，支持策略比较、自动优化等高级功能。

## 使用示例

### 基本用法

```python
from app.core.text_chunkers import ChunkManager

# 创建分块管理器
manager = ChunkManager()

# 基础分块
result = manager.chunk_text(
    text="长文本内容...",
    strategy='fixed_length',
    chunk_size=1000
)

# 获取分块结果
chunks = result['chunks']
evaluation = result['evaluation']
statistics = result['statistics']
```

### 策略比较

```python
# 比较不同策略
comparison = manager.compare_strategies(
    text="长文本内容...",
    strategies=['fixed_length', 'semantic'],
    chunk_size=800
)

print(f"最佳策略: {comparison['best_strategy']}")
print(f"最佳分数: {comparison['best_score']}")
```

### 自适应分块

```python
# 根据文档类型自适应分块
result = manager.create_adaptive_chunks(
    text="学术论文内容...",
    document_type='academic'  # 'academic', 'technical', 'narrative', 'general'
)
```

### 自动优化

```python
# 自动优化分块参数
optimized = manager.optimize_chunking(
    text="长文本内容...",
    target_chunk_count=10,     # 目标分块数量
    min_quality_score=0.7      # 最小质量要求
)
```

### 重叠分块

```python
# 创建重叠分块
result = manager.chunk_text(
    text="长文本内容...",
    strategy='overlap',
    base_strategy='semantic',
    chunk_size=1000,
    overlap_size=200
)
```

## 分块策略详解

### 1. 固定长度分块 (FixedLengthChunker)
- **特点**: 按固定字符长度分割
- **优势**: 长度一致，处理简单
- **适用**: 通用文档，结构化文本
- **参数**: 
  - `chunk_size`: 块大小
  - `split_on_sentences`: 是否在句子边界分割
  - `preserve_paragraphs`: 是否保持段落完整性

### 2. 语义分块 (SemanticChunker) 
- **特点**: 基于语义边界分割
- **优势**: 保持语义完整性
- **适用**: 学术文献，长篇文章
- **边界权重**:
  - 段落边界: 3.0
  - 句子边界: 2.0  
  - 从句边界: 1.5
  - 短语边界: 1.0

### 3. 重叠分块 (OverlapChunker)
- **特点**: 在相邻块间添加重叠内容
- **优势**: 保持上下文连续性
- **策略**:
  - `symmetric`: 双向重叠
  - `forward`: 仅后向重叠
  - `backward`: 仅前向重叠

## 质量评估指标

分块质量评估包含5个维度：

1. **长度一致性** (20%): 衡量块长度的统一程度
2. **语义连贯性** (30%): 评估块内容的连贯性
3. **边界质量** (20%): 评估分割边界的合理性
4. **信息密度** (15%): 衡量内容的信息含量
5. **重叠效率** (15%): 评估重叠策略的效率

综合评分范围: 0.0 - 1.0，分数越高质量越好。

## 文档类型适配

不同类型文档的推荐配置：

| 文档类型 | 策略 | 块大小 | 特点 |
|---------|------|--------|------|
| 学术论文 | semantic | 1200 | 保持论述完整性 |
| 技术文档 | fixed_length | 800 | 结构化，易检索 |  
| 叙事文本 | semantic | 1500 | 保持故事连贯性 |
| 通用文档 | fixed_length | 1000 | 平衡性能和效果 |

## API参考

### ChunkManager主要方法

- `chunk_text(text, strategy, chunk_size, **kwargs)`: 基础分块
- `compare_strategies(text, strategies, **kwargs)`: 策略比较
- `create_adaptive_chunks(text, document_type, **kwargs)`: 自适应分块
- `optimize_chunking(text, target_chunk_count, **kwargs)`: 自动优化
- `merge_chunks(chunks, merge_threshold)`: 合并小块
- `split_large_chunks(chunks, max_size)`: 分割大块

### 返回格式

```python
{
    "chunks": [              # 分块列表
        {
            "content": "文本内容",
            "start_index": 0,
            "end_index": 100,
            "chunk_id": "chunk_abc123_0",
            "metadata": {...},
            "overlap_prev": 0,
            "overlap_next": 20,
            "length": 100,
            "word_count": 15
        }
    ],
    "chunker_info": {...},   # 分块器信息
    "statistics": {...},     # 统计信息  
    "evaluation": {...},     # 质量评估
    "total_chunks": 5        # 总分块数
}
```

## 性能优化建议

1. **选择合适策略**: 
   - 结构化文档 → 固定长度
   - 学术/叙事文档 → 语义分块

2. **调整块大小**:
   - 短文档: 500-800字符
   - 长文档: 1000-1500字符

3. **合理使用重叠**:
   - 重叠比例控制在5%-15%
   - 避免过度重叠导致冗余

4. **质量监控**:
   - 目标质量分数 > 0.6
   - 关注边界质量和语义连贯性

## 扩展开发

### 自定义分块策略

```python
from .base import BaseTextChunker, TextChunk

class CustomChunker(BaseTextChunker):
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[TextChunk]:
        # 实现自定义分块逻辑
        pass
```

### 自定义质量评估

继承`ChunkEvaluator`类并重写评估方法，可以添加特定领域的质量指标。

## 下一步计划

1.2文本分块模块已完成，下一步将实现：
- 1.3 向量化存储模块
- 1.4 问答生成模块  
- 1.5 基础API接口