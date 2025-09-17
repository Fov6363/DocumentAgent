# 问答生成模块 (Q&A Generators)

## 概述

问答生成模块是智能文档问答系统的核心组件，负责基于检索到的文档片段生成高质量的答案。模块采用模块化设计，支持多种LLM提供者和灵活的配置选项。

## 功能特性

### 🎯 核心功能
- **智能问答生成**: 基于检索到的文档片段生成准确、相关的答案
- **多种Prompt模板**: 支持文档问答、对话式问答、分析型问答、摘要生成等多种场景
- **答案质量评估**: 从相关性、完整性、准确性、清晰性、连贯性、事实性等维度评估答案质量
- **流式输出支持**: 支持实时流式答案生成，提升用户体验
- **批量处理**: 支持批量问题处理，提高处理效率

### 📊 质量保证
- **多维度评估**: 6个维度全面评估答案质量
- **置信度计算**: 基于检索质量和答案特征计算置信度分数
- **反馈机制**: 提供具体的优缺点分析和改进建议

### 🔧 扩展性
- **插件化设计**: 支持多种LLM提供者（OpenAI、其他API）
- **自定义Prompt**: 支持自定义和扩展Prompt模板
- **配置灵活**: 丰富的配置选项满足不同场景需求

## 模块结构

```
qa_generators/
├── __init__.py              # 模块入口
├── base.py                  # 基础抽象类和数据模型
├── openai_generator.py      # OpenAI问答生成器实现
├── prompt_templates.py      # Prompt模板系统
├── answer_evaluator.py      # 答案质量评估器
├── qa_manager.py           # 问答管理器（统一接口）
└── README.md               # 模块说明文档
```

## 核心组件

### 1. 基础数据模型 (base.py)

#### QARequest - 问答请求
```python
@dataclass
class QARequest:
    question: str                    # 用户问题
    user_id: Optional[str] = None   # 用户ID
    session_id: Optional[str] = None # 会话ID
    max_context_length: int = 4000  # 最大上下文长度
    temperature: float = 0.7        # 生成温度
    max_tokens: int = 1000          # 最大生成token数
    stream: bool = False            # 是否流式输出
    include_sources: bool = True    # 是否包含来源信息
    language: str = "zh"            # 回答语言
```

#### QAResponse - 问答响应
```python
@dataclass
class QAResponse:
    request_id: str                 # 请求ID
    answer: str                     # 生成的答案
    context: QAContext             # 使用的上下文
    confidence_score: Optional[float] = None  # 置信度分数
    processing_time: Optional[float] = None   # 处理时间
    sources: List[str] = field(default_factory=list)  # 参考来源
```

#### QAContext - 问答上下文
```python
@dataclass
class QAContext:
    retrieved_documents: List[SearchResult]  # 检索到的文档片段
    query_embedding: Optional[List[float]]   # 问题向量
    metadata: Optional[Dict[str, Any]]       # 额外上下文信息
```

### 2. 问答生成器 (openai_generator.py)

OpenAI问答生成器支持：
- GPT-3.5/GPT-4等模型
- 自定义API端点
- 流式和非流式生成
- 自动prompt类型识别
- 置信度计算

```python
# 创建OpenAI生成器
generator = OpenAIQAGenerator(
    api_key="your-api-key",
    model="gpt-3.5-turbo",
    temperature=0.7
)

await generator.initialize()

# 生成答案
response = await generator.generate_answer(request, context)
```

### 3. Prompt模板系统 (prompt_templates.py)

支持多种类型的Prompt模板：

#### 可用模板类型
- **SIMPLE_QA**: 简单问答
- **DOCUMENT_QA**: 文档问答（默认）
- **CONVERSATIONAL_QA**: 对话式问答
- **ANALYTICAL_QA**: 分析型问答
- **SUMMARIZATION**: 摘要生成

#### 使用示例
```python
from .prompt_templates import PromptTemplateFactory, PromptType

# 创建文档问答模板
template = PromptTemplateFactory.create_template(
    PromptType.DOCUMENT_QA,
    language="zh"
)

# 构建prompt
prompt = template.build_prompt(request, context)
```

### 4. 答案质量评估 (answer_evaluator.py)

#### 评估维度
1. **相关性 (Relevance)**: 答案与问题的相关程度
2. **完整性 (Completeness)**: 答案是否完整覆盖问题各方面
3. **准确性 (Accuracy)**: 答案的准确性和一致性
4. **清晰性 (Clarity)**: 表达是否清晰易懂
5. **连贯性 (Coherence)**: 逻辑是否连贯
6. **事实性 (Factuality)**: 是否基于文档事实

#### 使用示例
```python
evaluator = AnswerEvaluator()

quality = await evaluator.evaluate_answer(request, response, context)

print(f"总体分数: {quality.overall_score}")
print(f"等级: {quality.get_grade()}")
print(f"优点: {quality.strengths}")
print(f"建议: {quality.suggestions}")
```

### 5. 问答管理器 (qa_manager.py)

统一的问答接口，整合所有组件：

```python
# 创建QA管理器
manager = await QAManager.create_openai_manager(
    vector_manager=vector_manager,
    openai_api_key="your-api-key",
    model="gpt-3.5-turbo"
)

# 简单提问
response = await manager.ask_question(
    "这个文档的主要内容是什么？",
    user_id="user123"
)

# 流式回答
async for chunk in manager.answer_question_stream(request):
    print(chunk, end="", flush=True)

# 批量处理
responses = await manager.batch_answer_questions(requests)
```

## 使用指南

### 基本使用

1. **初始化组件**
```python
from ..vector_stores.vector_manager import VectorStoreManager
from .qa_manager import QAManager

# 创建向量管理器
vector_manager = await VectorStoreManager.create_chroma_manager(
    collection_name="my_documents",
    openai_api_key="your-embedding-api-key"
)

# 创建QA管理器
qa_manager = await QAManager.create_openai_manager(
    vector_manager=vector_manager,
    openai_api_key="your-openai-api-key",
    model="gpt-3.5-turbo"
)
```

2. **简单问答**
```python
response = await qa_manager.ask_question("什么是机器学习？")
print(f"答案: {response.answer}")
print(f"置信度: {response.confidence_score}")
print(f"来源: {response.sources}")
```

3. **高级配置**
```python
request = QARequest(
    question="分析这个算法的优缺点",
    temperature=0.3,  # 更保守的生成
    max_tokens=1500,  # 更长的答案
    language="zh",
    include_sources=True
)

response = await qa_manager.answer_question(request)
```

### 自定义扩展

#### 1. 自定义Prompt模板
```python
from .prompt_templates import PromptTemplate, PromptType

class CustomPromptTemplate(PromptTemplate):
    def __init__(self, language: str = "zh"):
        super().__init__(PromptType.DOCUMENT_QA, language)

    def build_prompt(self, request, context, **kwargs) -> str:
        # 实现自定义prompt逻辑
        return "your custom prompt"

# 注册自定义模板
PromptTemplateFactory.register_template(PromptType.DOCUMENT_QA, CustomPromptTemplate)
```

#### 2. 自定义评估维度
```python
from .answer_evaluator import AnswerEvaluator, QualityDimension

# 自定义权重
custom_weights = {
    QualityDimension.RELEVANCE: 0.3,
    QualityDimension.ACCURACY: 0.3,
    QualityDimension.CLARITY: 0.2,
    QualityDimension.COMPLETENESS: 0.2,
    QualityDimension.COHERENCE: 0.0,
    QualityDimension.FACTUALITY: 0.0
}

evaluator = AnswerEvaluator(weights=custom_weights)
```

## 配置选项

### QA生成器配置
```python
generator_config = {
    "model": "gpt-4",                # 使用的模型
    "temperature": 0.7,              # 生成温度
    "max_tokens": 2000,              # 最大token数
    "timeout": 60.0,                 # 请求超时时间
    "max_retries": 3,                # 最大重试次数
    "base_url": None                 # 自定义API端点
}
```

### 答案评估器配置
```python
evaluator_config = {
    "weights": custom_weights,       # 自定义评估权重
    "language": "zh"                 # 评估语言
}
```

### QA管理器配置
```python
manager_config = {
    "default_retrieval_k": 5,        # 默认检索数量
    "similarity_threshold": 0.0,     # 相似度阈值
    "enable_evaluation": True        # 是否启用评估
}
```

## 性能优化

### 1. 批量处理
```python
# 批量处理多个问题
requests = [
    QARequest(question="问题1"),
    QARequest(question="问题2"),
    QARequest(question="问题3")
]

responses = await qa_manager.batch_answer_questions(
    requests,
    max_concurrent=3  # 控制并发数
)
```

### 2. 流式输出
```python
# 实时流式答案生成
async for chunk in qa_manager.answer_question_stream(request):
    yield chunk  # 实时返回给前端
```

### 3. 缓存策略
```python
# 相似问题缓存（未来版本）
similar_questions = await qa_manager.get_similar_questions(
    "新问题",
    k=5
)
```

## 监控和统计

### 获取系统状态
```python
# 健康检查
health = await qa_manager.health_check()
print(f"系统状态: {health['status']}")

# 获取统计信息
stats = await qa_manager.get_stats()
print(f"成功率: {stats['success_rate']:.2%}")
print(f"平均响应时间: {stats['average_response_time']:.2f}s")
print(f"平均置信度: {stats['average_confidence']:.2f}")
```

### 错误处理
```python
response = await qa_manager.ask_question("问题")

if not response.is_successful():
    print(f"错误: {response.error_message}")
    print(f"状态: {response.status}")
```

## 最佳实践

### 1. 问题预处理
- 清理问题格式，去除无关字符
- 根据问题类型选择合适的prompt模板
- 设置合理的上下文长度限制

### 2. 上下文优化
- 合理设置检索数量（k值）
- 使用相似度阈值过滤低质量文档
- 根据问题复杂度调整上下文长度

### 3. 答案后处理
- 启用答案质量评估
- 根据置信度分数判断答案可靠性
- 保留来源信息以便用户验证

### 4. 性能优化
- 使用批量处理提高吞吐量
- 采用流式输出提升用户体验
- 合理配置并发数避免API限制

## 故障排查

### 常见问题

1. **初始化失败**
   - 检查API密钥是否正确
   - 确认网络连接是否正常
   - 验证模型名称是否有效

2. **答案质量差**
   - 检查检索到的文档相关性
   - 调整temperature参数
   - 尝试不同的prompt模板

3. **响应速度慢**
   - 减少检索文档数量
   - 降低max_tokens设置
   - 使用更快的模型

4. **API限制错误**
   - 减少并发请求数量
   - 增加重试间隔
   - 检查API配额使用情况

### 调试模式
```python
import logging

# 启用详细日志
logging.basicConfig(level=logging.DEBUG)

# 获取详细的错误信息
response = await qa_manager.ask_question("测试问题")
if response.metadata:
    print(f"调试信息: {response.metadata}")
```

## 更新日志

### Version 1.0.0
- 初始版本发布
- 支持OpenAI GPT系列模型
- 实现基础问答功能
- 集成答案质量评估
- 支持多种Prompt模板

### 后续规划
- [ ] 支持更多LLM提供者（Claude, LLaMA等）
- [ ] 实现对话记忆功能
- [ ] 添加答案缓存机制
- [ ] 支持多语言问答
- [ ] 集成Web搜索增强
- [ ] 实现用户反馈学习