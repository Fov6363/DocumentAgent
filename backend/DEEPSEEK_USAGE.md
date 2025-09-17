# DeepSeek API 集成使用指南

## 概述

问答生成模块现已支持 DeepSeek API 服务。DeepSeek 是深度求索开发的高性能大语言模型，在中文理解和生成方面表现优异。

## 快速开始

### 1. 获取 DeepSeek API Key

1. 访问 [DeepSeek 官网](https://platform.deepseek.com/)
2. 注册账号并登录
3. 在控制台中创建 API Key
4. 复制 API Key 备用

### 2. 设置环境变量

```bash
# 设置 DeepSeek API Key（必需）
export DEEPSEEK_API_KEY="your-deepseek-api-key"

# 设置 OpenAI API Key（可选，用于embedding）
export OPENAI_API_KEY="your-openai-api-key"
```

### 3. 基础使用示例

```python
import asyncio
from app.core.vector_stores.vector_manager import VectorStoreManager
from app.core.qa_generators import QAManager

async def main():
    # 创建向量管理器
    vector_manager = await VectorStoreManager.create_chroma_manager(
        collection_name="my_documents",
        persist_directory="./chroma_db",
        openai_api_key="your-openai-api-key"  # 用于embedding
    )

    # 创建 DeepSeek QA 管理器
    qa_manager = await QAManager.create_deepseek_manager(
        vector_manager=vector_manager,
        deepseek_api_key="your-deepseek-api-key",
        model="deepseek-chat"
    )

    # 提问
    response = await qa_manager.ask_question("什么是人工智能？")
    print(f"答案: {response.answer}")
    print(f"置信度: {response.confidence_score}")

asyncio.run(main())
```

## 支持的 DeepSeek 模型

### 1. deepseek-chat（推荐）
- **用途**: 通用对话和问答
- **特点**: 平衡的性能和成本
- **最大上下文**: 32K tokens
- **适用场景**: 文档问答、对话系统

### 2. deepseek-coder
- **用途**: 代码生成和分析
- **特点**: 专门优化的代码理解能力
- **适用场景**: 技术文档问答、代码解释

### 3. deepseek-reasoner
- **用途**: 复杂推理任务
- **特点**: 增强的逻辑推理能力
- **适用场景**: 分析型问答、复杂问题解答

## 配置选项

### DeepSeek 生成器配置

```python
generator_config = {
    "model": "deepseek-chat",      # 模型名称
    "temperature": 0.7,            # 生成随机性 (0-2)
    "max_tokens": 1500,            # 最大输出长度
    "timeout": 60.0,               # 请求超时时间
    "max_retries": 3               # 最大重试次数
}

qa_manager = await QAManager.create_deepseek_manager(
    vector_manager=vector_manager,
    deepseek_api_key=api_key,
    generator_config=generator_config
)
```

### QA 管理器配置

```python
manager_config = {
    "default_retrieval_k": 5,        # 默认检索文档数量
    "similarity_threshold": 0.3,     # 相似度阈值
    "enable_evaluation": True        # 是否启用答案质量评估
}
```

## 高级功能

### 1. 流式问答

```python
from app.core.qa_generators import QARequest

request = QARequest(
    question="请详细解释机器学习的原理",
    temperature=0.8,
    max_tokens=1200,
    stream=True
)

async for chunk in qa_manager.answer_question_stream(request):
    print(chunk, end="", flush=True)
```

### 2. 批量处理

```python
questions = ["问题1", "问题2", "问题3"]
requests = [QARequest(question=q) for q in questions]

responses = await qa_manager.batch_answer_questions(
    requests,
    max_concurrent=3
)

for response in responses:
    if response.is_successful():
        print(f"答案: {response.answer}")
    else:
        print(f"错误: {response.error_message}")
```

### 3. 质量评估

```python
response = await qa_manager.ask_question("测试问题")

if response.metadata and "quality_evaluation" in response.metadata:
    evaluation = response.metadata["quality_evaluation"]
    print(f"质量等级: {evaluation['grade']}")
    print(f"总体分数: {evaluation['overall_score']}")
    print(f"优点: {evaluation['strengths']}")
    print(f"建议: {evaluation['suggestions']}")
```

## 运行测试

### 1. 导入测试（无需API Key）

```bash
python test_qa_import.py
```

### 2. DeepSeek 功能测试

```bash
# 设置环境变量
export DEEPSEEK_API_KEY="your-deepseek-api-key"
export OPENAI_API_KEY="your-openai-api-key"  # 可选

# 运行 DeepSeek 专用测试
python test_deepseek_qa.py

# 或运行通用测试（会优先使用DeepSeek）
python test_qa_generator.py
```

## 性能比较

### DeepSeek vs OpenAI

| 特性 | DeepSeek | OpenAI GPT-3.5 | OpenAI GPT-4 |
|------|----------|----------------|--------------|
| 中文理解 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 英文理解 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 代码生成 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 推理能力 | ⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 响应速度 | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| 成本效益 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐ |

## 故障排查

### 常见问题

1. **API Key 错误**
   ```
   错误: 401 Unauthorized
   解决: 检查 DEEPSEEK_API_KEY 是否正确设置
   ```

2. **模型不存在**
   ```
   错误: Model not found
   解决: 检查模型名称是否正确（deepseek-chat, deepseek-coder 等）
   ```

3. **请求超时**
   ```
   错误: Request timeout
   解决: 增加 timeout 设置或检查网络连接
   ```

4. **Token 限制**
   ```
   错误: Token limit exceeded
   解决: 减少 max_tokens 设置或缩短输入内容
   ```

### 调试模式

```python
import logging

# 启用详细日志
logging.basicConfig(level=logging.DEBUG)

# 健康检查
health = await qa_manager.health_check()
print(f"系统状态: {health}")

# 获取提供者信息
info = await qa_manager.qa_generator.get_provider_info()
print(f"提供者信息: {info}")
```

## 最佳实践

### 1. 参数调优

- **中文问答**: `temperature=0.7`, `max_tokens=1200`
- **技术文档**: `temperature=0.5`, `max_tokens=1500`
- **创意写作**: `temperature=0.9`, `max_tokens=2000`

### 2. 上下文管理

- 设置合适的检索数量（3-5个文档片段）
- 使用相似度阈值过滤无关内容
- 根据问题复杂度调整上下文长度

### 3. 错误处理

```python
try:
    response = await qa_manager.ask_question(question)
    if response.is_successful():
        return response.answer
    else:
        logger.error(f"QA failed: {response.error_message}")
        return "抱歉，我无法回答这个问题。"
except Exception as e:
    logger.error(f"Unexpected error: {e}")
    return "系统暂时不可用，请稍后重试。"
```

## 更新日志

### v1.0.0 (2024-01-xx)
- ✅ 支持 DeepSeek API 集成
- ✅ 兼容 OpenAI 接口格式
- ✅ 支持多种 DeepSeek 模型
- ✅ 优化中文问答性能
- ✅ 集成答案质量评估

### 后续计划
- [ ] 支持 DeepSeek 多模态模型
- [ ] 优化 token 使用效率
- [ ] 添加成本监控功能
- [ ] 支持自定义 prompt 模板

## 联系支持

如果遇到问题，请：

1. 检查本文档的故障排查部分
2. 查看详细的错误日志
3. 在项目 Issues 中提交问题
4. 参考 DeepSeek 官方文档

---

**注意**: 使用 DeepSeek API 需要有效的 API Key 和网络连接。请确保遵守 DeepSeek 的服务条款和使用限制。