📘 实践项目：智能文档问答 Agent

一句话简介：一个能基于文档进行问答，并结合搜索和对话记忆的智能助手。

核心功能

文档问答（Document Q&A）

支持上传 PDF / Markdown / TXT / 网页链接

文档内容解析后切分为片段，存入向量数据库

用户提问时，Agent 使用“向量检索 + LLM”生成答案

搜索增强（Search Augmentation）

当文档知识不足时，Agent 调用 Web 搜索 API（如 Tavily / DuckDuckGo / SerpAPI）

将搜索结果与本地知识结合，给出更完整的回答

对话记忆（Conversation Memory）

短期记忆：多轮对话上下文（保持上下文连续性）

长期记忆：存储用户提问与答案，支持跨会话追溯（向量数据库实现）

架构设计
                ┌─────────────────────┐
                │      前端 UI         │
                │  (React / Next.js)   │
                └─────────┬───────────┘
                          │
                    HTTP / WebSocket
                          │
                ┌─────────▼───────────┐
                │      后端 API        │
                │   (FastAPI / Flask)  │
                └─────────┬───────────┘
                          │
        ┌─────────────────┼─────────────────┐
        │                 │                 │
┌───────▼───────┐ ┌───────▼───────┐ ┌───────▼─────────┐
│   向量数据库   │ │   Web 搜索 API │ │   对话记忆管理   │
│ (Chroma/Pine…) │ │ (Tavily/Serp) │ │ (LangChain Mem) │
└───────▲───────┘ └───────▲───────┘ └───────▲─────────┘
        │                 │                 │
        └─────────────────┼─────────────────┘
                          │
                ┌─────────▼───────────┐
                │      LLM 模型        │
                │ (OpenAI / LLaMA …)   │
                └─────────────────────┘

实现步骤
第 1 步：文档问答 MVP

解析文档（PDF → text）

切分 + 向量化存储（Chroma）

用户提问 → 检索相关片段 → LLM 生成回答

第 2 步：搜索增强

集成 Web 搜索 API

Agent 判断：文档检索是否不足 → 调用搜索 API

LLM 整合文档知识 + 搜索结果 → 输出回答

第 3 步：对话记忆

ConversationBufferMemory：保持单次对话上下文

ConversationSummaryMemory：总结并存储为长期记忆

使用向量数据库存储历史问答，可跨会话调用

你能练到的知识点

文档处理：文本解析、分块、embedding

向量数据库：Chroma/Pinecone 基本操作

Agent 框架：LangChain（RetrievalQA、Memory 模块）

搜索增强：API 调用 + 多来源信息整合

对话记忆：BufferMemory / SummaryMemory 的使用

全栈整合：FastAPI + React 前端聊天 UI

💡 最终效果：你会得到一个类似 “ChatGPT + 本地知识库” 的智能助手，既能问本地文档，也能联网搜索，并且能记住对话内容。
