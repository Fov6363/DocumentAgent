from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from enum import Enum

from .base import QARequest, QAContext


class PromptType(Enum):
    """Prompt类型"""
    SIMPLE_QA = "simple_qa"
    DOCUMENT_QA = "document_qa"
    CONVERSATIONAL_QA = "conversational_qa"
    ANALYTICAL_QA = "analytical_qa"
    SUMMARIZATION = "summarization"


@dataclass
class PromptTemplate(ABC):
    """Prompt模板基础类"""

    template_type: PromptType
    language: str = "zh"

    @abstractmethod
    def build_prompt(self,
                    request: QARequest,
                    context: QAContext,
                    **kwargs) -> str:
        """
        构建prompt

        Args:
            request: 问答请求
            context: 问答上下文
            **kwargs: 额外参数

        Returns:
            构建好的prompt字符串
        """
        pass

    def get_system_prompt(self) -> str:
        """获取系统prompt"""
        return ""

    def get_user_prompt(self,
                       request: QARequest,
                       context: QAContext,
                       **kwargs) -> str:
        """获取用户prompt"""
        return self.build_prompt(request, context, **kwargs)


class DefaultPromptTemplate(PromptTemplate):
    """默认文档问答Prompt模板"""

    def __init__(self, language: str = "zh"):
        super().__init__(PromptType.DOCUMENT_QA, language)

    def get_system_prompt(self) -> str:
        """获取系统prompt"""
        if self.language == "zh":
            return """你是一个专业的文档问答助手。请基于提供的文档内容回答用户的问题。

回答要求：
1. 优先使用文档中的信息回答问题
2. 如果文档中没有相关信息，请明确说明
3. 保持回答的准确性和客观性
4. 适当引用文档内容支持你的回答
5. 回答要简洁明了，重点突出

注意：
- 不要编造文档中不存在的信息
- 如果问题涉及多个方面，请分点回答
- 在适当的地方引用具体的文档片段"""

        else:
            return """You are a professional document Q&A assistant. Please answer user questions based on the provided document content.

Requirements:
1. Prioritize using information from the documents to answer questions
2. If there is no relevant information in the documents, please state clearly
3. Maintain accuracy and objectivity in answers
4. Appropriately quote document content to support your answers
5. Keep answers concise and focused

Note:
- Do not fabricate information that does not exist in the documents
- If the question involves multiple aspects, please answer point by point
- Quote specific document fragments where appropriate"""

    def build_prompt(self,
                    request: QARequest,
                    context: QAContext,
                    **kwargs) -> str:
        """构建文档问答prompt"""

        # 准备上下文文档
        context_text = ""
        if context.retrieved_documents:
            context_docs = []
            for i, result in enumerate(context.retrieved_documents):
                doc_content = result.document.content.strip()
                similarity = result.similarity_score
                source = result.document.source or "未知来源"

                doc_text = f"""[文档片段 {i+1}] (相似度: {similarity:.3f}, 来源: {source})
{doc_content}
"""
                context_docs.append(doc_text)

            context_text = "\n".join(context_docs)

        # 构建用户prompt
        if self.language == "zh":
            user_prompt = f"""基于以下文档内容，请回答用户的问题：

=== 相关文档 ===
{context_text if context_text else '没有找到相关文档内容。'}

=== 用户问题 ===
{request.question}

=== 回答 ===
"""
        else:
            user_prompt = f"""Based on the following document content, please answer the user's question:

=== Relevant Documents ===
{context_text if context_text else 'No relevant document content found.'}

=== User Question ===
{request.question}

=== Answer ===
"""

        # 添加额外上下文
        if request.additional_context:
            if self.language == "zh":
                user_prompt = f"""补充信息：{request.additional_context}

{user_prompt}"""
            else:
                user_prompt = f"""Additional context: {request.additional_context}

{user_prompt}"""

        return user_prompt


class ConversationalPromptTemplate(PromptTemplate):
    """对话式问答Prompt模板"""

    def __init__(self, language: str = "zh"):
        super().__init__(PromptType.CONVERSATIONAL_QA, language)

    def get_system_prompt(self) -> str:
        """获取系统prompt"""
        if self.language == "zh":
            return """你是一个智能的对话式文档问答助手。你可以基于提供的文档进行多轮对话，帮助用户深入理解文档内容。

对话特点：
1. 记住对话历史，保持上下文连续性
2. 能够根据之前的问答进行深入讨论
3. 主动提出相关问题引导用户思考
4. 用自然、友好的语调交流
5. 在必要时要求用户澄清问题

回答原则：
- 基于文档内容提供准确信息
- 保持对话的连贯性和逻辑性
- 适时总结要点和关键信息
- 鼓励用户进一步探索相关内容"""

        else:
            return """You are an intelligent conversational document Q&A assistant. You can engage in multi-turn conversations based on provided documents to help users deeply understand the document content.

Conversational characteristics:
1. Remember conversation history and maintain contextual continuity
2. Engage in deep discussions based on previous Q&A
3. Proactively ask relevant questions to guide user thinking
4. Communicate in a natural and friendly tone
5. Ask for clarification when necessary

Answer principles:
- Provide accurate information based on document content
- Maintain conversation coherence and logic
- Summarize key points and information when appropriate
- Encourage users to further explore related content"""

    def build_prompt(self,
                    request: QARequest,
                    context: QAContext,
                    conversation_history: Optional[List[Dict[str, str]]] = None,
                    **kwargs) -> str:
        """构建对话式prompt"""

        # 准备文档上下文
        context_text = ""
        if context.retrieved_documents:
            context_docs = []
            for i, result in enumerate(context.retrieved_documents):
                doc_content = result.document.content.strip()
                source = result.document.source or "未知来源"

                doc_text = f"""[参考文档 {i+1}] (来源: {source})
{doc_content}
"""
                context_docs.append(doc_text)

            context_text = "\n".join(context_docs)

        # 准备对话历史
        history_text = ""
        if conversation_history:
            history_items = []
            for item in conversation_history[-5:]:  # 只保留最近5轮对话
                if self.language == "zh":
                    history_items.append(f"用户: {item.get('question', '')}")
                    history_items.append(f"助手: {item.get('answer', '')}")
                else:
                    history_items.append(f"User: {item.get('question', '')}")
                    history_items.append(f"Assistant: {item.get('answer', '')}")

            if history_items:
                if self.language == "zh":
                    history_text = f"""=== 对话历史 ===
{chr(10).join(history_items)}

"""
                else:
                    history_text = f"""=== Conversation History ===
{chr(10).join(history_items)}

"""

        # 构建完整prompt
        if self.language == "zh":
            user_prompt = f"""{history_text}=== 参考文档 ===
{context_text if context_text else '没有找到相关文档内容。'}

=== 当前问题 ===
{request.question}

请基于文档内容和对话历史，为用户提供有帮助的回答。如果问题与之前的讨论相关，请建立适当的联系。"""

        else:
            user_prompt = f"""{history_text}=== Reference Documents ===
{context_text if context_text else 'No relevant document content found.'}

=== Current Question ===
{request.question}

Please provide a helpful answer based on the document content and conversation history. If the question is related to previous discussions, please establish appropriate connections."""

        return user_prompt


class AnalyticalPromptTemplate(PromptTemplate):
    """分析型问答Prompt模板"""

    def __init__(self, language: str = "zh"):
        super().__init__(PromptType.ANALYTICAL_QA, language)

    def get_system_prompt(self) -> str:
        """获取系统prompt"""
        if self.language == "zh":
            return """你是一个专业的文档分析助手。你擅长对文档内容进行深入分析，包括逻辑推理、因果关系分析、趋势识别等。

分析能力：
1. 识别文档中的关键信息和模式
2. 分析信息之间的关联性和因果关系
3. 提供基于数据的洞察和结论
4. 比较不同观点或方法的优缺点
5. 预测可能的趋势或结果

分析方法：
- 采用结构化的分析框架
- 提供多角度的观点
- 支持结论的证据引用
- 识别潜在的局限性和风险
- 提出可行的建议和解决方案"""

        else:
            return """You are a professional document analysis assistant. You excel at in-depth analysis of document content, including logical reasoning, causal analysis, trend identification, etc.

Analytical capabilities:
1. Identify key information and patterns in documents
2. Analyze relationships and causality between information
3. Provide data-based insights and conclusions
4. Compare pros and cons of different viewpoints or methods
5. Predict possible trends or outcomes

Analysis methods:
- Use structured analytical frameworks
- Provide multi-perspective viewpoints
- Support conclusions with evidence citations
- Identify potential limitations and risks
- Propose feasible recommendations and solutions"""

    def build_prompt(self,
                    request: QARequest,
                    context: QAContext,
                    analysis_type: str = "general",
                    **kwargs) -> str:
        """构建分析型prompt"""

        # 准备文档上下文
        context_text = ""
        if context.retrieved_documents:
            context_docs = []
            for i, result in enumerate(context.retrieved_documents):
                doc_content = result.document.content.strip()
                source = result.document.source or "未知来源"
                metadata = result.document.metadata or {}

                doc_text = f"""[数据源 {i+1}] (来源: {source})
内容: {doc_content}
相似度: {result.similarity_score:.3f}
元数据: {metadata}
"""
                context_docs.append(doc_text)

            context_text = "\n".join(context_docs)

        # 根据分析类型定制prompt
        analysis_instructions = ""
        if self.language == "zh":
            analysis_prompts = {
                "trend": "请分析文档中提到的趋势和变化模式，预测可能的发展方向。",
                "comparison": "请比较文档中的不同观点、方法或方案，分析各自的优缺点。",
                "causal": "请分析文档中提到的因果关系，识别关键影响因素。",
                "risk": "请识别文档中提到的风险因素和潜在问题，提出应对建议。",
                "general": "请对文档内容进行深入分析，提供关键洞察和结论。"
            }
            analysis_instructions = analysis_prompts.get(analysis_type, analysis_prompts["general"])
        else:
            analysis_prompts = {
                "trend": "Please analyze the trends and patterns mentioned in the documents and predict possible future directions.",
                "comparison": "Please compare different viewpoints, methods or solutions in the documents and analyze their pros and cons.",
                "causal": "Please analyze the causal relationships mentioned in the documents and identify key influencing factors.",
                "risk": "Please identify risk factors and potential issues mentioned in the documents and provide countermeasures.",
                "general": "Please conduct an in-depth analysis of the document content and provide key insights and conclusions."
            }
            analysis_instructions = analysis_prompts.get(analysis_type, analysis_prompts["general"])

        # 构建完整prompt
        if self.language == "zh":
            user_prompt = f"""=== 分析任务 ===
{analysis_instructions}

=== 用户问题 ===
{request.question}

=== 相关文档数据 ===
{context_text if context_text else '没有找到相关文档内容。'}

=== 分析要求 ===
请提供结构化的分析，包括：
1. 关键发现和重要信息
2. 深层次的洞察和解释
3. 支持结论的证据
4. 可能的影响和建议
5. 分析的局限性（如果有）

=== 分析结果 ==="""

        else:
            user_prompt = f"""=== Analysis Task ===
{analysis_instructions}

=== User Question ===
{request.question}

=== Relevant Document Data ===
{context_text if context_text else 'No relevant document content found.'}

=== Analysis Requirements ===
Please provide a structured analysis including:
1. Key findings and important information
2. Deep insights and explanations
3. Evidence supporting conclusions
4. Possible implications and recommendations
5. Limitations of the analysis (if any)

=== Analysis Results ==="""

        return user_prompt


class SummarizationPromptTemplate(PromptTemplate):
    """摘要生成Prompt模板"""

    def __init__(self, language: str = "zh"):
        super().__init__(PromptType.SUMMARIZATION, language)

    def get_system_prompt(self) -> str:
        """获取系统prompt"""
        if self.language == "zh":
            return """你是一个专业的文档摘要生成助手。你能够从复杂的文档中提取关键信息，生成简洁、准确、结构化的摘要。

摘要特点：
1. 保留最重要的信息和观点
2. 逻辑清晰，结构合理
3. 语言简洁，易于理解
4. 忠于原文，不添加主观判断
5. 根据需要调整摘要长度和详细程度

摘要类型：
- 执行摘要：突出关键结论和建议
- 内容摘要：概述主要内容和结构
- 关键点摘要：列出最重要的要点
- 主题摘要：按主题分类组织内容"""

        else:
            return """You are a professional document summarization assistant. You can extract key information from complex documents and generate concise, accurate, and structured summaries.

Summary characteristics:
1. Retain the most important information and viewpoints
2. Clear logic and reasonable structure
3. Concise language, easy to understand
4. Faithful to the original text without subjective judgments
5. Adjust summary length and detail level as needed

Summary types:
- Executive summary: highlight key conclusions and recommendations
- Content summary: overview of main content and structure
- Key points summary: list the most important points
- Thematic summary: organize content by topics"""

    def build_prompt(self,
                    request: QARequest,
                    context: QAContext,
                    summary_type: str = "content",
                    max_length: int = 500,
                    **kwargs) -> str:
        """构建摘要prompt"""

        # 准备文档内容
        context_text = ""
        if context.retrieved_documents:
            doc_contents = []
            for result in context.retrieved_documents:
                doc_content = result.document.content.strip()
                source = result.document.source or "未知来源"
                doc_contents.append(f"来源: {source}\n{doc_content}")

            context_text = "\n\n---\n\n".join(doc_contents)

        # 根据摘要类型定制prompt
        if self.language == "zh":
            summary_instructions = {
                "executive": f"请生成一份执行摘要（不超过{max_length}字），重点突出关键结论、建议和行动要点。",
                "content": f"请生成一份内容摘要（不超过{max_length}字），概述文档的主要内容和结构。",
                "keypoints": f"请提取文档的关键要点（不超过{max_length}字），以要点列表的形式呈现。",
                "thematic": f"请按主题分类生成摘要（不超过{max_length}字），每个主题单独说明。"
            }
            instruction = summary_instructions.get(summary_type, summary_instructions["content"])
        else:
            summary_instructions = {
                "executive": f"Please generate an executive summary (no more than {max_length} words) highlighting key conclusions, recommendations, and action items.",
                "content": f"Please generate a content summary (no more than {max_length} words) outlining the main content and structure of the document.",
                "keypoints": f"Please extract key points from the document (no more than {max_length} words) presented as a bullet list.",
                "thematic": f"Please generate a thematic summary (no more than {max_length} words) organized by topics, with each theme explained separately."
            }
            instruction = summary_instructions.get(summary_type, summary_instructions["content"])

        # 构建完整prompt
        if self.language == "zh":
            user_prompt = f"""=== 摘要任务 ===
{instruction}

用户具体要求: {request.question}

=== 待摘要文档 ===
{context_text if context_text else '没有提供文档内容。'}

=== 摘要结果 ==="""

        else:
            user_prompt = f"""=== Summarization Task ===
{instruction}

User specific requirements: {request.question}

=== Documents to Summarize ===
{context_text if context_text else 'No document content provided.'}

=== Summary Result ==="""

        return user_prompt


class PromptTemplateFactory:
    """Prompt模板工厂"""

    _templates = {
        PromptType.SIMPLE_QA: DefaultPromptTemplate,
        PromptType.DOCUMENT_QA: DefaultPromptTemplate,
        PromptType.CONVERSATIONAL_QA: ConversationalPromptTemplate,
        PromptType.ANALYTICAL_QA: AnalyticalPromptTemplate,
        PromptType.SUMMARIZATION: SummarizationPromptTemplate,
    }

    @classmethod
    def create_template(cls,
                       template_type: PromptType,
                       language: str = "zh",
                       **kwargs) -> PromptTemplate:
        """
        创建prompt模板

        Args:
            template_type: 模板类型
            language: 语言
            **kwargs: 额外参数

        Returns:
            Prompt模板实例
        """
        template_class = cls._templates.get(template_type)
        if not template_class:
            template_class = DefaultPromptTemplate

        return template_class(language=language, **kwargs)

    @classmethod
    def register_template(cls,
                         template_type: PromptType,
                         template_class: type) -> None:
        """
        注册新的prompt模板类

        Args:
            template_type: 模板类型
            template_class: 模板类
        """
        cls._templates[template_type] = template_class

    @classmethod
    def get_available_types(cls) -> List[PromptType]:
        """获取可用的模板类型"""
        return list(cls._templates.keys())