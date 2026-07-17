"""检索和生成模块。"""
from typing import Dict, List

from openai import OpenAI


class Retriever:
    """检索器。"""

    def __init__(
        self,
        vector_store,
        llm_client: OpenAI | None = None,
        model: str = "deepseek-v4-pro",
    ):
        self.vector_store = vector_store
        self.llm_client = llm_client
        self.model = model

    def retrieve_and_generate(
        self,
        query: str,
        top_k: int = 3,
        model: str | None = None,
    ) -> Dict:
        """检索相关资料并生成答案。"""
        search_results = self.vector_store.search(query, top_k=top_k)

        if not search_results["documents"]:
            return {
                "answer": "抱歉，我没有找到相关信息。",
                "sources": [],
                "retrieved_docs": [],
            }

        sources = self._extract_sources(search_results["metadatas"])

        if self.llm_client is None:
            return {
                "answer": self._build_demo_answer(search_results["documents"][0]),
                "sources": sources,
                "retrieved_docs": search_results["documents"],
            }

        context = self._build_context(search_results["documents"])
        prompt = self._build_prompt(query, context)

        response = self.llm_client.chat.completions.create(
            model=model or self.model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个知识库问答助手，请严格基于提供的文档内容回答问题。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
        )

        answer = response.choices[0].message.content
        return {
            "answer": answer,
            "sources": sources,
            "retrieved_docs": search_results["documents"],
        }

    def retrieve_and_generate_stream(
        self,
        query: str,
        top_k: int = 3,
        model: str | None = None,
    ):
        """流式输出版本。"""
        search_results = self.vector_store.search(query, top_k=top_k)

        if not search_results["documents"]:
            yield "抱歉，我没有找到相关信息。"
            return

        if self.llm_client is None:
            yield self._build_demo_answer(search_results["documents"][0])
            return

        context = self._build_context(search_results["documents"])
        prompt = self._build_prompt(query, context)

        stream = self.llm_client.chat.completions.create(
            model=model or self.model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个知识库问答助手，请严格基于提供的文档内容回答问题。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            stream=True,
        )

        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content

    @staticmethod
    def _build_context(documents: List[str]) -> str:
        """构造上下文。"""
        context = ""
        for i, doc in enumerate(documents, 1):
            context += f"\n文档 {i}:\n{doc}\n"
        return context

    @staticmethod
    def _build_demo_answer(document: str) -> str:
        """在未配置模型密钥时返回最相关的证据片段。"""
        return (
            "【本地检索演示模式】未配置模型 API 密钥，以下为最相关的文档片段：\n\n"
            f"{document}"
        )

    @staticmethod
    def _build_prompt(query: str, context: str) -> str:
        """构造 Prompt。"""
        return f"""请根据以下文档回答问题。

文档内容：
{context}

问题：
{query}

要求：
1. 只基于文档内容回答，不要编造信息。
2. 如果文档中没有相关信息，请明确说明。
3. 回答要准确、简洁。
4. 如果可能，请引用文档中的原文。

回答："""

    @staticmethod
    def _extract_sources(metadatas: List[Dict]) -> List[Dict]:
        """提取来源信息。"""
        sources = []
        seen = set()

        for meta in metadatas:
            source = meta.get("source", "unknown")
            if source not in seen:
                sources.append({
                    "source": source,
                    "filename": meta.get("filename", "unknown"),
                })
                seen.add(source)

        return sources
