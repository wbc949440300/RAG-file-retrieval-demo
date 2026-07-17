"""向量存储模块。"""
import hashlib
import math
import re
from typing import Dict, List

import chromadb


class SimpleHashEmbeddingFunction:
    """本地简易 embedding，避免 Chroma 默认模型首次运行时联网下载。

    这个 embedding 只适合学习 RAG 流程，不适合生产效果评估。
    后续可以替换成 OpenAI、BGE、通义等正式 embedding 模型。
    """

    def __init__(self, dimensions: int = 384):
        self.dimensions = dimensions

    def name(self) -> str:
        return "simple_hash_embedding"

    def __call__(self, input: List[str]) -> List[List[float]]:
        return [self._embed_text(text) for text in input]

    def _embed_text(self, text: str) -> List[float]:
        vector = [0.0] * self.dimensions
        tokens = self._tokenize(text)

        for token in tokens:
            digest = hashlib.md5(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector

        return [value / norm for value in vector]

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        lowered = text.lower()
        words = re.findall(r"[a-z0-9_]+", lowered)
        chinese_chars = re.findall(r"[\u4e00-\u9fff]", lowered)
        chinese_bigrams = [
            "".join(chinese_chars[index:index + 2])
            for index in range(len(chinese_chars) - 1)
        ]
        return words + chinese_chars + chinese_bigrams


class VectorStore:
    """Chroma 向量库存储封装。"""

    def __init__(self, db_path: str = "./chroma_db", collection_name: str = "documents"):
        self.embedding_function = SimpleHashEmbeddingFunction()
        self.client = chromadb.PersistentClient(path=db_path)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: List[Dict], batch_size: int = 100):
        """批量添加文本块到向量库。"""
        total = len(chunks)

        for index in range(0, total, batch_size):
            batch = chunks[index:index + batch_size]

            texts = [chunk["text"] for chunk in batch]
            metadatas = [chunk["metadata"] for chunk in batch]
            ids = [chunk["metadata"]["chunk_id"] for chunk in batch]
            embeddings = self.embedding_function(texts)

            self.collection.upsert(
                documents=texts,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids,
            )

            current = min(index + batch_size, total)
            print(f"已添加 {current}/{total} 个文本块")

    def search(self, query: str, top_k: int = 3, filter_dict: Dict | None = None) -> Dict:
        """搜索相关文档片段。"""
        query_embedding = self.embedding_function([query])[0]
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_dict,
        )

        return {
            "documents": results["documents"][0],
            "metadatas": results["metadatas"][0],
            "distances": results["distances"][0],
        }

    def count(self) -> int:
        """获取文本块数量。"""
        return self.collection.count()

    def clear(self):
        """清空当前集合。"""
        collection_name = self.collection.name
        self.client.delete_collection(collection_name)
        self.collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
