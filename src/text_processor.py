"""文本处理模块。"""
import hashlib
import re
from typing import Dict, List


class TextProcessor:
    """负责文本清洗、切分和 chunk 元数据生成。"""

    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        if overlap >= chunk_size:
            raise ValueError("overlap 必须小于 chunk_size")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def process(self, document: Dict) -> List[Dict]:
        """处理单个文档：清洗 -> 切分 -> 添加元数据。"""
        text = self._clean_text(document["text"])
        chunks = self._chunk_text(text)

        processed_chunks = []
        for index, chunk in enumerate(chunks):
            chunk_id = self._generate_chunk_id(document["metadata"]["source"], index)
            processed_chunks.append({
                "text": chunk,
                "metadata": {
                    **document["metadata"],
                    "chunk_id": chunk_id,
                    "chunk_index": index,
                    "total_chunks": len(chunks),
                    "chunk_size": len(chunk),
                },
            })

        return processed_chunks

    def _clean_text(self, text: str) -> str:
        """做最基础的文本清洗。"""
        text = re.sub(r"<[^>]+>", "", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    def _chunk_text(self, text: str) -> List[str]:
        """按长度切分文本，并尽量在中文/英文句号处断开。"""
        if not text:
            return []

        chunks = []
        start = 0

        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunk = text[start:end]

            if end < len(text):
                split_at = max(
                    chunk.rfind("。"),
                    chunk.rfind("！"),
                    chunk.rfind("？"),
                    chunk.rfind("."),
                    chunk.rfind("!"),
                    chunk.rfind("?"),
                )
                if split_at > self.chunk_size * 0.5:
                    chunk = chunk[:split_at + 1]
                    end = start + split_at + 1

            chunks.append(chunk)
            start = max(end - self.overlap, start + 1)

        return chunks

    @staticmethod
    def _generate_chunk_id(file_path: str, chunk_index: int) -> str:
        """生成稳定的 chunk ID。"""
        file_hash = hashlib.md5(file_path.encode("utf-8")).hexdigest()[:8]
        return f"{file_hash}_chunk_{chunk_index}"
