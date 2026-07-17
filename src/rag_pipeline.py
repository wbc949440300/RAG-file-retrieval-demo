from openai import OpenAI

from .document_loader import DocumentLoader
from .retriever import Retriever
from .text_processor import TextProcessor
from .vector_store import VectorStore


class RAGPipeline:
    """完整 RAG 流程封装。"""

    def __init__(
        self,
        openai_api_key: str | None = None,
        openai_base_url: str | None = None,
        model: str = "deepseek-v4-pro",
        db_path: str = "./chroma_db",
        collection_name: str = "documents",
        chunk_size: int = 500,
        overlap: int = 50,
    ):
        self.model = model
        self.loader = DocumentLoader()
        self.processor = TextProcessor(chunk_size=chunk_size, overlap=overlap)
        self.vector_store = VectorStore(db_path=db_path, collection_name=collection_name)

        self.llm_client = None
        if openai_api_key:
            self.llm_client = OpenAI(
                api_key=openai_api_key,
                base_url=openai_base_url,
            )
        self.retriever = Retriever(self.vector_store, self.llm_client, model=self.model)

    def ingest_directory(self, dir_path: str):
        """导入目录中的文档：加载 -> 切分 -> 入库。"""
        print(f"\n开始处理目录：{dir_path}")
        print("=" * 50)

        print("\n[1/3] 加载文档...")
        documents = self.loader.load_directory(dir_path)
        print(f"成功加载 {len(documents)} 个文档")

        print("\n[2/3] 处理文档：清洗 + 切分...")
        all_chunks = []
        for doc in documents:
            chunks = self.processor.process(doc)
            all_chunks.extend(chunks)
        print(f"生成 {len(all_chunks)} 个文本块")

        print("\n[3/3] 存储到向量数据库...")
        self.vector_store.add_chunks(all_chunks)
        print(f"完成，数据库中共有 {self.vector_store.count()} 个文本块")

    def query(self, question: str, top_k: int = 3) -> dict:
        """执行一次问答。"""
        return self.retriever.retrieve_and_generate(question, top_k=top_k)

    def query_stream(self, question: str, top_k: int = 3):
        """流式问答。"""
        return self.retriever.retrieve_and_generate_stream(question, top_k=top_k)

    def get_stats(self) -> dict:
        """获取统计信息。"""
        return {
            "total_chunks": self.vector_store.count(),
        }
