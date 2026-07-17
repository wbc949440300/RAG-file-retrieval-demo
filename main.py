import os

from dotenv import load_dotenv

from src.rag_pipeline import RAGPipeline


def main():
    load_dotenv()

    openai_api_key = os.getenv("OPENAI_API_KEY")
    openai_base_url = os.getenv("OPENAI_BASE_URL") or None
    openai_model = os.getenv("OPENAI_MODEL", "deepseek-v4-pro")
    data_dir = os.getenv("DATA_DIR", "./data")

    print("初始化 RAG Pipeline...")
    pipeline = RAGPipeline(
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        model=openai_model,
        db_path="./chroma_db",
        collection_name="my_knowledge_base",
        chunk_size=500,
        overlap=50,
    )

    if openai_api_key:
        print("已启用 LLM 问答模式。")
    else:
        print("未配置 OPENAI_API_KEY，已启用本地检索演示模式。")

    if input("是否重新导入文档？(y/n): ").strip().lower() == "y":
        pipeline.ingest_directory(data_dir)

    stats = pipeline.get_stats()
    print(f"\n数据库统计：{stats['total_chunks']} 个文本块")

    print("\n" + "=" * 50)
    print("RAG 系统已就绪，输入 quit 退出")
    print("=" * 50)

    while True:
        question = input("\n你的问题: ").strip()

        if question.lower() in ["quit", "exit", "q"]:
            break

        if not question:
            continue

        print("\n思考中...")
        result = pipeline.query(question, top_k=3)

        print("\n" + "=" * 50)
        print("回答:")
        print(result["answer"])

        if result["sources"]:
            print("\n来源:")
            for i, source in enumerate(result["sources"], 1):
                print(f"{i}. {source['filename']}")

        print("=" * 50)


if __name__ == "__main__":
    main()
