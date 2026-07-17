# RAG 文件检索 Demo

一个面向学习和原型验证的本地知识库问答示例。项目会读取目录中的文档，完成文本清洗和分块，将文本写入 Chroma 向量数据库；提问时检索最相关的内容，再通过 OpenAI 兼容接口调用大语言模型生成回答，并输出引用来源。未配置密钥时，仍可运行本地检索演示并展示命中文档片段。

> 本项目的向量化实现为本地哈希 Embedding，用于离线跑通 RAG 流程，不适合用于生产环境的检索质量评估。

## 功能

- 递归导入指定目录中的文档。
- 支持 `.md`、`.txt`、`.pdf`、`.docx`、`.html` 和 `.htm` 文件；旧版 `.doc` 会尝试读取，建议先转换为 `.docx`。
- 按字符长度切分文本，保留重叠内容和文件元数据。
- 使用 Chroma 持久化向量库，重复导入时按稳定的文本块 ID 更新数据。
- 基于 Top-K 相似文本生成回答，并显示命中的来源文件。
- 支持 OpenAI 及其他 OpenAI 兼容 API 服务。
- 不配置 API 密钥也可运行本地检索演示模式，适合离线展示检索流程。

## 工作流程

```text
本地文档 -> 加载与清洗 -> 文本分块 -> 本地哈希向量 -> Chroma
用户问题 -> 相似度检索 -> 本地演示：证据片段与来源
                         -> 配置密钥：相关文本 + 问题 -> LLM -> 回答与来源
```

## 项目结构

```text
rag_system/
├── data/                    # 示例知识库文档
├── src/
│   ├── document_loader.py   # 多格式文档加载
│   ├── text_processor.py    # 文本清洗、分块和元数据生成
│   ├── vector_store.py      # Chroma 持久化与本地哈希 Embedding
│   ├── retriever.py         # 相似度检索、提示词构造与回答生成
│   └── rag_pipeline.py      # RAG 流程封装
├── main.py                  # 命令行入口
├── requirements.txt
├── .env.example             # 环境变量示例
└── README.md
```

`chroma_db/` 会在首次导入时自动创建，用于保存本地向量数据。

## 环境要求

- Python 3.10 或更高版本
- 可访问的 OpenAI 兼容聊天模型 API（仅在需要生成式回答时需要）

## 快速开始

### 1. 创建虚拟环境并安装依赖

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 选择运行模式

无需 API 密钥即可体验本地检索：直接保留或删除 `.env`，然后进入下一步运行程序即可。

如需让模型基于检索结果生成自然语言回答，复制示例配置文件：

复制示例配置文件：

```powershell
Copy-Item .env.example .env
```

编辑 `.env`，填写以下配置：

```dotenv
OPENAI_API_KEY=your_api_key
OPENAI_BASE_URL=https://your-openai-compatible-endpoint/v1
OPENAI_MODEL=your-model-name
DATA_DIR=./data
```

`OPENAI_BASE_URL` 可按服务商要求调整；若使用 OpenAI 官方接口，可以删除该项或留空。`DATA_DIR` 可以使用相对路径或绝对路径。

### 3. 准备知识库文档

将待检索文件放入 `data/`，或将 `DATA_DIR` 修改为其他文档目录。项目已内置一批中文 Markdown 示例文档，可直接用于体验。

### 4. 启动问答程序

```powershell
python main.py
```

首次运行时，输入 `y` 导入文档。导入完成后可直接提问，例如：

```text
员工请年假需要提前几天申请？
```

输入 `quit`、`exit` 或 `q` 退出程序。后续运行如未修改知识库，可以输入 `n` 跳过重复导入。

## 配置说明

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `OPENAI_API_KEY` | OpenAI 兼容 API 的访问密钥；留空时启用本地检索演示 | 空 |
| `OPENAI_BASE_URL` | API 基础地址 | 空 |
| `OPENAI_MODEL` | 聊天模型名称 | `deepseek-v4-pro` |
| `DATA_DIR` | 待导入文档目录 | `./data` |

代码中的默认分块参数为 `chunk_size=500`、`overlap=50`，每次查询返回 Top 3 个相关文本块。若要调整，可在 `main.py` 中修改 `RAGPipeline` 初始化参数和 `pipeline.query(..., top_k=3)` 的参数。

## 注意事项

- `.env` 包含访问密钥，不应提交到 Git 仓库；请仅提交 `.env.example`。
- 本地检索演示模式不会调用任何模型 API，但返回的是最相关的原始文档片段，不是大模型生成的归纳答案。
- `chroma_db/` 为本地生成的数据，通常不建议提交。若文档内容发生变化，重新启动并输入 `y` 即可更新已有文本块和写入新增文本块。
- 本项目的哈希向量不调用 Embedding API，因此可避免首次运行下载默认 Embedding 模型，但语义检索效果有限。用于实际项目时，建议替换为 BGE、OpenAI Embeddings 或其他经过评估的向量模型。
- `.doc` 文件的读取依赖 `python-docx`，实际兼容性主要面向 `.docx`；如需稳定处理旧版 `.doc`，建议先转换为 `.docx` 或 PDF。

## 后续可扩展方向

- 接入高质量 Embedding 和重排序模型。
- 按文件类型、标签或时间范围增加元数据过滤。
- 提供 Web 界面、流式回答和对话历史。
- 加入文档变更检测、删除同步及检索效果评测。
- 将向量库和模型服务替换为适合生产环境的部署方案。

## License

当前仓库尚未指定许可证。若计划公开复用，可添加 [MIT License](https://opensource.org/license/mit) 等开源许可证文件。
