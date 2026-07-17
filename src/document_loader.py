"""文档加载模块。"""
import os
from typing import Dict, List

import PyPDF2
from bs4 import BeautifulSoup
from docx import Document


class DocumentLoader:
    """加载 Markdown、TXT、PDF、Word、HTML 等文档。"""

    @staticmethod
    def load_file(file_path: str) -> Dict:
        """加载单个文件，返回正文和元数据。"""
        ext = os.path.splitext(file_path)[1].lower()

        if ext in [".txt", ".md"]:
            text = DocumentLoader._load_text(file_path)
        elif ext == ".pdf":
            text = DocumentLoader._load_pdf(file_path)
        elif ext in [".doc", ".docx"]:
            text = DocumentLoader._load_word(file_path)
        elif ext in [".html", ".htm"]:
            text = DocumentLoader._load_html(file_path)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")

        return {
            "text": text,
            "metadata": {
                "source": file_path,
                "filename": os.path.basename(file_path),
                "extension": ext,
            },
        }

    @staticmethod
    def load_directory(dir_path: str) -> List[Dict]:
        """加载目录下支持的全部文档。"""
        documents = []

        for root, _, files in os.walk(dir_path):
            for file in files:
                file_path = os.path.join(root, file)
                try:
                    doc = DocumentLoader.load_file(file_path)
                    documents.append(doc)
                    print(f"已加载: {file}")
                except Exception as exc:
                    print(f"跳过: {file} ({exc})")

        return documents

    @staticmethod
    def _load_text(file_path: str) -> str:
        with open(file_path, "r", encoding="utf-8") as file:
            return file.read()

    @staticmethod
    def _load_pdf(file_path: str) -> str:
        text = ""
        with open(file_path, "rb") as file:
            reader = PyPDF2.PdfReader(file)
            for page in reader.pages:
                page_text = page.extract_text() or ""
                text += page_text + "\n"
        return text

    @staticmethod
    def _load_word(file_path: str) -> str:
        doc = Document(file_path)
        return "\n".join(para.text for para in doc.paragraphs)

    @staticmethod
    def _load_html(file_path: str) -> str:
        with open(file_path, "r", encoding="utf-8") as file:
            soup = BeautifulSoup(file.read(), "html.parser")
            for tag in soup(["script", "style"]):
                tag.decompose()
            return soup.get_text()
