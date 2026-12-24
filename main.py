import csv
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import nbformat

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore

DELIMITER_LENGTH = 50
DELIMITER_LINE = f"\n\n{'=' * DELIMITER_LENGTH}\n\n"
PROMPT_TEMPLATE = (ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using only the context below. "
     "If the context doesn't contain the answer, say exactly: "
     "\"I don't know based on the provided context.\""),

    ("human", "Context:\n{context}\n\nQuestion: {query}")
]))

@dataclass
class ContextResult:
    content: str
    metadata: dict
    score: float = None

    @classmethod
    def from_chunk(cls, chunk):
        return ContextResult(chunk.page_content, chunk.metadata)

    @classmethod
    def from_result(cls, result):
        return ContextResult(result[0].page_content, result[0].metadata, result[1])

    def to_string(self):
        return (f"Metadata: {self.metadata}\n\n"
                f"{f"Distance: {self.score}\n\n" if self.score is not None else ''}"
                f"Content: {self.content}")

    def to_markdown_format(self):
        return (f"Metadata: {self.metadata}\n\n"
                f"{f"Distance: {self.score}\n\n" if self.score is not None else '' }"
                f"<details>\n<summary>Content</summary>\n\n{self.content}\n\n</details>")

@dataclass
class LLMResponse:
    query: str
    response: str
    context: list[ContextResult]

    def to_string(self):
        return (f"==Query==: {self.query}\n\n"
                f"==Response==: {self.response}\n\n"
                f"==Context==:\n\n "
                f"{DELIMITER_LINE.join([c.to_string() for c in self.context])}")

    def to_markdown_format(self):
        md_line = "\n\n---\n\n"

        return (f"#### Query: {self.query}\n\n"
                f"#### Response: {self.response}\n\n"
                f"<details><summary><h4>Context</h4></summary>\n\n"
                f"{md_line.join([c.to_markdown_format() for c in self.context])}\n\n</details>")

@dataclass
class RAGPipeline:
    embedding: Embeddings
    llm_model: BaseChatModel
    prompt_template: ChatPromptTemplate = field(default_factory=lambda: PROMPT_TEMPLATE)
    vector_store: VectorStore = None

    def load_documents(self, path, glob_pattern="*.md"):
        dir_path = Path(path)
        if not dir_path.exists():
            raise FileNotFoundError(f"Directory not found: '{path}'")
        if not dir_path.is_dir():
            raise ValueError(f"Expected directory, got file: '{path}'")

        documents = []
        for file_path in sorted(dir_path.glob(glob_pattern)):
            if file_path.is_file():
                documents.append(
                    Document(
                        page_content=file_path.read_text(encoding="utf-8"),
                        metadata={"source": str(file_path)},
                    )
                )
        return documents

    def make_chunks(self, documents, text_splitter=None, splitting_method=None):
        splitter = text_splitter or splitting_method
        if splitter is None:
            raise ValueError("Pass text_splitter or splitting_method.")

        if hasattr(splitter, "split_documents"):
            return splitter.split_documents(documents)

        split_fn = splitter.split_text if hasattr(splitter, "split_text") else splitter
        chunks = []
        for doc in documents:
            for chunk in split_fn(doc.page_content):
                if isinstance(chunk, Document):
                    chunk.metadata = {**doc.metadata, **chunk.metadata}
                    chunks.append(chunk)
                else:
                    chunks.append(Document(page_content=str(chunk), metadata=dict(doc.metadata)))
        return chunks

    def persist_to_store(self, store_path, collection_name, chunks, recreate=False):
        if recreate and os.path.exists(store_path):
            shutil.rmtree(store_path)

        self.vector_store = Chroma.from_documents(
            collection_name=collection_name,
            embedding=self.embedding,
            documents=chunks,
            persist_directory=store_path
        )
        print(f"Successfully persisted {len(chunks)} to vector store at path: {store_path}.")

    def load_store_from(self, store_path, collection_name=None):
        if os.path.exists(store_path):
            self.vector_store = Chroma(
                persist_directory=store_path,
                embedding_function=self.embedding,
                collection_name=collection_name
            )
            print(f"Successfully loaded vector store at path: {store_path}.")
        else:
            print(f"No vector store is found at path: {store_path}")

    def ask_llm(self, query, top_k=3):
        if self.vector_store is None:
            raise ValueError("Vector store is not initialized. Call persist_to_db() first.")

        results = self.vector_store.similarity_search_with_score(query, k=top_k)

        context = [ContextResult.from_result(result) for result in results]

        context_text = DELIMITER_LINE.join([c.to_string() for c in context])

        chain = self.prompt_template | self.llm_model

        response = chain.invoke({
            "context": context_text,
            "query": query
        })
        return LLMResponse(query, self._extract_response_text(response.content), context)

    def _extract_response_text(self, content):
        if isinstance(content, str):
            return content
        return "".join(
            block["text"] for block in content if isinstance(block, dict) and block.get("type") == "text"
        )

#region interface & formatting methods
def load_questions(csv_path):
    with open(csv_path, encoding="utf-8", newline="") as f:
        return [row["question"] for row in csv.DictReader(f)]


def run_questions(rag, questions, top_k=3, delay_sec=2.0):
    responses = []
    total = len(questions)
    for i, query in enumerate(questions, 1):
        print(f"[{i}/{total}] {query}")
        responses.append(rag.ask_llm(query, top_k=top_k))
        if delay_sec and i < total:
            time.sleep(delay_sec)
    return responses


def append_markdown_cells(results, notebook_path, replace=True):
    if not isinstance(results, (list, tuple)):
        results = [results]

    nb = nbformat.read(notebook_path, as_version=4)

    if replace:
        nb.cells = [c for c in nb.cells if not c.metadata.get("generated_markdown")]

    existing_sources = {
        c.source for c in nb.cells
        if c.cell_type == "markdown" and c.metadata.get("generated_markdown")
    }

    for item in results:
        md_text = item.to_markdown_format() if hasattr(item, "to_markdown_format") else str(item)
        if md_text in existing_sources:
            continue
        cell = nbformat.v4.new_markdown_cell(md_text)
        cell.metadata["generated_markdown"] = True
        nb.cells.append(cell)
        existing_sources.add(md_text)

    nbformat.write(nb, notebook_path)
#endregion