import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import VectorStore

DELIMITER_LENGTH = 50
PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using only the context below. "
     "If the context doesn't contain the answer, say exactly: "
     "\"I don't know based on the provided context.\""),

    ("human", "Context:\n{context}\n\nQuestion: {query}")
])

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
        return (f"Metadata: {self.metadata}\n\n "
                f"{f"Distance: {self.score}\n\n" if self.score is not None else ''}"
                f"Content: {self.content}")

@dataclass
class LLMResponse:
    query: str
    response: str
    context: str

    def to_string(self):
        return (f"Query: {self.query}\n\n "
                f"Response: {self.response}\n\n "
                f"Context: {self.context}")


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

    def make_chunks(self, documents, text_splitter):
        return text_splitter.split_documents(documents)

    def persist_to_db(self, store_path, collection_name, chunks, recreate=False):
        if recreate and os.path.exists(store_path):
            shutil.rmtree(store_path)

        self.vector_store = Chroma.from_documents(
            collection_name=collection_name,
            embedding=self.embedding,
            documents=chunks,
            persist_directory=store_path
        )
        print(f"Successfully persisted {len(chunks)} to vector database at path: {store_path}.")

    def ask_llm(self, query, top_k=3):
        if self.vector_store is None:
            raise ValueError("Vector store is not initialized. Call persist_to_db() first.")

        results = self.vector_store.similarity_search_with_score(query, k=top_k)

        context = f'\n{"=" * DELIMITER_LENGTH}\n'.join([ContextResult.from_result(result).to_string() for result in results])

        chain = self.prompt_template | self.llm_model

        response = chain.invoke({
            "context": context,
            "query": query
        })
        return LLMResponse(query, self._extract_response_text(response.content), context)

    def _extract_response_text(self, content):
        if isinstance(content, str):
            return content
        return "".join(
            block["text"] for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
