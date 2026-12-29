import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(documents_path: Path, persist_directory: Path) -> Chroma:
    embeddings = get_embeddings()
    documents = []
    with documents_path.open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            documents.append(Document(
                page_content=row["text"],
                metadata={
                    "id": row["id"],
                    "source": row["source"],
                    "dataset": row["dataset"],
                    "license": row["license"],
                },
            ))

    persist_directory.mkdir(parents=True, exist_ok=True)
    vector_store = Chroma(
        collection_name="medical_docs",
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )
    vector_store.delete_collection()
    vector_store = Chroma(
        collection_name="medical_docs",
        embedding_function=embeddings,
        persist_directory=str(persist_directory),
    )

    batch_size = 64
    for start in range(0, len(documents), batch_size):
        vector_store.add_documents(documents[start:start + batch_size])
        if start % (batch_size * 20) == 0:
            print(f"Indexados: {min(start + batch_size, len(documents))}/{len(documents)}")

    return vector_store


def load_vector_store(persist_directory: Path) -> Chroma:
    return Chroma(
        collection_name="medical_docs",
        embedding_function=get_embeddings(),
        persist_directory=str(persist_directory),
    )
