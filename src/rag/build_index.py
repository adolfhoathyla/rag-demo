from pathlib import Path

from src.rag.vector_store import build_vector_store


if __name__ == "__main__":
    documents_path = Path("data/processed/rag_documents.jsonl")
    persist_directory = Path("chroma_db")
    vector_store = build_vector_store(documents_path, persist_directory)
    print(f"Documentos indexados: {vector_store._collection.count()}")
