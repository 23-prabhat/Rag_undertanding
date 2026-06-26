import faiss
import numpy as np
import pickle
from pathlib import Path

INDEX_PATH = "storage/faiss_index/index.faiss"
CHUNKS_PATH = "storage/faiss_index/chunks.pkl"


def build_index(embeddings: np.ndarray, chunks: list):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings.astype('float32'))

    Path("storage/faiss_index").mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, INDEX_PATH)

    with open(CHUNKS_PATH, 'wb') as f:
        pickle.dump(chunks, f)

    print(f"Index built with {index.ntotal} vectors")


def load_index():
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, 'rb') as f:
        chunks = pickle.load(f)
    return index, chunks


def get_indexed_filenames() -> set:
    index_path = Path(INDEX_PATH)
    chunks_path = Path(CHUNKS_PATH)
    if not index_path.exists() or not chunks_path.exists():
        return set()
    with open(CHUNKS_PATH, 'rb') as f:
        chunks = pickle.load(f)
    return {Path(c.metadata.get("source", "")).name for c in chunks}


def add_to_index(new_embeddings: np.ndarray, new_chunks: list):
    index = faiss.read_index(INDEX_PATH)
    with open(CHUNKS_PATH, 'rb') as f:
        existing_chunks = pickle.load(f)

    index.add(new_embeddings.astype('float32'))
    existing_chunks.extend(new_chunks)

    faiss.write_index(index, INDEX_PATH)
    with open(CHUNKS_PATH, 'wb') as f:
        pickle.dump(existing_chunks, f)

    print(f"Appended {len(new_chunks)} chunks. Index now has {index.ntotal} vectors")