from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer('all-MiniLM-L6-v2')

def embed_chunks(chunks : list) -> np.ndarray:
    texts = [chunk.page_content for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True)
    print(f"Created {len(embeddings)} embeddings of dimension {embeddings.shape[1]}")
    return embeddings

def embed_query(query: str) -> np.ndarray:
    return model.encode([query])[0]

# if __name__ == "__main__":
#     from loader import load_all_document
#     from chunker import chunk_documnets
#     docs = load_all_document("data/raw")
#     chunks = chunk_documnets(docs)
#     embedding = embed_chunks(chunks)
#     print(f"Embedding shape: {embedding.shape}")
#     print(embedding[0][:10])