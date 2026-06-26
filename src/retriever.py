import numpy as np
from src.vector_store import load_index
from src.embedder import embed_query

def retrieve(query : str, top_k : int = 3) -> list:
    index, chunks = load_index()
    query_vector = embed_query(query).astype('float32').reshape(1,-1)

    distances, indices = index.search(query_vector, top_k)

    results = []
    for i, idx in enumerate(indices[0]):
        results.append({
            "chunk": chunks[idx],
            "distance": float(distances[0][i]),
            "source" : chunks[idx].metadata.get("source","unknown")
        })
        
    return results

# if __name__ == '__main__':
#     while True:
#         query = input("\nEnter your query (type 'exit' to quit): ")
    
#         if query.lower() == "exit":
#             break

#         results = retrieve(query,top_k=3)

#         print("\nTop Results:\n" + "-" * 50)

#         for i,result in enumerate(results, 1):
#             print(f"Result {i}")
#             print(f"Source   : {result['source']}")
#             print(f"Distance : {result['distance']:.4f}")
#             print(f"Content  : {result['chunk'].page_content}")
#             print("-" * 50)