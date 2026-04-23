# src/retriever.py
def get_retriever(vector_store):
    """
    Create original similarity retriever from FAISS vector store (k=10).
    
    Args:
        vector_store: FAISS object
        
    Returns:
        retriever object
    """
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 10
        }
    )

    return retriever
