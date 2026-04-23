# src/retriever.py
import src.config as config

def get_retriever(vector_store):
    """
    Create MMR retriever from FAISS vector store
    
    Args:
        vector_store: FAISS object
        
    Returns:
        retriever object with MMR (k=5, fetch_k=20)
    """
    search_type = "mmr" if config.USE_MMR else None
    
    retriever = vector_store.as_retriever(
        search_type=search_type,
        search_kwargs={
            "k": config.RETRIEVAL_K,
            "fetch_k": config.FETCH_K
        }
    )

    return retriever
