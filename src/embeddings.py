# src/embeddings.py

from langchain_huggingface import HuggingFaceEmbeddings

def get_embeddings():
    """
    Load embedding model
    
    Returns:
        embeddings object
    """
    
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    
    return embeddings