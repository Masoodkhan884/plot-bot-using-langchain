# src/vector_store.py

from langchain_community.vectorstores import FAISS
import os

def create_vector_store(chunks, embeddings, path="faiss_index"):
    """
    Create and SAVE FAISS vector store
    """
    
    vector_store = FAISS.from_texts(chunks, embeddings)
    
    # 🔥 SAVE HERE
    vector_store.save_local(path)
    
    print(f"✅ Vector store created and saved at '{path}'")
    
    return vector_store


def load_vector_store(embeddings, path="faiss_index"):
    """
    Load FAISS index from disk
    """
    
    if not os.path.exists(path):
        return None
    
    print(f"📂 Loading vector store from '{path}'")
    
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)