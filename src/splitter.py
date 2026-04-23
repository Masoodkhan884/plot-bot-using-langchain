# src/splitter.py
from langchain_text_splitters import RecursiveCharacterTextSplitter
import src.config as config  # Central config

def split_text(text: str):
    """
    Split text into chunks optimized for RAG retrieval.
    
    Uses config params: CHUNK_SIZE=500, CHUNK_OVERLAP=150
    Sentence/paragraph-aware splitting.
    
    Args:
        text (str): Full document text
        
    Returns:
        list: List of text chunks
    """
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )
    
    chunks = splitter.split_text(text)
    
    return chunks
