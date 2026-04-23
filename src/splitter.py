from langchain_text_splitters import RecursiveCharacterTextSplitter

# src/splitter.py
def split_text(text: str):
    """
    Split text into chunks (original: chunk_size=1200).
    Sentence/paragraph-aware splitting.
    
    Args:
        text (str): Full document text
        
    Returns:
        list: List of text chunks
    """
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len
    )
    
    chunks = splitter.split_text(text)
    
    return chunks
