# src/loader.py

import os

def load_text(file_path: str) -> str:
    """
    Load text from a .txt file
    
    Args:
        file_path (str): Path to the text file
        
    Returns:
        str: Full text content
    """
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()
    
    return text