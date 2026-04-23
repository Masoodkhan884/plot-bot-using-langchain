"""RAG Pipeline Configuration"""

# Text Splitting
CHUNK_SIZE = 500
CHUNK_OVERLAP = 150

# Retrieval Parameters  
RETRIEVAL_K = 5  # Final chunks to return
FETCH_K = 20     # Chunks to consider for MMR
USE_MMR = True
SCORE_THRESHOLD = 0.7  # Min similarity score for chunks

# Other
DEBUG_MODE = True  # Toggle debug logging

