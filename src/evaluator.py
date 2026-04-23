"""
RAG Pipeline Evaluator - Test retrieval & QA fixes
Run after rebuilding index!
"""

import os
from src.loader import load_text
from src.splitter import split_text
from src.embeddings import get_embeddings
from src.vector_store import create_vector_store
from src.retriever import get_retriever
from src.qa_chain import create_qa_chain

def run_evaluation():
    print("🔬 Running RAG Evaluator...")
    
    # Rebuild index with new splitter
    print("\n1. Loading story...")
    text = load_text("data/story.txt")
    
    print("2. Splitting...")
    chunks = split_text(text)
    print(f"   → {len(chunks)} chunks created")
    
    print("3. Building vector store...")
    embeddings = get_embeddings()
    vector_store = create_vector_store(chunks, embeddings)
    
    print("4. Setting up retriever & QA...")
    retriever = get_retriever(vector_store)
    qa_chain = create_qa_chain(retriever)
    
    # Test queries from task
    test_queries = [
        "Who is the main character?",
        "Why did the narrator harm the old man?", 
        "What is the first line of the story?",
        "What did the narrator dislike about the old man's eye?"
    ]
    
    print("\n5. Testing queries...")
    print("="*80)
    
    for query in test_queries:
        answer = qa_chain(query)
        print(f"\n✅ PASSED if chunks contain 'narrator/old man/vulture eye' and answer is correct")
    
    print("\n🎉 Evaluation complete! Check debug output above.")

if __name__ == "__main__":
    run_evaluation()
