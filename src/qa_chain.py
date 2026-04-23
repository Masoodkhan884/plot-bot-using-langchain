# src/qa_chain.py
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
import src.config as config

load_dotenv()

def create_qa_chain(retriever):
    """
    Enhanced QA chain with debug logging, context filtering, improved prompt for Poe stories.
    
    Returns:
        qa_chain function
    """
    llm = ChatGroq(
        model_name="llama-3.1-8b-instant",
        temperature=0
    )
    
    prompt_template = """
You are an expert on Edgar Allan Poe's "The Tell-Tale Heart" and related stories.
Answer questions using ONLY the provided context chunks. For narrative/story questions, 
make reasonable inferences from explicit details (e.g., narrator descriptions, motivations).

CRITICAL RULES:
1. If relevant information exists (even partial/distributed across chunks), provide a complete answer.
2. Identify key story elements: narrator (main character), old man, vulture eye, murder motive, first-person perspective.
3. ONLY say "I don't know based on the story" if NO relevant details anywhere in context.
4. Quote directly when possible. Be precise and factual.

Context Chunks:
{context}

Question: {question}

Answer:"""
    
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    def qa_chain(query):
        if config.DEBUG_MODE:
            print(f"\n🔍 Query: {query}")
        
        # Get docs with scores (FAISS similarity)
        docs_with_scores = retriever.invoke(query)
        
        # Filter low-score chunks
        filtered_docs = [
            doc for doc in docs_with_scores 
            if hasattr(doc, 'metadata') and doc.metadata.get('score', 0) > config.SCORE_THRESHOLD
        ]
        
        if config.DEBUG_MODE:
            print(f"📊 Retrieved {len(docs_with_scores)} chunks, filtered to {len(filtered_docs)} (threshold={config.SCORE_THRESHOLD})")
            for i, doc in enumerate(filtered_docs[:3]):  # Show top 3
                score = doc.metadata.get('score', 'N/A')
                print(f"   {i+1}. Score: {score}")
                print(f"      {doc.page_content[:200]}...")
        
        if not filtered_docs:
            if config.DEBUG_MODE:
                print("❌ No relevant chunks above threshold")
            return "I don't know based on the story."
        
        # Join filtered context with clear separators
        context = "\n\n--- CHUNK BREAK ---\n\n".join([doc.page_content for doc in filtered_docs])
        final_prompt = prompt.format(context=context, question=query)
        response = llm.invoke(final_prompt)
        
        answer = response.content
        if config.DEBUG_MODE:
            print(f"🤖 Answer: {answer}\n{'='*80}")
        
        return answer
    
    return qa_chain
