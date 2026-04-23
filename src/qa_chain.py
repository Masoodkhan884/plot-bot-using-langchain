# src/qa_chain.py

from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv



def create_qa_chain(retriever):
    """
    Create a QA function using retrieved context + Groq LLM
    """

    # 🔹 Initialize LLM (update model if needed)
    load_dotenv()
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found. Get your free key at https://console.groq.com/keys and add it to the .env file.")
    llm = ChatGroq(
        temperature=0,
        model_name="llama-3.3-70b-versatile",
        groq_api_key=api_key,
    )

    def qa_chain(query):
        """
        Custom QA pipeline
        """

        # 🔹 Step 1: Retrieve relevant documents
        docs = retriever.invoke(query)

        # 🔹 Step 2: Build context (limit to top 5 chunks)
        context = "\n\n".join([doc.page_content for doc in docs[:5]])

        # 🔥 Step 3: Safety check (prevent hallucination)
        if len(context.strip()) < 50:
            return "I don't know based on the story."

        # 🔥 Step 4: Strict prompt (VERY IMPORTANT)
        prompt = f"""
You are a strict AI assistant.

Answer ONLY using the provided context.

Rules:
1. If the answer is not clearly present in the context → say:
   "I don't know based on the story."
2. Do NOT use outside knowledge.
3. Do NOT guess.
4. Do NOT mix multiple stories.
5. Keep answers short and factual.

Context:
{context}

Question:
{query}

Answer:
"""

        # 🔹 Step 5: Get response from LLM
        response = llm.invoke(prompt)

        return response.content.strip()

    return qa_chain