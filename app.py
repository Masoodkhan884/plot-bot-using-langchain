# app.py

from src.loader import load_text
from src.splitter import split_text
from src.embeddings import get_embeddings
from src.vector_store import create_vector_store, load_vector_store
from src.retriever import get_retriever
from src.qa_chain import create_qa_chain


def main():
    # 🔹 Step 1: Load text
    print("📥 Loading story...")
    text = load_text("data/story.txt")

    # 🔹 Step 2: Split into chunks
    print("✂️ Splitting text into chunks...")
    chunks = split_text(text)
    print(f"✅ Total chunks: {len(chunks)}")

    # 🔹 Step 3: Load embeddings
    print("🔢 Loading embeddings model...")
    embeddings = get_embeddings()

    # 🔹 Step 4: Load or create vector store
    vector_store = load_vector_store(embeddings)

    if vector_store is None:
        print("❌ No index found. Creating new vector store...")
        vector_store = create_vector_store(chunks, embeddings)
    else:
        print("✅ Loaded existing vector store")

    # 🔹 Step 5: Create retriever
    retriever = get_retriever(vector_store)

    # 🔹 Step 6: Create QA system
    qa_chain = create_qa_chain(retriever)

    # 🔹 Step 7: Chat loop
    print("\n📚 Plot Bot is ready! Type 'exit' to quit.\n")

    while True:
        query = input("Ask: ")

        if query.lower() == "exit":
            print("👋 Exiting Plot Bot. Goodbye!")
            break

        try:
            answer = qa_chain(query)
            print("\nAnswer:", answer, "\n")

        except Exception as e:
            print("\n⚠️ Error:", str(e), "\n")


if __name__ == "__main__":
    main()