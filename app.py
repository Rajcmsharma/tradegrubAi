import os
import re
from bs4 import BeautifulSoup
from config import API_TOKEN
# LangChain Document & FAISS Imports
from langchain_community.document_loaders import RecursiveUrlLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# LangChain Model Imports
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace

# LangChain Chain & Prompt Imports
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage

# --- CONFIGURATION ---
# (Make sure to set your token in your environment or replace the string below)
os.environ["HUGGINGFACEHUB_API_TOKEN"] = API_TOKEN 
TARGET_URL = "https://doc.tradegrub.com/en/public/basics"
FAISS_INDEX_PATH = "faiss_db"

# --- STEP 1: INITIALIZE MODELS ---
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# 1. Define the base endpoint
base_llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    temperature=0.1,
    max_new_tokens=512
)

# 2. Wrap it in ChatHuggingFace to fix the "conversational" task error!
llm = ChatHuggingFace(llm=base_llm)


# --- STEP 2: SMART CACHING & DATABASE CREATION ---
def bs4_extractor(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()

print("Checking for cached database...")
if os.path.exists(FAISS_INDEX_PATH):
    print("Found cache! Loading FAISS database instantly...")
    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
else:
    print("No cache found. Crawling website (this might take a minute)...")
    loader = RecursiveUrlLoader(TARGET_URL, max_depth=2, extractor=bs4_extractor)
    documents = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(documents)
    
    vectorstore = FAISS.from_documents(splits, embeddings)
    vectorstore.save_local(FAISS_INDEX_PATH)
    print("Database built and saved locally!")

retriever = vectorstore.as_retriever(search_kwargs={"k": 4})


# --- STEP 3: BUILD THE HISTORY-AWARE RETRIEVER ---
# This system prompt tells the AI how to rephrase follow-up questions 
# so they make sense even if you use words like "it" or "they".
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

# The MessagesPlaceholder is where LangChain injects our past conversation
contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Create the retriever that actually uses the history
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)


# --- STEP 4: BUILD THE FINAL QA CHAIN ---
# This is the prompt the AI uses to actually answer your question based on the website data
qa_system_prompt = (
    "You are a helpful assistant. Use the following pieces of retrieved context "
    "to answer the question accurately. If you don't know the answer based on the context, "
    "say that you don't know. Don't make up information."
    "\n\n"
    "Context: {context}"
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

# Combine the history-aware retriever and the QA chain into one mega-chain
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)


# --- STEP 5: THE INTERACTIVE CHAT LOOP ---
print("\n--- Setup Complete! Type 'exit' to quit ---")

# This array will act as our memory buffer
chat_history = []

while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ["quit", "exit"]:
        break
        
    # We pass the input AND the history to the chain.
    # The [-10:] syntax ensures we ONLY pass the last 10 messages (5 user, 5 AI).
    response = rag_chain.invoke({
        "input": user_input,
        "chat_history": chat_history[-10:] 
    })
    
    print(f"\nTradeGrub Bot: {response['answer']}")
    
    # Save the interaction to the memory buffer for the next loop
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response["answer"]))