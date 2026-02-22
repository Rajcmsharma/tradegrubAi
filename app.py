# DONT FORGET TO RUN "playwright install" COMMAND AFTER INSTALLING REQUIREMENTS

import os
import re
import markdownify
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from playwright.sync_api import sync_playwright

# LangChain Document & FAISS Imports
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# LangChain Model Imports 
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace

# LangChain Chain & Prompt Imports
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage
from config import API_TOKEN
# --- CONFIGURATION ---
# (Make sure to set your token in your environment or replace the string below)
os.environ["HUGGINGFACEHUB_API_TOKEN"] = API_TOKEN
BASE_DOMAIN = "https://doc.tradegrub.com"
START_URL = "https://doc.tradegrub.com/en/home"
FAISS_INDEX_PATH = "faiss_index"


# --- STEP 1: INITIALIZE MODELS ---
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Define the base endpoint and wrap it in ChatHuggingFace
base_llm = HuggingFaceEndpoint(
    repo_id="mistralai/Mistral-7B-Instruct-v0.2",
    temperature=0.1,
    max_new_tokens=512
)
llm = ChatHuggingFace(llm=base_llm)


# --- STEP 2: SMART CACHING, CRAWLING & SEMANTIC CHUNKING ---
print("Checking for cached database...")
if os.path.exists(FAISS_INDEX_PATH):
    print("Found cache! Loading FAISS database instantly...")
    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH, 
        embeddings, 
        allow_dangerous_deserialization=True
    )
else:
    print("No cache found. Crawling SPA website (this will take a minute)...")
    
    def scrape_spa_recursively(base_url, max_depth=3):
        visited = set()
        all_splits = []

        # Setup Semantic Splitters
        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        
        markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
        # Safety net splitter for massive sections
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context()

            def crawl(url, depth):
                # DOMAIN TRAPPER: Ignore if it leaves the TradeGrub docs
                if depth > max_depth or url in visited or not url.startswith(BASE_DOMAIN):
                    return
                
                visited.add(url)
                print(f"Crawling (Depth {depth}): {url}")
                
                page = context.new_page()
                try:
                    page.goto(url, wait_until="networkidle", timeout=15000)
                    html = page.content()
                    
                    # 1. Clean the HTML noise
                    soup = BeautifulSoup(html, "html.parser")
                    for tag in soup(["script", "style", "nav", "footer", "header"]):
                        tag.extract()
                    
                    # 2. Convert to Markdown (URLs are natively preserved here as [text](url)!)
                    cleaned_html = str(soup)
                    markdown_text = markdownify.markdownify(cleaned_html, heading_style="ATX")
                    
                    # 3. Semantic Split by Headers
                    md_header_splits = markdown_splitter.split_text(markdown_text)
                    
                    # 4. Attach URL Metadata
                    for split in md_header_splits:
                        split.metadata["source"] = url
                    
                    # 5. Apply the safety net split and save
                    final_splits = text_splitter.split_documents(md_header_splits)
                    all_splits.extend(final_splits)
                    
                    # Grab links for the next generation
                    if depth < max_depth:
                        for a in soup.find_all('a', href=True):
                            next_url = urljoin(url, a['href']).split('#')[0]
                            crawl(next_url, depth + 1)
                            
                except Exception as e:
                    print(f"  -> Failed to crawl {url}: {e}")
                finally:
                    page.close()

            crawl(START_URL, 1)
            browser.close()
            
        return all_splits

    documents = scrape_spa_recursively(START_URL, max_depth=3)
    
    print(f"Building FAISS database from {len(documents)} semantic chunks...")
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(FAISS_INDEX_PATH)
    print("Database built and saved locally!")

# UPGRADE: Maximal Marginal Relevance (MMR) retrieval for maximum, diverse info!

retriever = vectorstore.as_retriever(
    search_type="mmr", 
    search_kwargs={"k": 5, "fetch_k": 20}
)


# --- STEP 3: BUILD THE HISTORY-AWARE RETRIEVER ---
contextualize_q_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)


# --- STEP 4: BUILD THE FINAL QA CHAIN ---
qa_system_prompt = (
    "You are a helpful assistant. Use the following pieces of retrieved context "
    "to answer the question accurately. If you don't know the answer based on the context, "
    "say that you don't know. Don't make up information. If a URL is provided in the text, "
    "include it in your answer."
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
    
    # DEBUGGING BLOCK
    print("\n[--- DEBUG: WHAT THE AI IS READING ---]")
    for i, doc in enumerate(response["context"]):
        source_url = doc.metadata.get('source', 'Unknown')
        print(f"\n📄 Chunk {i+1} (Source: {source_url})")
        # You will now see your Markdown Headers in the metadata!
        print(f"Metadata: {doc.metadata}") 
        snippet = doc.page_content[:300].replace('\n', ' ')
        print(f"Text: {snippet}...")
    print("\n[-------------------------------------]\n")

    print(f"TradeGrub Bot: {response['answer']}")
    
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=response["answer"]))