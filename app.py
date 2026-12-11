# DONT FORGET TO RUN "playwright install chromium" COMMAND AFTER INSTALLING REQUIREMENTS

import os
from collections import deque
from urllib.parse import urljoin, urlparse

import markdownify
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright

# LangChain Document & FAISS Imports
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_community.vectorstores import FAISS

# LangChain Model Imports
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

# LangChain Chain & Prompt Imports
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage

from config import API_TOKEN  # Your Groq API key

# --- CONFIGURATION ---
BASE_DOMAIN = "https://doc.tradegrub.com"
START_URL = "https://doc.tradegrub.com/en/home"
FAISS_INDEX_PATH = "faiss_index"
MAX_DEPTH = 3
MAX_PAGES = 100  # Safety cap so the first crawl doesn't run indefinitely

SKIP_EXTENSIONS = (
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico",
    ".pdf", ".zip", ".tar", ".gz", ".mp4", ".mp3", ".css", ".js",
)

# --- STEP 1: INITIALIZE MODELS ---
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

llm = ChatOpenAI(
    base_url="https://api.groq.com/openai/v1",
    api_key=API_TOKEN,
    model="openai/gpt-oss-20b",  # or "openai/gpt-oss-120b" / "qwen/qwen3.8-27b"
    temperature=0.1,
    max_tokens=512,
)


# --- STEP 2: SMART CACHING, CRAWLING & SEMANTIC CHUNKING ---
def normalize_url(url: str) -> str:
    """Remove fragments and trailing slashes to avoid crawling duplicate URLs."""
    parsed = urlparse(url)
    clean = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    return clean.rstrip("/")


def is_valid_doc_url(url: str) -> bool:
    """Allow only HTML documentation pages under BASE_DOMAIN."""
    if not url.startswith(BASE_DOMAIN):
        return False
    lower = url.lower()
    if any(lower.endswith(ext) for ext in SKIP_EXTENSIONS):
        return False
    return True


def scrape_spa_recursively(start_url: str, max_depth: int = 3, max_pages: int = 100):
    visited = set()
    all_splits = []

    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
    )

    queue = deque([(normalize_url(start_url), 1)])

    with sync_playwright() as p:
        # Set headless=False temporarily if you want to visually inspect what loads
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        )
        page = context.new_page()

        try:
            while queue and len(visited) < max_pages:
                url, depth = queue.popleft()

                if depth > max_depth or url in visited or not is_valid_doc_url(url):
                    continue

                visited.add(url)
                print(f"Crawling [{len(visited)}/{max_pages}] (Depth {depth}): {url}")

                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=30000)

                    # Wait for SPA content to render instead of waiting for networkidle
                    try:
                        page.wait_for_selector("main, article, h1, h2, p", timeout=10000)
                    except Exception:
                        page.wait_for_timeout(2000)

                    html = page.content()
                    soup = BeautifulSoup(html, "html.parser")

                    # 1. Collect links BEFORE stripping nav/header so sidebar links are found
                    if depth < max_depth:
                        for a in soup.find_all("a", href=True):
                            raw_href = a["href"].strip()
                            if raw_href.startswith(("mailto:", "tel:", "javascript:")):
                                continue
                            next_url = normalize_url(urljoin(url, raw_href))
                            if next_url not in visited and is_valid_doc_url(next_url):
                                queue.append((next_url, depth + 1))

                    # 2. Clean HTML noise
                    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
                        tag.extract()

                    # 3. Convert cleaned HTML to Markdown
                    markdown_text = markdownify.markdownify(
                        str(soup), heading_style="ATX"
                    ).strip()

                    if not markdown_text:
                        print(f"  -> Skipping empty page: {url}")
                        continue

                    # 4. Semantic split by Markdown headers (fallback if no headers exist)
                    md_header_splits = markdown_splitter.split_text(markdown_text)
                    if not md_header_splits:
                        md_header_splits = [Document(page_content=markdown_text, metadata={})]

                    # 5. Attach source URL metadata and apply safety-net chunking
                    for split in md_header_splits:
                        split.metadata["source"] = url

                    final_splits = [
                        doc
                        for doc in text_splitter.split_documents(md_header_splits)
                        if doc.page_content.strip()
                    ]
                    all_splits.extend(final_splits)
                    print(f"  -> Extracted {len(final_splits)} chunks")

                except Exception as e:
                    print(f"  -> Failed to crawl {url}: {e}")
        finally:
            page.close()
            browser.close()

    return all_splits


print("Checking for cached database...")
index_file = os.path.join(FAISS_INDEX_PATH, "index.faiss")

if os.path.exists(index_file):
    print("Found cache! Loading FAISS database instantly...")
    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
else:
    print("No valid cache found. Crawling SPA website (this may take a minute)...")
    documents = scrape_spa_recursively(START_URL, max_depth=MAX_DEPTH, max_pages=MAX_PAGES)

    if not documents:
        raise RuntimeError(
            "No documents were scraped (0 chunks). Verify that "
            f"{START_URL} opens in a browser, or set headless=False to inspect why it failed."
        )

    print(f"Building FAISS database from {len(documents)} semantic chunks...")
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local(FAISS_INDEX_PATH)
    print("Database built and saved locally!")

# Maximal Marginal Relevance (MMR) retrieval for diverse context
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20},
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
    "to answer the question accurately. If you do not know the answer based on the context, "
    "say that you do not know. When a Source URL or link is provided in the context, "
    "include it in your answer. Do not add or assume any information not available in the text."
    "\n\n"
    "Context:\n{context}"
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Ensure FAISS document metadata ("source") is explicitly included in the prompt text
document_prompt = PromptTemplate.from_template(
    "Source URL: {source}\n{page_content}"
)

question_answer_chain = create_stuff_documents_chain(
    llm,
    qa_prompt,
    document_prompt=document_prompt,
)

rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)


# --- STEP 5: THE INTERACTIVE CHAT LOOP ---
print("\n--- Setup Complete! Type 'exit' to quit ---")

chat_history = []

while True:
    user_input = input("\nYou: ").strip()
    if not user_input:
        continue
    if user_input.lower() in ["quit", "exit"]:
        break

    try:
        response = rag_chain.invoke({
            "input": user_input,
            "chat_history": chat_history[-10:],
        })
        answer = response["answer"]
        print(f"TradeGrub Bot: {answer}")

        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=answer))
    except Exception as e:
        print(f"Error generating response: {e}")