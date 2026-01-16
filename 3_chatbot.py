# ==========================================================
# 1. IMPORTS & ENVIRONMENT SETUP
# ==========================================================
import os
import streamlit as st
from dotenv import load_dotenv
 
# LangChain Core & Community imports
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
 
 
# ==========================================================
# 2. LOAD ENVIRONMENT VARIABLES
# ==========================================================
load_dotenv()
 
# ==========================================================
# 3. INITIALIZE EMBEDDINGS & VECTOR STORE
# ==========================================================
embeddings = OllamaEmbeddings(model=os.getenv("EMBEDDING_MODEL"))
 
vector_store = Chroma(
    collection_name=os.getenv("COLLECTION_NAME"),
    embedding_function=embeddings,
    persist_directory=os.getenv("DATABASE_LOCATION"),
)
 
retriever = vector_store.as_retriever(search_kwargs={"k": 2})
 
# ==========================================================
# 4. INITIALIZE CHAT MODEL
# ==========================================================
llm = ChatOllama(
    model=os.getenv("CHAT_MODEL", "llama3.1"),
    temperature=0
)
 
# ==========================================================
# 5. DEFINE PROMPT TEMPLATE
# ==========================================================
prompt = PromptTemplate.from_template("""
You are a helpful assistant. Retrieve relevant information from the vector store to answer the user's query.
 
Context:
{context}
 
Chat History:
{chat_history}
 
Question:
{input}
 
If you don't know the answer, say "I don't know".
Always include the source in the format:
<Answer>
Source: source_url
""")
 
# ==========================================================
# 6. CREATE RETRIEVAL CHAIN
# ==========================================================
combine_docs_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(retriever, combine_docs_chain)
 
# ==========================================================
# 7. STREAMLIT UI SETUP
# ==========================================================
st.set_page_config(page_title="🦜 Agentic RAG Chatbot", page_icon="🦜")
st.title("🦜 Agentic RAG Chatbot")
 
if "messages" not in st.session_state:
    st.session_state.messages = []
 
# Display chat history
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)
 
# ==========================================================
# 8. HANDLE USER INPUT
# ==========================================================
user_question = st.chat_input("Ask something...")
 
if user_question:
    # Show user message
    with st.chat_message("user"):
        st.markdown(user_question)
    st.session_state.messages.append(HumanMessage(user_question))
 
    # Get response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = retrieval_chain.invoke({"input": user_question, "chat_history": st.session_state.messages})
            answer = result.get("answer") or result.get("output", "No response.")
            st.markdown(answer)
    st.session_state.messages.append(AIMessage(answer))