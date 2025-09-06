


# RAG Q&A with PDF + Groq + HuggingFace embeddings + chat history
import streamlit as st
import os
from dotenv import load_dotenv
import time

# LangChain core
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# LangChain community modules
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader  # or PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS  # optional if using FAISS

# LangChain text processing
from langchain_text_splitters import RecursiveCharacterTextSplitter

# LLM integrations
from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma




# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# HuggingFace Embeddings
os.environ['HF_TOKEN'] = os.getenv("HF_TOKEN")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2")

# Streamlit UI
st.title("Conversational RAG with PDF uploads and Chat History")
st.write("Upload PDFs and chat with their content")

# Input the GROQ API key
api_key = st.text_input("Enter your GROQ API Key", type="password")

if api_key:
    llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.1-8b-instant")

    session_id = st.text_input("Session ID", value="default_session")

    # Manage chat history
    if "store" not in st.session_state:
        st.session_state.store = {}

    uploaded_files = st.file_uploader("Choose PDF files", type="pdf", accept_multiple_files=True)

    documents = []
    if uploaded_files:
        for uploaded_file in uploaded_files:
            temp_pdf = f"temp_{uploaded_file.name}"
            with open(temp_pdf, "wb") as file:
                file.write(uploaded_file.getvalue())
            loader = PyPDFLoader(temp_pdf)
            docs = loader.load()
            documents.extend(docs)

    if documents:
        # Split and embed documents
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
        splits = text_splitter.split_documents(documents)
        vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
        retriever = vectorstore.as_retriever()

        # Contextualization prompt
        contextualize_q_system_prompt = """
        Given a chat history and the latest user question
        (which may reference context in the chat history),
        formulate a standalone question without the chat history.
        Do not answer, just rephrase if needed.
        """
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        history_aware_retriever = create_history_aware_retriever(
            llm, retriever, contextualize_q_prompt
        )

        # QA prompt
        system_prompt = """
        You are an assistant for question-answering tasks.
        Use the retrieved context to answer questions.
        If you don’t know, say you don’t know.
        Keep answers concise (max 3 sentences).
        \n\n{context}
        """
        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        # Chat history manager
        def get_session_history(session: str) -> BaseChatMessageHistory:
            if session not in st.session_state.store:
                st.session_state.store[session] = ChatMessageHistory()
            return st.session_state.store[session]

        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain,
            get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer",
        )

        # User interaction
        user_input = st.text_input("Your question:")
        if user_input:
            session_history = get_session_history(session_id)
            response = conversational_rag_chain.invoke(
                {"input": user_input},
                config={"configurable": {"session_id": session_id}},
            )
            st.write("Assistant:", response["answer"])
            st.write("Chat history:", session_history.messages)

else:
    st.warning("Please enter your GROQ API key")
    
    
