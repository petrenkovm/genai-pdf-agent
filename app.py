import streamlit as st
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv

load_dotenv()  # Загружаем .env с OPENAI_API_KEY

st.title("📘 GenAI PDF QA Бот")

uploaded_file = st.file_uploader("Загрузите PDF", type="pdf")
question = st.text_input("Введите вопрос к документу")

if uploaded_file and question:
    # Сохраняем загруженный файл во временный файл
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Загружаем PDF
    loader = PyPDFLoader("temp.pdf")
    docs = loader.load()
    st.write(f"Страниц в PDF: {len(docs)}")

    # Показ первых 3 страниц (по 500 символов) для проверки
    for i, doc in enumerate(docs[:3]):
        st.write(f"--- Страница {i+1} ---")
        st.write(doc.page_content[:500])

    # Разбиваем на чанки
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    st.write(f"Количество чанков: {len(chunks)}")

    if len(chunks) == 0:
        st.error("Нет текста для индексации. Проверьте содержимое PDF.")
        st.stop()

    # Показ первых 3 чанков для проверки
    for i, chunk in enumerate(chunks[:3]):
        st.write(f"--- Чанк {i+1} ---")
        st.write(chunk.page_content[:300])

    # Создаем эмбеддинги и векторную базу
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # Создаем цепочку QA
    qa = RetrievalQA.from_chain_type(
        llm=OpenAI(temperature=0),
        retriever=vectorstore.as_retriever()
    )

    # Получаем и выводим ответ
    response = qa.run(question)
    st.write("🤖 Ответ:", response)
