import os
from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from langchain_text_splitters.character import CharacterTextSplitter
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import create_retrieval_chain
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# PDF processing
import PyPDF2
from io import BytesIO
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
groq_api_key = os.environ.get("GROQ_API_KEY")
if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in environment variables")

app = FastAPI()

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve index.html at root
@app.get("/")
def serve_index():
    return FileResponse("index.html")

# Initialize embeddings once
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectors = None  # Global variable to store vector store

def extract_text_from_pdf(file_content):
    pdf_file = BytesIO(file_content)
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip()

def extract_text_from_file(file_content, filename):
    ext = filename.lower().split('.')[-1]
    if ext == 'pdf':
        return extract_text_from_pdf(file_content)
    try:
        return file_content.decode("utf-8")
    except:
        return file_content.decode("latin-1")

def encode_documents(docs):
    global vectors
    splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(docs)
    vectors = Chroma.from_texts(chunks, embeddings)
    return vectors

def get_answer_from_query(query):
    global vectors
    if vectors is None:
        raise ValueError("No documents have been uploaded/encoded yet.")

    llm = ChatGroq(groq_api_key=groq_api_key, model_name="llama-3.1-8b-instant")
    prompt = ChatPromptTemplate.from_template(
        """
        Answer the questions based on the provided context only.
        <context>
        {context}
        </context>
        Question: {input}
        """
    )
    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever = vectors.as_retriever()
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    response = retrieval_chain.invoke({"input": query})
    return response['answer']

@app.post("/ask")
async def ask_question(file: UploadFile = File(...), question: str = Form(...)):
    if not question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    file_content = await file.read()
    try:
        content = extract_text_from_file(file_content, file.filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}")

    if not content.strip():
        raise HTTPException(status_code=400, detail="No text could be extracted from the file")

    encode_documents(content)
    try:
        answer = get_answer_from_query(question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")

    return JSONResponse(content={
        "answer": answer,
        "success": True,
        "content_length": len(content)
    })
