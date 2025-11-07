from fastapi import APIRouter, UploadFile, File, Form
from app.core.agent import run_agent_conversation
from app.core.tools import rag_tool_fn, summarizer_tool_fn, extractor_tool_fn
from pathlib import Path
from tempfile import NamedTemporaryFile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import shutil,os
from app.core.llm import get_vectorstore,llm,get_qdrant_client
from pydantic import BaseModel
from qdrant_client import QdrantClient

router=APIRouter()

class ChatRequest(BaseModel):
    question: str

COLLECTION_NAME="documind"

def clear_qdrant():
    client = get_qdrant_client()
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    
@router.get("/ping")
def ping():
    return {"status": "ok", "message": "API running fine!"}

@router.post("/process")
async def process_document(file:UploadFile=File(...),question:str=Form(...)):
    try:
        clear_qdrant()
        with NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            shutil.copyfileobj(file.file, tmp)
            temp_path = Path(tmp.name)
        loader = PyPDFLoader(str(temp_path))
        pages = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=300
        )
        chunks = splitter.split_documents(pages)
        embedding_model=OpenAIEmbeddings(model="text-embedding-3-small")
        for i, chunk in enumerate(chunks):
            chunk.metadata["page_number"] = i + 1
        store=get_vectorstore()
        store.add_documents(chunks)

        # retriever = store.as_retriever(search_kwargs={"k": 4})
        # docs = retriever.invoke(question)
        # context = "\n\n".join([d.page_content for d in docs])
        answer = run_agent_conversation(question)
        os.remove(temp_path)
        return {"answer":answer}


    except Exception as e:
        return {"error":str(e)}
    
@router.post("/chat")
async def chat_with_doc(request:ChatRequest):
    """
    Chat endpoint for asking questions about the uploaded document.
    Retrieves relevant chunks from Qdrant and generates a response using the LLM.
    """
    try:
        answer = run_agent_conversation(request.question)
        return {"answer": answer}
    except Exception as e:
        return {"error": str(e)}

