import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from qdrant_client import QdrantClient
from langchain_community.vectorstores import Qdrant
from qdrant_client.http import models as qmodels


load_dotenv()

OPENAI_API_KEY=os.getenv("OPENAI_API_KEY")
QDRANT_URL=os.getenv("QDRANT_URL")
OPENAI_EMBED_MODEL=os.getenv("EMBEDDING_MODEL")
LLM_MODEL=os.getenv("LLM_MODEL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", None)

embeddings=OpenAIEmbeddings(model=OPENAI_EMBED_MODEL)
llm=ChatOpenAI(model=LLM_MODEL,temperature=0.0)


def get_qdrant_client():
    """
    Returns a qdrant_client.QdrantClient instance.
    Uses API key if provided (for Qdrant Cloud), otherwise plain URL for local Docker.
    """
    if QDRANT_API_KEY:
        return QdrantClient(url=QDRANT_URL,api_key=QDRANT_API_KEY)
    return QdrantClient(url=QDRANT_URL)

def get_vectorstore(collection_name:str="documind"):
    """
    Return a LangChain Qdrant wrapper bound to the given collection.
    This will attempt to create the collection if missing (safe on dev).
    """
    client=get_qdrant_client()
    try:
        existing=[c.name for c in client.get_collections().collections]
        if(collection_name not in existing):
            client.recreate_collection(
                collection_name=collection_name,
                vectors_config=qmodels.VectorParams(size=1536, distance=qmodels.Distance.COSINE),
            )
    except:
        pass
    return Qdrant(client=client,collection_name=collection_name,embeddings=embeddings)