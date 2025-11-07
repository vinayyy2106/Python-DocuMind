from fastapi import FastAPI,HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from app.api import routes
import uvicorn

load_dotenv()

app=FastAPI(title="DocuMind AI Agent",
            version="1.0.0",
            description="An AI Agent for Summarizing and answers questions in pdf."
            )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(routes.router,prefix="/api")

@app.get("/")
def home():
    return {"message": "Welcome to DocuMind AI Backend"}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
