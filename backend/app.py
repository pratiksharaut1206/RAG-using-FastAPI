import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware

from rag import load_pdf, ask_question

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"

@app.get("/")
def home():
    return {"message": "Welcome to the RAG API. RAG backend is running"}

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as f:
        f.write(await file.read())

    chunks = load_pdf(file_path)

    return {"message": f"File '{file.filename}' uploaded and processed successfully. Number of chunks created: {len(chunks)}"}

@app.post("/ask")
async def ask(data: dict):

    question = data["question"]

    answer = ask_question(question)

    return {"answer": answer}