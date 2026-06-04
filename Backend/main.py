from fastapi import FastAPI, UploadFile, File
import shutil
import os

from query import generate_answer
from ingest import ingest_file

app = FastAPI()

os.makedirs("data", exist_ok=True)

@app.get("/")
def home():
    return {"message": "RAG API Running"}

@app.get("/ask")
def ask(query: str):
    answer = generate_answer(query)
    return {"response": answer}

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    file_path = f"data/{file.filename}"

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    ingest_file(file_path)

    return {"message": "File uploaded & processed"}