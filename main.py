from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from services.rag import RAGPipeline

rag = RAGPipeline()

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/upload")
async def upload_documents(files: list[UploadFile]):
    for file in files:
        filename = file.filename
        content = await file.read()
        rag.process_pdf(filename, content)

    return {"message": "All documents uploaded & processed successfully"}

@app.post("/chat")
async def chat(query: str = Form(...)):
    answer, sources = rag.answer(query)
    return {"answer": answer, "sources": sources}
