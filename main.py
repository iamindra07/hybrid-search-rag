from fastapi import FastAPI,UploadFile,File
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from dotenv import load_dotenv
from pypdf import PdfReader
import chromadb

load_dotenv()
app = FastAPI()
chat_history = []
all_chunks = []
metadata = []
bm25 = None
model = SentenceTransformer("all-MiniLM-L6-v2")
collection = chromadb.Client().get_or_create_collection("base")
class Request(BaseModel):
    req : str
def build_bm25():
    global bm25
    tokenized_chunks = [
        chunk.lower().split()
        for chunk in all_chunks
    ]
    bm25 = BM25Okapi(tokenized_chunks)

def bm25_search(query, top_k ):
    global bm25
    if bm25 is None:
        return []
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    ranked_results = sorted(
        zip(all_chunks,metadata,scores),
        key = lambda x: x[2],
        reverse= True
    )
    return ranked_results[:top_k]

@app.post("/upload")
async def upload(file:UploadFile= File(...)):
    with open (file.filename,"wb") as f:
        contents = await file.read()
        f.write(contents)
    reader = PdfReader(file.filename)
    text = ""
    for page in reader.pages:
        extracted_text = page.extract_text()
        text += extracted_text
    chunks = [text[i:i+500] for i in range(0,len(text),500)]
    embeddings = model.encode(chunks).tolist()
    for i, chunk in enumerate(chunks):
        collection.add(
            ids=[f"{file.filename}_{i}"],
            documents=[chunk],
            embeddings=[embeddings[i]],
            metadatas=[
                {
                    "source":file.filename
                }
            ]
        )
        all_chunks.append(chunk)
        metadata.append(
            {
                "source":file.filename
            }
        )
    build_bm25()
    return{
        "Messege":"File uploaded successfully",
        "Total Chunks":len(chunks)
    }

@app.post("/chat")
def chat(query:Request):
    query = query.req
    query_embedding = model.encode([query]).tolist()[0]
    result = collection.query(
        query_embeddings=[query_embedding],
        n_results=6
    )
    bm25_result = bm25_search(query,top_k=3)
    vector_results = []
    for doc, metadata in zip(
        result["documents"][0],
        result["metadatas"][0]
    ):
        vector_results.append(
            (
            doc,
            metadata,
            1.0
            )
        )
    combined = vector_results + bm25_result
    seen = set()
    unique_results = []
    for doc, metadata, score in combined:
        if doc not in seen:
            seen.add(doc)
            unique_results.append(
                (
                    doc,
                    metadata
                )
            )
    context = ""
    for doc , metadata in unique_results:
        source = metadata.get(
            "source",
            "unknown"
        )
        context += (
            f"\n[source : {source}]\n"
            f"{doc}\n"
        )
    retrieved_chunks = [
        doc
        for doc,metadata
        in unique_results
    ]
    return {
        "retrieved chunks" : retrieved_chunks
    }  