from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from contextlib import asynccontextmanager
import json
import os
from query import stream_ask, load_models

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.exists("artifacts/bm25_index.pkl"):
        raise RuntimeError("Indexes not found! Please run ingest.py and index.py.")
    load_models()
    yield

app = FastAPI(title="RAG API", lifespan=lifespan)

class QueryRequest(BaseModel):
    question: str

@app.get("/health")
def health_check():
    # UPDATED MODEL NAME HERE
    return {"status": "healthy", "model": "gemini-3.5-flash-lite"}

@app.post("/api/v1/query")
async def query_rag(request: QueryRequest):
    async def generate():
        try:
            async for chunk in stream_ask(request.question):
                yield f"data: {json.dumps(chunk)}\n\n"
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'data': str(e)})}\n\n"
    return StreamingResponse(generate(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)