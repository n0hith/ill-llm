from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from server.model import ModelRunner

runner = ModelRunner()


@asynccontextmanager
async def lifespan(app: FastAPI):
    runner.load()
    yield


app = FastAPI(title="llm-inference-server", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 128


class GenerateResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    tokens_per_s: float


@app.get("/health")
async def health():
    return {"status": "ok", "model_id": runner.model_id}


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    return runner.generate(req.prompt, req.max_new_tokens)
