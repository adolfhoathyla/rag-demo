from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.graphs.medical_flow import MedicalWorkflow

app = FastAPI(
    title="Assistente Médico Seguro",
    description="Assistente demonstrativo com LangChain RAG, LangGraph e validação humana.",
    version="0.1.0",
)
workflow = MedicalWorkflow().build()


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]
    validation: dict
    generation_mode: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "mode": "demo"}


@app.post("/ask", response_model=AnswerResponse)
def ask(request: QuestionRequest) -> AnswerResponse:
    state = workflow.invoke({"question": request.question})
    return AnswerResponse(
        answer=state["answer"]["answer"],
        sources=state["answer"]["sources"],
        validation=state["validation"],
        generation_mode=state["answer"]["generation_mode"],
    )
