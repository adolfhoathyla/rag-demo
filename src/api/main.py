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
    fine_tuning_used: bool = Field(
        description="True only when the final answer was generated with a loaded local adapter."
    )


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
        fine_tuning_used=state["answer"]["fine_tuning_used"],
    )
