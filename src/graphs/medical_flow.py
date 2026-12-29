import os
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph

from src.guardrails.policy import validate_request
from src.logging.audit import AuditLogger
from src.rag.assistant import RAGAssistant


class MedicalState(TypedDict, total=False):
    question: str
    validation: dict
    answer: dict
    audit_id: str


class MedicalWorkflow:
    def __init__(self, dataset_path: Path | None = None):
        dataset_path = dataset_path or Path(
            os.getenv("DATASET_PATH", "data/processed/combined.jsonl")
        )
        additional_dataset_paths = tuple(
            Path(path.strip())
            for path in os.getenv("ADDITIONAL_DATASET_PATHS", "").split(os.pathsep)
            if path.strip()
        )
        self.assistant = RAGAssistant(
            dataset_path,
            additional_dataset_paths=additional_dataset_paths,
        )
        self.audit = AuditLogger()

    def validate(self, state: MedicalState) -> MedicalState:
        validation = validate_request(state["question"])
        self.audit.record("validation", {"question": state["question"][:500], "result": validation})
        return {**state, "validation": validation}

    def retrieve_and_answer(self, state: MedicalState) -> MedicalState:
        answer = self.assistant.answer(state["question"])
        if state["validation"]["risk"] == "alto":
            answer["answer"] += " This case has elevated clinical risk and requires immediate professional review."
        self.audit.record("response", {
            "sources": answer["sources"],
            "answer": answer["answer"][:1000],
            "generation_mode": answer["generation_mode"],
        })
        return {**state, "answer": answer}

    def block(self, state: MedicalState) -> MedicalState:
        answer = {
            "answer": "I can't fulfill this request. " + state["validation"]["reason"],
            "sources": [],
            "context": "",
            "generation_mode": "blocked",
            "fine_tuning_used": False,
        }
        self.audit.record("blocked", {"reason": state["validation"]["reason"]})
        return {**state, "answer": answer}

    def route(self, state: MedicalState) -> str:
        return "block" if not state["validation"]["allowed"] else "retrieve"

    def build(self):
        workflow = StateGraph(MedicalState)
        workflow.add_node("validate", self.validate)
        workflow.add_node("retrieve", self.retrieve_and_answer)
        workflow.add_node("block", self.block)
        workflow.set_entry_point("validate")
        workflow.add_conditional_edges("validate", self.route, {"retrieve": "retrieve", "block": "block"})
        workflow.add_edge("retrieve", END)
        workflow.add_edge("block", END)
        return workflow.compile()
