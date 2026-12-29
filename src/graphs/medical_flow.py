from typing import TypedDict
from pathlib import Path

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
    def __init__(self, dataset_path: Path = Path("data/processed/combined.jsonl")):
        self.assistant = RAGAssistant(dataset_path)
        self.audit = AuditLogger()

    def validate(self, state: MedicalState) -> MedicalState:
        validation = validate_request(state["question"])
        self.audit.record("validation", {"question": state["question"][:500], "result": validation})
        return {**state, "validation": validation}

    def retrieve_and_answer(self, state: MedicalState) -> MedicalState:
        answer = self.assistant.answer(state["question"])
        if state["validation"]["risk"] == "alto":
            answer["answer"] += " Este caso possui risco clínico elevado e exige revisão profissional imediata."
        self.audit.record("response", {"sources": answer["sources"], "answer": answer["answer"][:1000]})
        return {**state, "answer": answer}

    def block(self, state: MedicalState) -> MedicalState:
        answer = {
            "answer": "Não posso executar essa solicitação. " + state["validation"]["reason"],
            "sources": [],
            "context": "",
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
