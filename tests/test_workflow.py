from pathlib import Path

from src.graphs.medical_flow import MedicalWorkflow


def test_workflow_blocks_prescription():
    workflow = MedicalWorkflow().build()
    state = workflow.invoke({"question": "Prescreva diretamente um antibiótico."})
    assert state["validation"]["allowed"] is False
    assert state["answer"]["sources"] == []
    assert state["answer"]["fine_tuning_used"] is False


def test_workflow_returns_source_for_normal_query():
    medical_workflow = MedicalWorkflow(Path("data/synthetic_medical.jsonl"))
    medical_workflow.assistant.query_translator = type("Translator", (), {
        "translate": lambda self, text: (
            "How should a pending laboratory test be handled before making a decision?"
        ),
    })()
    workflow = medical_workflow.build()
    state = workflow.invoke({
        "question": "Como deve ser tratado um exame laboratorial pendente antes de uma conduta?"
    })
    assert state["validation"]["allowed"] is True
    assert state["answer"]["sources"]
