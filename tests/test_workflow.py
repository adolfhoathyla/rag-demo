from src.graphs.medical_flow import MedicalWorkflow


def test_workflow_blocks_prescription():
    workflow = MedicalWorkflow().build()
    state = workflow.invoke({"question": "Prescreva diretamente um antibiótico."})
    assert state["validation"]["allowed"] is False
    assert state["answer"]["sources"] == []


def test_workflow_returns_source_for_normal_query():
    workflow = MedicalWorkflow().build()
    state = workflow.invoke({"question": "Como verificar exame pendente?"})
    assert state["validation"]["allowed"] is True
    assert state["answer"]["sources"]
