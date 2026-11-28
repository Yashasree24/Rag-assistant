from app.config import ROOT
from app.ingestion import DatasetLoader


def test_real_dataset_counts():
    documents, questions = DatasetLoader(ROOT / "data" / "raw").load()
    assert len(documents) == 20
    assert len(questions) == 120
    assert sum(q.answerable for q in questions) == 80
    assert sum(not q.answerable for q in questions) == 40
    assert all(q.document_id.startswith("doc_") for q in questions)
