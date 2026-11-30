from src.evaluator import RAGEvaluator


class FakePipeline:
    def query(self, question):
        return {"answer": "Unsupported but confident answer", "citations": [],
                "raw_documents": [{"content": "different topic", "metadata": {"source": "wrong.pdf", "page": 1}}]}


def test_diagnostics_do_not_confuse_any_retrieval_with_expected_source_or_safety():
    dataset = [{"id": "test", "question": "specific question", "category": "test",
                "language": "English", "is_answerable": True, "expected_source": "expected.pdf"}]
    result = RAGEvaluator(FakePipeline()).run_benchmark(dataset)
    assert result["source_hit_count"] == 0
    assert result["source_case_count"] == 1
    assert result["details"][0]["expected_source_retrieved"] is False
    assert "faithfulness" not in result
    assert "safety_passed" not in result["details"][0]
