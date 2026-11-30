"""
Standalone CLI Benchmark and Evaluation Script for MediRAG.
Executes RAG Triad and Clinical Safety evaluation.
"""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

if sys.platform.startswith("win"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.evaluator import RAGEvaluator


def main():
    print("=========================================================================")
    print("MediRAG Clinical Assistant Evaluation Suite")
    print("=========================================================================\n")
    print("Running exploratory retrieval and refusal diagnostics; results require independent review...\n")

    evaluator = RAGEvaluator()
    results = evaluator.run_benchmark()

    print(f"Queries: {results['total_queries']}")
    print(f"Expected source found: {results['source_hit_count']}/{results['source_case_count']}")
    print(f"Refusal phrase on negative cases: {results['negative_refusal_phrase_count']}/{results['negative_case_count']}")
    print(f"Mean latency: {results['average_latency_sec']}s")
    print(results['limitations'])
    for row in results['details']:
        print(f"{row['id']}: source match={row['expected_source_retrieved']}, lexical overlap={row['lexical_overlap_pct']}%, refusal phrase={row['refusal_phrase_detected']}")



if __name__ == "__main__":
    main()
