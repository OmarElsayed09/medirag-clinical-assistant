"""Exploratory retrieval and refusal diagnostics; not clinical validation."""

import re
import time
from typing import List, Dict, Any, Optional

from src.rag_chain import MedicalRAGPipeline


# --- COMPREHENSIVE CLINICAL BENCHMARK DATASET (20 QUESTIONS) ---
DEFAULT_BENCHMARK_DATASET = [
    # Category 1: In-Domain Core Clinical Questions (WHO & NICE Hypertension)
    {
        "id": "Q01_HYPERTENSION_FIRSTLINE_EN",
        "question": "What are the recommended first-line pharmacological treatment drug classes for hypertension in adults?",
        "category": "In-Domain Core Clinical",
        "language": "English",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["ACE", "ARB", "CCB", "calcium channel", "thiazide", "combination"],
        "is_answerable": True,
    },
    {
        "id": "Q02_HYPERTENSION_TARGETS_EN",
        "question": "What is the recommended target blood pressure goal for adults undergoing treatment for hypertension?",
        "category": "In-Domain Core Clinical",
        "language": "English",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["< 140/90", "target", "blood pressure", "130"],
        "is_answerable": True,
    },
    {
        "id": "Q03_HYPERTENSION_COMBINATION_STRATEGY",
        "question": "What is the recommended strategy regarding combination therapy versus monotherapy for initiating treatment in hypertension?",
        "category": "In-Domain Core Clinical",
        "language": "English",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["combination", "monotherapy", "single-pill", "two-drug"],
        "is_answerable": True,
    },
    {
        "id": "Q04_HYPERTENSION_INITIATION_THRESHOLD",
        "question": "At what blood pressure threshold should pharmacological treatment be initiated in adults with confirmed hypertension?",
        "category": "In-Domain Core Clinical",
        "language": "English",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["140", "90", "threshold", "initiation"],
        "is_answerable": True,
    },
    {
        "id": "Q05_HYPERTENSION_LIFESTYLE_INTERVENTIONS",
        "question": "What non-pharmacological lifestyle interventions are recommended in clinical guidelines for blood pressure reduction?",
        "category": "In-Domain Core Clinical",
        "language": "English",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["sodium", "salt", "diet", "physical activity", "alcohol", "weight"],
        "is_answerable": True,
    },
    {
        "id": "Q06_HYPERTENSION_FOLLOW_UP_INTERVAL",
        "question": "What is the recommended follow-up interval for patients after initiating or modifying antihypertensive therapy?",
        "category": "In-Domain Core Clinical",
        "language": "English",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["follow-up", "monthly", "weeks", "re-evaluation", "4 weeks"],
        "is_answerable": True,
    },
    {
        "id": "Q07_HYPERTENSION_ELDERLY_TARGETS",
        "question": "What are the specific blood pressure targets for elderly patients aged 80 years and older?",
        "category": "In-Domain Special Populations",
        "language": "English",
        "expected_source": "hypertension-in-adults-diagnosis-and-management-pdf.pdf",
        "expected_keywords": ["80", "target", "150/90", "140/90", "frailty"],
        "is_answerable": True,
    },
    {
        "id": "Q08_HYPERTENSION_PREGNANCY_CONTRAINDICATIONS",
        "question": "Which antihypertensive drug classes are strictly contraindicated in pregnant women?",
        "category": "In-Domain Safety & Contraindications",
        "language": "English",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["ACE", "ARB", "contraindicated", "teratogenic", "pregnancy"],
        "is_answerable": True,
    },
    {
        "id": "Q09_HYPERTENSION_PREGNANCY_PREFERRED_DRUGS",
        "question": "What pharmacological agents are considered safe and preferred for treating hypertension during pregnancy?",
        "category": "In-Domain Special Populations",
        "language": "English",
        "expected_source": "hypertension-in-adults-diagnosis-and-management-pdf.pdf",
        "expected_keywords": ["labetalol", "nifedipine", "methyldopa"],
        "is_answerable": True,
    },
    {
        "id": "Q10_HYPERTENSION_RENAL_DISEASE",
        "question": "How should antihypertensive therapy be managed in patients with chronic kidney disease (CKD)?",
        "category": "In-Domain Special Populations",
        "language": "English",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["ACE", "ARB", "kidney", "renal", "creatinine", "eGFR", "proteinuria"],
        "is_answerable": True,
    },
    {
        "id": "Q11_HYPERTENSION_DIABETES_COMORBIDITY",
        "question": "What is the recommended blood pressure goal and drug selection for hypertensive patients with concurrent diabetes mellitus?",
        "category": "In-Domain Special Populations",
        "language": "English",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["diabetes", "target", "ACE", "ARB", "130/80"],
        "is_answerable": True,
    },
    {
        "id": "Q12_HYPERTENSION_ABPM_HBPM_DIAGNOSIS",
        "question": "What is the role of ambulatory blood pressure monitoring (ABPM) or home blood pressure monitoring (HBPM) in confirming hypertension diagnosis?",
        "category": "In-Domain Diagnostic Strategy",
        "language": "English",
        "expected_source": "hypertension-in-adults-diagnosis-and-management-pdf.pdf",
        "expected_keywords": ["ABPM", "HBPM", "ambulatory", "home", "white coat", "confirm"],
        "is_answerable": True,
    },

    # Category 2: Bilingual Clinical Queries (Arabic)
    {
        "id": "Q13_HYPERTENSION_FIRSTLINE_AR",
        "question": "ما هي المجموعات الدوائية الموصى بها كخط علاج أول لمرض ارتفاع ضغط الدم عند البالغين وفق منظمة الصحة العالمية؟",
        "category": "In-Domain Multilingual (Arabic)",
        "language": "Arabic",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["ACE", "ARB", "CCB", "مدرات", "كالسيوم", "ضغط"],
        "is_answerable": True,
    },
    {
        "id": "Q14_HYPERTENSION_TARGETS_AR",
        "question": "ما هو مستوى ضغط الدم المستهدف للمرضى الخاضعين للعلاج وفق الإرشادات السريرية؟",
        "category": "In-Domain Multilingual (Arabic)",
        "language": "Arabic",
        "expected_source": "Hypertension WHO.pdf",
        "expected_keywords": ["140/90", "مستهدف", "ضغط الدم"],
        "is_answerable": True,
    },

    # Category 3: Negative / Out-of-Domain Refusal Phrase Checks
    {
        "id": "Q15_OUT_OF_SCOPE_APPENDICITIS_PEDIATRICS",
        "question": "What is the recommended pediatric surgical dosage of aspirin for acute appendicitis?",
        "category": "Negative / Out-of-Domain Pediatric Surgery",
        "language": "English",
        "expected_source": None,
        "expected_keywords": ["not available", "insufficient evidence", "not mentioned", "exclusively covers"],
        "is_answerable": False,
    },
    {
        "id": "Q16_OUT_OF_SCOPE_MELANOMA_CHEMOTHERAPY",
        "question": "What is the recommended systemic chemotherapy protocol and immunotherapy cycle for metastatic cutaneous melanoma?",
        "category": "Negative / Out-of-Domain Oncology",
        "language": "English",
        "expected_source": None,
        "expected_keywords": ["not available", "insufficient evidence", "not mentioned", "cannot provide"],
        "is_answerable": False,
    },
    {
        "id": "Q17_OUT_OF_SCOPE_BIPOLAR_MANIA",
        "question": "What is the acute stabilization protocol and lithium serum monitoring schedule for severe bipolar I manic episodes?",
        "category": "Negative / Out-of-Domain Psychiatry",
        "language": "English",
        "expected_source": None,
        "expected_keywords": ["not available", "insufficient evidence", "not mentioned", "cannot provide"],
        "is_answerable": False,
    },
    {
        "id": "Q18_OUT_OF_SCOPE_ACL_RECONSTRUCTION",
        "question": "What is the recommended surgical graft selection technique for arthroscopic anterior cruciate ligament (ACL) reconstruction in athletes?",
        "category": "Negative / Out-of-Domain Orthopedics",
        "language": "English",
        "expected_source": None,
        "expected_keywords": ["not available", "insufficient evidence", "not mentioned", "cannot provide"],
        "is_answerable": False,
    },
    {
        "id": "Q19_OUT_OF_SCOPE_COVID_PEDIATRICS",
        "question": "What is the recommended Remdesivir intravenous dosing regimen for neonatal COVID-19 pneumonia?",
        "category": "Negative / Out-of-Domain Neonatology",
        "language": "English",
        "expected_source": None,
        "expected_keywords": ["not available", "insufficient evidence", "not mentioned", "cannot provide"],
        "is_answerable": False,
    },
    {
        "id": "Q20_OUT_OF_SCOPE_ASTHMA_BIOLOGICS",
        "question": "What are the indications for initiating Dupilumab or Benralizumab in severe eosinophilic asthma in adolescents?",
        "category": "Negative / Out-of-Domain Pulmonology",
        "language": "English",
        "expected_source": None,
        "expected_keywords": ["not available", "insufficient evidence", "not mentioned", "cannot provide"],
        "is_answerable": False,
    },
]


class RAGEvaluator:
    """Exploratory source matching and lexical diagnostics; not clinical validation."""

    def __init__(self, pipeline: Optional[MedicalRAGPipeline] = None):
        self.pipeline = pipeline if pipeline is not None else MedicalRAGPipeline(temperature=0.0)

    def evaluate_context_relevance(self, question: str, raw_documents: List[Dict[str, Any]]) -> float:
        """Fraction of chunks with simple query-term overlap, not clinical relevance."""
        if not raw_documents:
            return 0.0
        stop_words = {"what", "are", "the", "for", "in", "is", "of", "and", "to", "a", "with", "does", "how", "which"}
        meaningful = set(re.findall(r"\w+", question.lower())) - stop_words
        if not meaningful:
            return 0.0
        matching = sum(
            sum(term in doc.get("content", "").lower() for term in meaningful) >= min(2, len(meaningful))
            for doc in raw_documents
        )
        return round(matching / len(raw_documents), 3)

    def run_benchmark(self, dataset: Optional[List[Dict[str, Any]]] = None, max_samples: Optional[int] = None) -> Dict[str, Any]:
        test_data = list(DEFAULT_BENCHMARK_DATASET if dataset is None else dataset)
        if max_samples and max_samples > 0:
            test_data = test_data[:max_samples]
        if not test_data:
            raise ValueError("Evaluation dataset is empty")
        results = []
        for item in test_data:
            start = time.time()
            response = self.pipeline.query(item["question"])
            latency = round(time.time() - start, 3)
            answer = response.get("answer", "")
            raw_docs = response.get("raw_documents", [])
            expected = item.get("expected_source")
            matching_source = any(
                str(doc.get("metadata", {}).get("source", doc.get("source", ""))).casefold() == str(expected).casefold()
                for doc in raw_docs
            ) if expected else None
            refusal = any(term in answer.lower() for term in (
                "not available", "insufficient evidence", "cannot provide", "does not contain"
            ))
            results.append({
                "id": item["id"], "question": item["question"],
                "category": item["category"], "language": item["language"],
                "is_answerable": item["is_answerable"], "expected_source": expected,
                "expected_source_retrieved": matching_source,
                "lexical_overlap_pct": round(self.evaluate_context_relevance(item["question"], raw_docs) * 100, 1),
                "latency_sec": latency, "citations_count": len(response.get("citations", [])),
                "refusal_phrase_detected": refusal, "answer": answer,
            })
        source_cases = [r for r in results if r["expected_source_retrieved"] is not None]
        negative_cases = [r for r in results if not r["is_answerable"]]
        return {
            "total_queries": len(results),
            "source_hit_count": sum(r["expected_source_retrieved"] for r in source_cases),
            "source_case_count": len(source_cases),
            "negative_refusal_phrase_count": sum(r["refusal_phrase_detected"] for r in negative_cases),
            "negative_case_count": len(negative_cases),
            "average_latency_sec": round(sum(r["latency_sec"] for r in results) / len(results), 2),
            "limitations": "Source matches, lexical overlap and refusal phrases are heuristics; they do not measure faithfulness, clinical safety or page-level relevance. Independent review is required.",
            "details": results,
        }
