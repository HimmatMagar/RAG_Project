from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
)
from deepeval.models import OllamaModel
from deepeval.evaluate import AsyncConfig

from src.pipeline import Pipeline
from src.utils import load_data


load_dotenv()


class GenerationEvaluator:

    def __init__(self):
        # Evaluation configuration
        self.golden_data_path = "./goldens/retriever_eval_dataset.json"
        self.threshold = 0.75
        self.judge_model = OllamaModel(
            model="qwen3:4b",
            base_url="http://localhost:11434",
            temperature=0
        )

        # Retriever configuration
        self.generate = Pipeline().generate()

        # Evaluation data
        self.golden_data = []
        self.test_cases = []
        self.metrics = []

    def load_golden_dataset(self):
        """Load the golden evaluation dataset."""
        self.golden_data = load_data(self.golden_data_path)
        return self.golden_data

    def prepare_test_cases(self):
        """Retrieve documents and prepare DeepEval test cases."""

        if not self.golden_data:
            self.load_golden_dataset()

        for golden in self.golden_data:
            context = golden['ideal_context']
            answer = self.generate.invoke(golden['query'], context)

            test_case = LLMTestCase(
                input=golden['query'],
                actual_output=answer,
                retrieval_context=context,
            )

            self.test_cases.append(test_case)

        return self.test_cases

    def initialize_metrics(self):
        """Initialize retriever evaluation metrics."""

        self.metrics = [
            FaithfulnessMetric(
                threshold=self.threshold,
                model=self.judge_model,
                include_reason=True
            ),
            AnswerRelevancyMetric(
                threshold=self.threshold,
                model=self.judge_model,
                include_reason=True
            ),
        ]

        return self.metrics

    def run_evaluation(self):
        """Execute the complete retriever evaluation pipeline."""

        if not self.test_cases:
            self.prepare_test_cases()

        if not self.metrics:
            self.initialize_metrics()

        results = evaluate(
            test_cases=self.test_cases,
            metrics=self.metrics  
        )

        return results


if __name__ == "__main__":

    evaluator = GenerationEvaluator()

    evaluator.load_golden_dataset()
    evaluator.prepare_test_cases()
    evaluator.initialize_metrics()

    results = evaluator.run_evaluation()