import json
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.models import OllamaModel

from src import Pipeline
from src.utils import load_data

load_dotenv()

class ApplicationEvaluator:
    def __init__(self):
        self.golden_data_path = "./goldens/retriever_eval_dataset.json"
        self.thereshold = 0.6
        self.judge_model = OllamaModel(
            model="qwen3:4b",
            base_url="http://localhost:11434",
            temperature=0
        )

        self.test_cases = []
        self.metrics = []
        self.app = Pipeline()
        self.golden_data = []

    def load_golden_data(self):
        self.golden_data = load_data(self.golden_data_path)
        return self.golden_data

    def prepare_test_cases(self):
        if not self.golden_data:
            self.load_data()
  
        for g in self.golden_data:
            result = self.app.invoke(g['question'])

            test_case = LLMTestCase(
                input=g['question'],
                actual_output=result['answer'],
                expected_output=g['answer']
            )
            self.test_cases.append(test_case)

        return self.test_cases

    def initialize_metrics(self):
        correctness = GEval(
            name="correctness",
            # evaluation_steps=[]
            criteria="Determin whether the actual output is factually based on the expected output",
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT
            ],
            threshold=self.thereshold,
            model=self.judge_model,
            strict_mode=False
        )
        completeness = GEval(
            name="completeness",
            criteria="Determin whether the actual output is factually based on the expected output",
            evaluation_params=[
                LLMTestCaseParams.INPUT,
                LLMTestCaseParams.ACTUAL_OUTPUT,
                LLMTestCaseParams.EXPECTED_OUTPUT
            ],
            threshold=self.thereshold,
            model=self.judge_model,
            strict_mode=False
        )

        self.metrics.extend([correctness, completeness])
        return self.metrics

    def run_evaluation(self):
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

    evaluator = ApplicationEvaluator()

    evaluator.load_golden_data()
    evaluator.prepare_test_cases()
    evaluator.initialize_metrics()

    results = evaluator.run_evaluation()