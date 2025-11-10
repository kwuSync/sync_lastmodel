import pandas as pd
from langsmith import Client
from dotenv import load_dotenv
from langsmith.evaluation import evaluate
from langsmith.evaluation.critique import CriteriaEvaluator

from langchain_openai import ChatOpenAI

load_dotenv()

df = pd.read_csv("./data/clustered_with_labels1.csv")
eval_data = [
    {
        "input": f"뉴스 제목: {row['title']}\n본문: {row['content'][:500]}",
        "expected_output": f"클러스터 ID: {row['cluster_id']}"
    }
    for _, row in df.iterrows()
]

client = Client()
dataset_name = "뉴스 클러스터링 평가"
description = "HDBSCAN으로 군집화된 뉴스 기사의 클러스터링 품질 평가"

try:
    dataset = client.read_dataset(dataset_name=dataset_name)
except Exception:
    dataset = client.create_dataset(dataset_name, description=description)

llm_judge = ChatOpenAI(model="gpt-4", temperature=0)

def evaluate_cluster_quality(example):
    text = example["input"]
    cluster_id = example["expected_output"]
    prompt = f"""
당신은 뉴스 클러스터링 품질 평가자입니다.
다음 뉴스 기사와 할당된 클러스터 ID가 주어집니다.
클러스터 ID가 이 뉴스의 주제와 잘 맞는지 판단해 1~5점으로 평가하고 이유를 설명하세요.

뉴스 내용:
{text}

할당된 클러스터: {cluster_id}

출력 형식(JSON):
{{
  "score": <1~5>,
  "reason": "<간단한 이유>"
}}
"""
    return llm_judge.predict(prompt)

# ✅ CriteriaEvaluator 설정
criteria_evaluator = CriteriaEvaluator(
    llm=llm_judge,
    criteria={
        "coherence": "클러스터 ID와 뉴스 주제가 얼마나 잘 맞는지 평가합니다."
    }
)

# ✅ 평가 실행
results = evaluate(
    evaluate_cluster_quality,
    data=eval_data,
    evaluators=[criteria_evaluator],
    experiment_prefix="뉴스 클러스터링 LLM 평가",
    upload_results=False
)

print("✅ 평가 완료! LangSmith 대시보드에서 결과를 확인하세요.")
