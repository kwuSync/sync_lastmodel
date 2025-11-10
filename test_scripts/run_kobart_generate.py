# -*- coding: utf-8 -*-
import pandas as pd
from transformers import PreTrainedTokenizerFast, BartForConditionalGeneration
import torch
from collections import defaultdict
import os

# ✅ 모델 로드
tokenizer = PreTrainedTokenizerFast.from_pretrained("gogamza/kobart-summarization")
model = BartForConditionalGeneration.from_pretrained("gogamza/kobart-summarization")

# ✅ 클러스터링 결과 로드
df = pd.read_csv("./data/clustered_with_labels.csv")  # 예시: 클러스터링 결과 저장된 파일

# ✅ 클러스터별 본문 합치기
cluster_texts = defaultdict(str)
for _, row in df.iterrows():
    if row["cluster_id"] == -1:
        continue  # 제외하고 싶다면
    cluster_texts[row["cluster_id"]] += row["content"] + "\n"

# ✅ 텍스트 슬라이싱 함수 (stride 방식)
def split_with_stride(text, max_len=1024, stride=200):
    input_ids = tokenizer.encode(text, return_tensors="pt", truncation=False)[0]
    if len(input_ids) == 0:
        return []
    chunks = []
    for start in range(0, len(input_ids), max_len - stride):
        end = min(start + max_len, len(input_ids))
        chunks.append(input_ids[start:end])
        if end == len(input_ids):
            break
    return [chunk.unsqueeze(0) for chunk in chunks]

# ✅ 출력 폴더 생성
os.makedirs("./data/summaries", exist_ok=True)

# ✅ 클러스터별 요약 생성
for cluster_id, text in cluster_texts.items():
    print(f"\n📦 클러스터 {cluster_id} 요약 생성 중...")
    chunks = split_with_stride(text)

    if not chunks:
        print(f"❗ 클러스터 {cluster_id}: 텍스트 길이 부족으로 요약 생략됨.")
        continue

    summaries = []
    for chunk in chunks:
        output_ids = model.generate(
            chunk,
            max_length=512,
            min_length=200,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
            repetition_penalty=1.1,
        )
        summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        summaries.append(summary)

    final_summary = "\n".join(summaries)

    print(f"\n📌 클러스터 {cluster_id} 요약문 (앞부분 미리보기):\n{final_summary[:1000]}...\n")

    with open(f"./data/summaries/cluster_{cluster_id}.txt", "w", encoding="utf-8") as f:
        f.write(final_summary)

print("✅ 모든 클러스터 요약 완료 및 저장됨.")