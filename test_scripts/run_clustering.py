# -*- coding: utf-8 -*-
import sys
import os
sys.path.append(os.path.abspath(".."))
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import hdbscan
from KPF_KeyBERT.keyword_module import keyword_ext
from collections import defaultdict, Counter
from KPF_BERTSum.predict_module import summarize_test
import json
import re
import numpy as np

# 1. CSV 파일 경로 지정 (수정 가능)
csv_path = "./data/naver_news_20250612.csv"  # test_scripts 폴더 기준 상대 경로
df = pd.read_csv(csv_path)

# 2. 필요한 열만 추출 (제목 + 본문)
titles = df["title"].fillna("").tolist()
contents = df["content"].fillna("").tolist()

# 3. 키워드 추출 (각 기사별 본문 기준)
keywords_list = [keyword_ext(content) for content in contents]

'''# 4. 임베딩용 텍스트 구성: 제목
texts_for_embedding = titles'''

summaries = [summarize_test(content) for content in contents]
summaries = [" ".join(s) for s in summaries]

# 4. 임베딩용 텍스트 구성: 제목+키워드+요약문
texts_for_embedding = [
    f"{title} {' '.join(keywords)} {summary}"
    for title, keywords, summary in zip(titles, keywords_list, summaries)
]


'''# 4. 임베딩용 텍스트 구성: 키워드 + 제목 + 본문
texts_for_embedding = [
    " ".join(keywords) + " " + title + " " + content
    for keywords, title, content in zip(keywords_list, titles, contents)
]'''

# 5. SBERT 임베딩
model = SentenceTransformer("../KPF_KeyBERT/kpfSBERT")  # 경로는 실제 모델 위치 기준으로 조정
embeddings = model.encode(texts_for_embedding)

# 5-1 cosine similarity → distance 행렬로 변환
similarity_matrix = cosine_similarity(embeddings)
distance_matrix = (1.0 - similarity_matrix).astype(np.float64)  # cosine distance

# 6. HDBSCAN 클러스터링 (하이퍼 파라미터.)
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=3,
    min_samples=1,
    cluster_selection_epsilon=0.1,
    cluster_selection_method='eom',
    metric='precomputed'
)

labels = clusterer.fit_predict(distance_matrix) #embeddings 혹은 distance_matrix로. distance_matrix = 코사인유사도 

# 7. 각 기사에 대한 클러스터 ID 출력
for i, (label, title) in enumerate(zip(labels, titles)):
    print(f"[{i+1}번 기사] 클러스터: {label}")
    print(f"제목: {title[:50]}...\n")

# 클러스터 ID별 기사 인덱스 및 제목 모으기
cluster_articles = {}
for idx, (label, title) in enumerate(zip(labels, titles)):
    cluster_articles.setdefault(label, []).append((idx, title))

# 클러스터 ID별 기사 수 정렬 (많은 순 → 적은 순)
sorted_clusters = sorted(cluster_articles.items(), key=lambda x: len(x[1]), reverse=True)

print("\n📊 클러스터별 기사 수 (내림차순 정렬):")
for cluster_id, articles in sorted_clusters:
    count = len(articles)
    print(f"클러스터 {cluster_id}: {count}개 기사")

print("\n📰 클러스터 내용 미리보기:")
for cluster_id, articles in sorted_clusters:
    print(f"\n=== [클러스터 {cluster_id}] ({len(articles)}개 기사) ===")
    for idx, title in articles[:]:  # 상위 3개 기사만 미리보기
        print(f"[{idx+1}번] {title[:60]}")

# 8. 클러스터별 평균 유사도
similarity_matrix = cosine_similarity(embeddings)
for cluster_id, articles in cluster_articles.items():
    indices = [idx for idx, _ in articles]
    if len(indices) < 2:
        continue
    scores = [
        similarity_matrix[i][j]
        for i in indices for j in indices if i < j
    ]
    avg_score = sum(scores) / len(scores)
    print(f"✅ 클러스터 {cluster_id} 평균 유사도: {avg_score:.4f}")

# 9. 클러스터 대표 키워드 생성 함수 정의 및 사전 구성
def extract_top_keywords(texts, top_n=5):
    all_words = " ".join(texts).split()
    clean_words = [w for w in all_words if len(w) > 1 and not re.match(r'\W+', w)]
    return [w for w, _ in Counter(clean_words).most_common(top_n)]

cluster_keywords = {
    cluster_id: extract_top_keywords([contents[i] for i, _ in articles])
    for cluster_id, articles in sorted_clusters
}

# 10. 대표 키워드 및 주요 기사 출력
print("\n💬 클러스터 대표 키워드 및 기사 제목:")
for cid, articles in sorted_clusters:
    print(f"\n=== [클러스터 {cid}] ({len(articles)}개 기사) ===")
    top_kw = cluster_keywords[cid]
    print(f"대표 키워드: {', '.join(top_kw)}")
    for idx, title in articles[:3]:
        print(f"[{idx+1}번] {title[:60]}")

''' # 11. JSON 저장
os.makedirs("./outputs", exist_ok=True)
output_data = []
for cluster_id, articles in sorted_clusters:
    for idx, _ in articles:
        output_data.append({
            "id": idx + 1,
            "title": titles[idx],
            "content": contents[idx],
            "keywords": keywords_list[idx],
            "cluster_id": int(cluster_id)
        })

with open("./outputs/cluster_results.json", "w", encoding="utf-8") as f:
    json.dump(output_data, f, ensure_ascii=False, indent=2)
'''

print("\n✅ 클러스터링 및 출력 완료.")

# 12. CSV 저장
os.makedirs("./outputs", exist_ok=True)
df_output = pd.DataFrame({
    "id": list(range(1, len(titles)+1)),
    "title": titles,
    "content": contents,
    "keywords": [" ".join(kws) for kws in keywords_list],
    "cluster_id": labels
})
df_output.to_csv("./data/clustered_with_labels.csv", index=False, encoding="utf-8-sig")

#print("\n✅ 클러스터링 결과 CSV 저장 완료: ./data/clustered_with_labels.csv")
