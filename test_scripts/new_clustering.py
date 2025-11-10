# -*- coding: utf-8 -*-
import sys
import os
sys.path.append(os.path.abspath(".."))
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import hdbscan
from KPF_KeyBERT.keyword_module import keyword_ext
from collections import Counter
from KPF_BERTSum.predict_module import summarize_test
import json
import re
import numpy as np
from dotenv import load_dotenv

# ✅ LangChain - Upstage 임베딩 사용
from langchain_upstage.embeddings import UpstageEmbeddings

# --------------------------
# 0. 환경 변수 로드 (Upstage API Key)
# --------------------------
load_dotenv()
UPSTAGE_API_KEY = os.getenv("UPSTAGE_API_KEY")
if not UPSTAGE_API_KEY:
    raise ValueError("❌ UPSTAGE_API_KEY가 설정되어 있지 않습니다. .env 파일을 확인하세요.")

# --------------------------
# 1. CSV 파일 경로 지정
# --------------------------
csv_path = "./data/naver_news_20250612.csv"
df = pd.read_csv(csv_path)

# --------------------------
# 2. 필요한 열만 추출
# --------------------------
titles = df["title"].fillna("").tolist()
contents = df["content"].fillna("").tolist()

# --------------------------
# 3. 키워드 추출
# --------------------------
keywords_list = [keyword_ext(content) for content in contents]

# --------------------------
# 4. 요약문 생성 및 임베딩 텍스트 구성
# --------------------------
summaries = [summarize_test(content) for content in contents]
summaries = [" ".join(s) for s in summaries]

texts_for_embedding = [
    f"{title} {' '.join(keywords)} {summary}"
    for title, keywords, summary in zip(titles, keywords_list, summaries)
]

# --------------------------
# 5. Upstage 임베딩 생성 (LangChain)
# --------------------------
embeddings_model = UpstageEmbeddings(
    api_key=UPSTAGE_API_KEY,
    model="embedding-query"  # ✅ Upstage 공식 문서의 모델명
)

# 문서 임베딩
print("🚀 Upstage 임베딩 생성 중...")
embeddings_list = embeddings_model.embed_documents(texts_for_embedding)
embeddings = np.array(embeddings_list)
print(f"✅ Upstage 임베딩 완료: {embeddings.shape}")

# --------------------------
# 6. Cosine distance 계산
# --------------------------
similarity_matrix = cosine_similarity(embeddings)
distance_matrix = (1.0 - similarity_matrix).astype(np.float64)

# --------------------------
# 7. HDBSCAN 클러스터링
# --------------------------
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=3,
    min_samples=1,
    cluster_selection_epsilon=0.1,
    cluster_selection_method='eom',
    metric='precomputed'
)
labels = clusterer.fit_predict(distance_matrix)

# --------------------------
# 8. 결과 출력 및 정리
# --------------------------
for i, (label, title) in enumerate(zip(labels, titles)):
    print(f"[{i+1}번 기사] 클러스터: {label}")
    print(f"제목: {title[:50]}...\n")

cluster_articles = {}
for idx, (label, title) in enumerate(zip(labels, titles)):
    cluster_articles.setdefault(label, []).append((idx, title))

sorted_clusters = sorted(cluster_articles.items(), key=lambda x: len(x[1]), reverse=True)

print("\n📊 클러스터별 기사 수 (내림차순 정렬):")
for cluster_id, articles in sorted_clusters:
    print(f"클러스터 {cluster_id}: {len(articles)}개 기사")

print("\n📰 클러스터 내용 미리보기:")
for cluster_id, articles in sorted_clusters:
    print(f"\n=== [클러스터 {cluster_id}] ({len(articles)}개 기사) ===")
    for idx, title in articles[:3]:
        print(f"[{idx+1}번] {title[:60]}")

# --------------------------
# 9. 클러스터별 평균 유사도 계산
# --------------------------
for cluster_id, articles in cluster_articles.items():
    indices = [idx for idx, _ in articles]
    if len(indices) < 2:
        continue
    scores = [similarity_matrix[i][j] for i in indices for j in indices if i < j]
    avg_score = sum(scores) / len(scores)
    print(f"✅ 클러스터 {cluster_id} 평균 유사도: {avg_score:.4f}")

# --------------------------
# 10. 대표 키워드 추출
# --------------------------
def extract_top_keywords(texts, top_n=5):
    all_words = " ".join(texts).split()
    clean_words = [w for w in all_words if len(w) > 1 and not re.match(r'\W+', w)]
    return [w for w, _ in Counter(clean_words).most_common(top_n)]

cluster_keywords = {
    cluster_id: extract_top_keywords([contents[i] for i, _ in articles])
    for cluster_id, articles in sorted_clusters
}

print("\n💬 클러스터 대표 키워드 및 기사 제목:")
for cid, articles in sorted_clusters:
    print(f"\n=== [클러스터 {cid}] ({len(articles)}개 기사) ===")
    top_kw = cluster_keywords[cid]
    print(f"대표 키워드: {', '.join(top_kw)}")
    for idx, title in articles[:3]:
        print(f"[{idx+1}번] {title[:60]}")

# --------------------------
# 11. CSV 저장
# --------------------------
os.makedirs("./outputs", exist_ok=True)
df_output = pd.DataFrame({
    "id": list(range(1, len(titles)+1)),
    "title": titles,
    "content": contents,
    "keywords": [" ".join(kws) for kws in keywords_list],
    "cluster_id": labels
})
df_output.to_csv("./data/clustered_with_labels2.csv", index=False, encoding="utf-8-sig")

print("\n✅ 클러스터링 및 저장 완료.")
