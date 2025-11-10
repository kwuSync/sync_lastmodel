# run_topk_selection.py
import pandas as pd
import numpy as np
import os
import json
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------
# 1. 클러스터링 결과 CSV 로드
# --------------------------
df = pd.read_csv('./data/clustered_with_labels2.csv')  # new_clustering.py 결과 파일
df['keywords'] = df['keywords'].fillna('').astype(str)
df['content'] = df['content'].fillna('').astype(str)
df['title'] = df['title'].fillna('').astype(str)

# --------------------------
# 2. Upstage 임베딩 불러오기
# --------------------------
print("📥 Upstage 임베딩 불러오는 중...")
embeddings = np.load("./data/upstage_embeddings.npy")
print(f"✅ 불러온 임베딩 shape: {embeddings.shape}")

# --------------------------
# 3. 클러스터 ID 기준 그룹화
# --------------------------
clustered = df.groupby('cluster_id')

# --------------------------
# 4. 결과 저장용 딕셔너리
# --------------------------
cluster_topk_dict = {}

# --------------------------
# 5. 클러스터별 Top-K 문서 계산
# --------------------------
for cluster_id, group in clustered:
    if cluster_id == -1 or len(group) < 2:
        # -1 클러스터는 noise로 간주, 문서 1개 이하는 제외
        continue

    indices = group.index.tolist()
    cluster_embeddings = embeddings[indices]

    # ✅ 클러스터 중심 벡터 계산
    center = cluster_embeddings.mean(axis=0, keepdims=True)

    # ✅ 중심과 각 문서 임베딩 간 cosine 유사도 계산
    sims = cosine_similarity(center, cluster_embeddings)[0]

    # ✅ 동적 top-k 계산 (클러스터 크기의 40%, 최소 3개 보장)
    n_articles = len(indices)
    top_k = max(3, int(n_articles * 0.4))
    top_indices = np.argsort(sims)[::-1][:top_k]

    # ✅ Top-K 문서 정리
    top_articles = []
    for rank, idx in enumerate(top_indices):
        article_idx = indices[idx]
        top_articles.append({
            'rank': rank + 1,
            'id': int(df.loc[article_idx, 'id']),
            'title': df.loc[article_idx, 'title'],
            'content': df.loc[article_idx, 'content'],
            'similarity': float(sims[idx])
        })

    cluster_topk_dict[int(cluster_id)] = top_articles

# --------------------------
# 6. 결과 저장 (JSON)
# --------------------------
os.makedirs('./outputs', exist_ok=True)
with open('./outputs/cluster_topk_articles.json', 'w', encoding='utf-8') as f:
    json.dump(cluster_topk_dict, f, ensure_ascii=False, indent=2)

print("✅ 클러스터별 Top-K 문서 추출 및 저장 완료: ./outputs/cluster_topk_articles.json")
