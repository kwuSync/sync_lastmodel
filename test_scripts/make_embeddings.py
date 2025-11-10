# make_embeddings.py
# -*- coding: utf-8 -*-
import sys
import os
sys.path.append(os.path.abspath(".."))

import pandas as pd
import numpy as np
from dotenv import load_dotenv

# ✅ 기존에 쓰던 모듈 그대로 가져옴
from KPF_KeyBERT.keyword_module import keyword_ext
from KPF_BERTSum.predict_module import summarize_test

# ✅ Upstage 임베딩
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
print("🧠 키워드 추출 중...")
keywords_list = [keyword_ext(content) for content in contents]

# --------------------------
# 4. 요약문 생성 및 임베딩 텍스트 구성
# --------------------------
print("📝 요약문 생성 중...")
summaries = [summarize_test(content) for content in contents]
summaries = [" ".join(s) for s in summaries]

texts_for_embedding = [
    f"{title} {' '.join(keywords)} {summary}"
    for title, keywords, summary in zip(titles, keywords_list, summaries)
]

# --------------------------
# 5. Upstage 임베딩 생성
# --------------------------
print("🚀 Upstage 임베딩 생성 중...")
embeddings_model = UpstageEmbeddings(
    api_key=UPSTAGE_API_KEY,
    model="embedding-query"
)
embeddings = embeddings_model.embed_documents(texts_for_embedding)
embeddings = np.array(embeddings)
print(f"✅ 임베딩 완료: shape={embeddings.shape}")

# --------------------------
# 6. 임베딩 저장
# --------------------------
os.makedirs("./data", exist_ok=True)
np.save("./data/upstage_embeddings.npy", embeddings)
print("✅ 임베딩 저장 완료: ./data/upstage_embeddings.npy")
