
# 🎬 Cine Match

> Discover your next favorite movie.

## 🌐 Live Demo

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Cine%20Match-D94360?style=for-the-badge&logo=streamlit&logoColor=white)](https://cinematch-yewon.streamlit.app)

🔗 https://cinematch-yewon.streamlit.app

PC, 태블릿, 모바일 환경에서 이용할 수 있는
반응형 영화 추천 웹 서비스입니다.

콘텐츠 기반 필터링(Content-Based Filtering)을 활용한
영화 추천 시스템입니다.

사용자가 좋아하는 영화를 선택하면 영화의 줄거리, 장르,
키워드, 출연 배우 및 감독 정보를 바탕으로 유사한 영화를
추천합니다.

TF-IDF와 Cosine Similarity를 활용하여 추천 알고리즘을
구현했으며, TMDB API와 Streamlit을 연동하여
인터랙티브 웹 애플리케이션으로 개발했습니다.

---

## 📌 Project Overview

- 프로젝트 유형: 개인 데이터 사이언스 프로젝트
- 개발 목적: 영화 콘텐츠 기반 추천 시스템 구현
- 데이터셋: TMDB 5000 Movie Dataset
- 개발 환경: Google Colab, VS Code
- 개발 언어: Python
- 웹 프레임워크: Streamlit

## ✨ Key Features

- 약 4,800편의 영화 검색 및 선택
- 선택한 영화의 포스터, 줄거리, 장르 및 평점 조회
- 콘텐츠 기반 유사 영화 추천
- 추천 영화 개수 조절 (3~10편)
- 코사인 유사도 점수 시각화
- TF-IDF 기반 추천 이유 및 공통 키워드 제공
- TMDB 영화 상세 정보 연결
- 다크 테마 및 커스텀 CSS 디자인

## 🛠 Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF |
| Recommendation | Cosine Similarity |
| Sparse Matrix | SciPy |
| Frontend | Streamlit, HTML, CSS |
| API | TMDB API, Requests |
| Development | Google Colab, VS Code |
| Version Control | Git, GitHub |
- Responsive Web Design
- CSS Grid & Flexbox
- CSS Media Queries
- Streamlit Community Cloud Deployment

## 📊 Dataset

TMDB 5000 Movie Dataset을 사용했습니다.

영화 정보와 크레딧 데이터를 병합한 후 결측치와
중복 데이터를 처리하여 추천 시스템에 활용했습니다.

### Live TMDB API Integration

Cine Match는 두 가지 영화 데이터 모드를 지원합니다.

- **Original Dataset Mode**: Kaggle TMDB 5000 Movie Dataset을 기반으로 약 4,800편의 영화에 대한 콘텐츠 기반 추천을 제공합니다.
- **Live API Mode**: TMDB API를 통해 현재 인기 영화와 관련 메타데이터를 수집하고, TF-IDF 벡터화 및 코사인 유사도를 계산하여 영화 추천을 제공합니다.

로컬 데이터 파일이 존재하지 않는 경우 Live API Mode로 자동 전환됩니다. API 호출 결과는 1시간 동안 캐싱하여 불필요한 요청을 줄이고 서비스 효율성을 개선했습니다.

Live API Mode는 초기 설정상 최대 약 40편의 영화를 대상으로 하므로 기존 데이터셋 기반 모드와 추천 결과가 다를 수 있습니다.

### Data Availability

원본 데이터셋과 가공된 추천 데이터 파일은
이용 및 재배포 조건을 고려하여 저장소에 포함하지 않습니다.

원본 데이터는 Kaggle에서 다운로드할 수 있으며,
notebooks 폴더의 분석 코드를 통해 데이터 전처리 및
TF-IDF 벡터화 과정을 확인할 수 있습니다.

### Selected Features

- Overview
- Genres
- Keywords
- Cast
- Director

Dataset:
https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata

## 🧠 Recommendation Algorithm

### 1. Data Preprocessing

- 영화 데이터와 크레딧 데이터 병합
- 결측치 및 중복 데이터 처리
- 장르, 키워드, 배우, 감독 정보 추출
- 영화별 통합 텍스트(tags) 생성

### 2. TF-IDF Vectorization

영화별 텍스트 데이터를 TF-IDF를 활용하여
5,000차원의 벡터로 변환했습니다.

TF-IDF는 특정 영화에서 중요한 단어에 높은 가중치를
부여하여 영화 콘텐츠의 특징을 수치화합니다.

### 3. Cosine Similarity

영화 벡터 간 코사인 유사도를 계산합니다.

유사도가 높은 영화부터 정렬한 후 선택한 영화
자체를 제외하고 상위 N개의 영화를 추천합니다.

### 4. Explainable Recommendations

두 영화의 TF-IDF 벡터를 비교하여 유사도 계산에
높게 기여한 공통 단어를 추출합니다.

이를 통해 사용자가 영화의 추천 이유를
확인할 수 있도록 시각화했습니다.

## 🔄 System Architecture

```mermaid
flowchart TD
    A[TMDB Movie Dataset] --> B[Data Preprocessing]
    B --> C[Text Feature Extraction]
    C --> D[TF-IDF Vectorization]
    D --> E[Cosine Similarity]
    F[User Movie Selection] --> E
    E --> G[Top-N Recommendations]
    E --> H[Recommendation Keywords]
    G --> I[Streamlit Web Application]
    H --> I
    J[TMDB API] --> I
```

## 📁 Project Structure

```text
CineMatch/
├── .streamlit/
│   └── config.toml
├── assets/
├── screenshots/
├── app.py
├── feature_names.npy
├── movie_catalog.csv
├── tfidf_matrix.npz
├── requirements.txt
├── .gitignore
└── README.md
├── notebooks/
│   └── Movie_Recommendation_System.ipynb
```

## 🚀 Local Installation

기존 데이터 및 가공 파일이 준비된 로컬 환경을
기준으로 실행합니다.

### 1. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure TMDB API

Create `.streamlit/secrets.toml`.

```toml
TMDB_TOKEN = "YOUR_TMDB_READ_ACCESS_TOKEN"
```

API 토큰은 보안을 위해 GitHub에 업로드하지 않습니다.

### 4. Run the application

```bash
python -m streamlit run app.py
```

## ⚠️ Limitations

- 과거 영화 데이터셋을 사용하므로 최신 영화 추천에 한계가 있습니다.
- 사용자의 시청 기록이나 평점 정보를 반영하지 않습니다.
- 단어 기반 유사도로 인해 실제 내용이 다른 영화가 추천될 수 있습니다.
- 코사인 유사도는 추천 정확도나 사용자 만족도를 의미하지 않습니다.
- 실제 사용자 데이터를 이용한 정량적 성능 평가는 진행하지 않았습니다.

## 🔮 Future Improvements

- Sentence-BERT 기반 의미 유사도 추천
- 협업 필터링을 결합한 하이브리드 추천 시스템
- 사용자 선호 장르 및 시청 기록 반영
- 추천 알고리즘 성능 비교 및 평가
- 한국어 영화 제목 검색 지원

## 📚 Credits

Movie data and images are provided by
[The Movie Database (TMDB)](https://www.themoviedb.org).

This product uses the TMDB API but is not endorsed or certified by TMDB.

This project was developed for non-commercial educational purposes.

## 👩‍💻 Developer

AI Engineering Student

Personal Data Science & AI Portfolio Project
