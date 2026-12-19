
import pandas as pd
import requests

from sklearn.feature_extraction.text import TfidfVectorizer


def build_live_data(token, pages=2):

    headers = {
        "Authorization": f"Bearer {token}",
        "accept": "application/json"
    }

    base_url = "https://api.themoviedb.org/3"

    records = []
    seen_ids = set()

    with requests.Session() as session:

        session.headers.update(headers)

        # 1. 인기 영화 목록 가져오기
        for page in range(1, pages + 1):

            response = session.get(
                f"{base_url}/movie/popular",
                params={
                    "language": "en-US",
                    "page": page
                },
                timeout=15
            )

            response.raise_for_status()

            movies = response.json().get("results", [])

            # 2. 각 영화 상세 정보 가져오기
            for movie in movies:

                movie_id = movie["id"]

                if movie_id in seen_ids:
                    continue

                detail_response = session.get(
                    f"{base_url}/movie/{movie_id}",
                    params={
                        "language": "en-US",
                        "append_to_response": "credits,keywords"
                    },
                    timeout=15
                )

                if detail_response.status_code == 404:
                    continue

                detail_response.raise_for_status()

                details = detail_response.json()

                seen_ids.add(movie_id)

                # 3. 영화 특징 추출
                overview = details.get("overview") or ""

                genres = [
                    item["name"].replace(" ", "")
                    for item in details.get("genres", [])
                ]

                keywords = [
                    item["name"].replace(" ", "")
                    for item in details.get(
                        "keywords", {}
                    ).get("keywords", [])
                ]

                cast = [
                    person["name"].replace(" ", "")
                    for person in details.get(
                        "credits", {}
                    ).get("cast", [])[:3]
                ]

                directors = [
                    person["name"].replace(" ", "")
                    for person in details.get(
                        "credits", {}
                    ).get("crew", [])
                    if person["job"] == "Director"
                ]

                # 4. 통합 텍스트 생성
                tags = " ".join(
                    [overview]
                    + genres
                    + keywords
                    + cast
                    + directors
                ).lower()

                records.append({
                    "id": movie_id,
                    "title": details.get("title", ""),
                    "release_date": details.get(
                        "release_date", ""
                    ),
                    "vote_average": details.get(
                        "vote_average", 0
                    ),
                    "vote_count": details.get(
                        "vote_count", 0
                    ),
                    "tags": tags
                })

    if len(records) < 11:
        raise ValueError("Not enough movie data.")

    # 5. DataFrame 생성
    movies = pd.DataFrame(records)

    # 6. TF-IDF 벡터화
    tfidf = TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )

    tfidf_matrix = tfidf.fit_transform(
        movies["tags"]
    )

    feature_names = tfidf.get_feature_names_out()

    return movies, tfidf_matrix, feature_names
