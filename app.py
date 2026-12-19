import streamlit as st
import pandas as pd
import numpy as np
import requests
import os
from live_data import build_live_data
from html import escape
from urllib.parse import quote

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Cine Match",
    page_icon="🎬",
    layout="wide"
)
st.markdown("""
<style>

    .block-container {
        max-width: 1400px;
        padding-top: 3rem;
        padding-bottom: 3rem;
    }

    [data-testid="stImage"] img {
        border-radius: 12px;
        aspect-ratio: 2 / 3;
        object-fit: cover;
        transition: transform 0.25s ease;
    }

    [data-testid="stImage"] img:hover {
        transform: scale(1.04);
    }

    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 12px 24px;
    }

    .brand {
        color: #ED627A;
        font-size: 32px;
        font-weight: 800;
        letter-spacing: 4px;
        margin-bottom: 24px;
    }

    .movie-hero {
    min-height: 380px;
    background-size: cover;
    background-position: center;
    background-color: #24242E;
    border-radius: 20px;
    padding: 40px;
    display: flex;
    align-items: center;
    gap: 32px;
    overflow: hidden;
    margin: 20px 0;
}

.movie-hero-poster {
    width: 180px;
    border-radius: 12px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.5);
}

.movie-hero-content {
    max-width: 650px;
    color: #F8F3ED;
}

.movie-hero-content h1 {
    font-size: clamp(30px, 5vw, 48px);
    color: #FFFFFF;
    margin-bottom: 12px;
}

.movie-meta {
    color: #D5CCD3;
    font-size: 15px;
}

.movie-rating {
    color: #FFD166;
    font-weight: 600;
    font-size: 18px;
    margin: 16px 0;
}

.movie-overview {
    font-size: 16px;
    line-height: 1.8;
    color: #F0EAF0;
}

@media (max-width: 640px) {
    .movie-hero {
        flex-direction: column;
        padding: 24px;
        align-items: flex-start;
    }

    .movie-hero-poster {
        width: 120px;
    }
}
.keyword-container {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 8px;
    margin-bottom: 15px;
}

.keyword-tag {
    background: rgba(217, 67, 96, 0.12);
    border: 1px solid rgba(217, 67, 96, 0.3);
    color: #ED8298;
    padding: 5px 10px;
    border-radius: 20px;
    font-size: 12px;
    font-weight: 500;
}
/* Responsive Recommendation Grid */

.recommendation-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 20px;
    align-items: stretch;
}

.recommendation-card {
    display: flex;
    flex-direction: column;
    min-width: 0;
    gap: 12px;
}

.recommendation-poster {
    width: 100%;
    aspect-ratio: 2 / 3;
    object-fit: cover;
    border-radius: 12px;
    transition: transform 0.25s ease;
}

.recommendation-poster:hover {
    transform: scale(1.03);
}

.poster-placeholder {
    width: 100%;
    aspect-ratio: 2 / 3;
    background: #24242E;
    border-radius: 12px;
    display: grid;
    place-items: center;
    color: #A5A0AA;
}

.recommendation-title {
    font-size: 16px;
    font-weight: 700;
    color: #F8F3ED;
    overflow-wrap: anywhere;
}

.recommendation-meta {
    font-size: 14px;
    color: #A5A0AA;
}

.similarity-track {
    height: 8px;
    background: #24242E;
    border-radius: 20px;
    overflow: hidden;
}

.similarity-fill {
    height: 100%;
    background: #D94360;
    border-radius: 20px;
}

.recommendation-link {
    display: block;
    margin-top: auto;
    padding: 12px;
    border: 1px solid #484851;
    border-radius: 8px;
    background: #19191F;
    color: #F8F3ED !important;
    text-decoration: none !important;
    text-align: center;
    font-weight: 500;
    transition: all 0.2s ease;
}

.recommendation-link:hover {
    background: #D94360;
    border-color: #D94360;
    color: white !important;
}

.recommendation-link:focus-visible {
    outline: 2px solid #ED8298;
    outline-offset: 3px;
}

.keyword-tag {
    overflow-wrap: anywhere;
    max-width: 100%;
}

/* Tablet */

@media (max-width: 1100px) {
    .recommendation-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
    }
}

/* Small Tablet */

@media (max-width: 800px) {
    .recommendation-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

/* Mobile */

@media (max-width: 600px) {
    .recommendation-grid {
        grid-template-columns: 1fr;
        gap: 32px;
    }

    .recommendation-card {
        padding-bottom: 24px;
        border-bottom: 1px solid #30303A;
    }

    .recommendation-title {
        font-size: 20px;
    }

    .recommendation-meta {
        font-size: 15px;
    }
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="brand">CINE MATCH</div>

""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent

@st.cache_data(ttl=3600)
def load_data(live=False):

    if live:

        return build_live_data(
            st.secrets["TMDB_TOKEN"],
            pages=2
        )

    movies = pd.read_csv(
        BASE_DIR / "movie_catalog.csv"
    )

    tfidf_matrix = load_npz(
        BASE_DIR / "tfidf_matrix.npz"
    )

    feature_names = np.load(
        BASE_DIR / "feature_names.npy",
        allow_pickle=False
    )

    return movies, tfidf_matrix, feature_names


required_files = [
    BASE_DIR / "movie_catalog.csv",
    BASE_DIR / "tfidf_matrix.npz",
    BASE_DIR / "feature_names.npy"
]

use_live = (
    os.getenv("CINEMATCH_LIVE") == "1"
    or not all(
        path.exists() for path in required_files
    )
)

try:

    with st.spinner("Loading movie database..."):

        movies, tfidf_matrix, feature_names = load_data(
            use_live
        )

except (requests.RequestException, ValueError, KeyError):

    st.error(
        "Unable to load the movie database. "
        "Please check the data source and API configuration."
    )

    st.stop()


assert len(movies) == tfidf_matrix.shape[0]

assert len(feature_names) == tfidf_matrix.shape[1]

if use_live:

    st.caption(
        f"Live TMDB Catalog · {len(movies)} movies"
    )

else:

    st.caption(
        f"Original Movie Catalog · {len(movies):,} movies"
    )

def recommend(movie_index, top_n=5):

    scores = cosine_similarity(
        tfidf_matrix[movie_index],
        tfidf_matrix
    ).flatten()

    similar_indices = np.argsort(
        -scores,
        kind='stable'
    )

    similar_indices = [
        i for i in similar_indices
        if i != movie_index
    ][:top_n]

    results = movies.iloc[similar_indices].copy()

    results['similarity'] = scores[similar_indices]

    return results
def explain_recommendation(
    movie_index,
    recommended_index,
    top_k=5
):

    original_vector = tfidf_matrix[movie_index]

    recommended_vector = tfidf_matrix[recommended_index]

    shared_features = original_vector.multiply(
        recommended_vector
    ).tocoo()

    shared_features.eliminate_zeros()

    sorted_indices = np.argsort(
        -shared_features.data,
        kind='stable'
    )[:top_k]

    keywords = [
        str(feature_names[shared_features.col[i]])
        for i in sorted_indices
    ]

    return keywords
@st.cache_data(ttl=3600)
def fetch_movie_details(movie_id):

    url = f"https://api.themoviedb.org/3/movie/{movie_id}"

    headers = {
        "Authorization": f"Bearer {st.secrets['TMDB_TOKEN']}",
        "accept": "application/json"
    }

    try:
        response = requests.get(
            url,
            headers=headers,
            timeout=10
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException:
        return {}


def fetch_poster(movie_id):

    data = fetch_movie_details(movie_id)

    poster_path = data.get("poster_path")

    if poster_path:
        return "https://image.tmdb.org/t/p/w500" + poster_path

    return None

selected_movie = st.selectbox(
    "Select your favorite movie",
    options=movies.index.tolist(),
    format_func=lambda i: (
        f"{movies.at[i, 'title']} "
        f"({str(movies.at[i, 'release_date'])[:4]})"
    )
)
selected = movies.iloc[selected_movie]

movie_id = int(selected['id'])

details = fetch_movie_details(movie_id)

poster = fetch_poster(movie_id)

genres = " · ".join(
    genre["name"]
    for genre in details.get("genres", [])
)

st.write("")

backdrop_path = details.get("backdrop_path")

background = (
    "linear-gradient(90deg, "
    "rgba(17,17,22,0.98), "
    "rgba(17,17,22,0.45))"
)

if backdrop_path:

    backdrop_url = (
        "https://image.tmdb.org/t/p/w1280"
        + quote(backdrop_path)
    )

    background += f", url('{backdrop_url}')"


title = escape(str(selected["title"]))

overview = escape(
    details.get("overview") or "Overview unavailable."
)

year = escape(str(selected["release_date"])[:4])

safe_genres = escape(genres)

rating = selected["vote_average"]

poster_html = (
    f'<img class="movie-hero-poster" src="{escape(poster)}" alt="Movie poster">'
    if poster else ""
)

st.html(
    f"""
<div class="movie-hero"
     style="background-image: {background};">

    {poster_html}

    <div class="movie-hero-content">

        <h1>{title}</h1>

        <div class="movie-meta">
            {year} · {safe_genres}
        </div>

        <div class="movie-rating">
            ★ {rating:.1f} / 10
        </div>

        <div class="movie-overview">
            {overview}
        </div>

    </div>

</div>
    """
)
st.link_button(
    "View Movie Details ↗",
    f"https://www.themoviedb.org/movie/{movie_id}"
)

st.divider()

top_n = st.slider(
    "Number of recommendations",
    min_value=3,
    max_value=10,
    value=5
)
if st.button(
    "Discover Movies",
    type="primary",
    width="stretch"
):

    with st.spinner("Finding similar movies..."):

        results = recommend(selected_movie, top_n)

        st.subheader("You May Also Like")

        cards = []

        for recommended_index, row in results.iterrows():

            movie_id = int(row["id"])

            poster = fetch_poster(movie_id)

            movie_title = escape(str(row["title"]))

            rating = float(row["vote_average"])

            similarity = float(
                np.clip(row["similarity"], 0, 1)
            )

            similarity_percent = similarity * 100

            keywords = explain_recommendation(
                selected_movie,
                recommended_index
            )

            keyword_html = "".join(
                f'<span class="keyword-tag">{escape(word)}</span>'
                for word in keywords
            )

            if not keywords:
                keyword_html = (
                    '<span class="recommendation-meta">'
                    'No shared keywords</span>'
                )

            if poster:
                poster_html = f"""
                    <img
                        class="recommendation-poster"
                        src="{escape(poster)}"
                        alt="{movie_title} poster"
                        loading="lazy"
                    >
                """
            else:
                poster_html = """
                    <div class="poster-placeholder">
                        Poster unavailable
                    </div>
                """

            card_html = f"""
            <div class="recommendation-card">

                {poster_html}

                <div class="recommendation-title">
                    {movie_title}
                </div>

                <div class="recommendation-meta">
                    ⭐ {rating:.1f} / 10
                </div>

                <div class="recommendation-meta">
                    Similarity: {similarity:.4f}
                </div>

                <div class="similarity-track"
                     role="progressbar"
                     aria-label="Cosine similarity"
                     aria-valuemin="0"
                     aria-valuemax="100"
                     aria-valuenow="{similarity_percent:.2f}">
                    <div
                        class="similarity-fill"
                        style="width: {similarity_percent:.2f}%;">
                    </div>
                </div>

                <div class="recommendation-meta">
                    Why this movie?
                </div>

                <div class="keyword-container">
                    {keyword_html}
                </div>

                <a
                    class="recommendation-link"
                    href="https://www.themoviedb.org/movie/{movie_id}"
                    target="_blank"
                    rel="noopener noreferrer">
                    View Details ↗
                </a>

            </div>
            """

            cards.append(card_html)

        st.html(
            '<div class="recommendation-grid">'
            + "".join(cards)
            + '</div>'
        )


st.divider()

st.markdown("""
<style>
.st-key-tmdb_credits [data-testid="stImage"] img {
    aspect-ratio: auto;
    object-fit: contain;
    border-radius: 0;
    transform: none !important;
}
</style>
""", unsafe_allow_html=True)

with st.container(key="tmdb_credits"):

    st.markdown("#### Credits")

    st.image(
        str(BASE_DIR / "assets" / "tmdb_logo.svg"),
        width=110
    )

    st.caption(
        "Movie data and images provided by The Movie Database (TMDB)."
    )

    st.caption(
        "This product uses the TMDB API but is not endorsed or certified by TMDB."
    )

    st.markdown(
        "[Visit TMDB ↗](https://www.themoviedb.org)"
    )