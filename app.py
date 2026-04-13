import streamlit as st
import pickle
import pandas as pd
import requests
from sklearn.metrics.pairwise import cosine_similarity

# Page config
st.set_page_config(page_title="Movie Recommender", layout="wide")

# 🎨 Improved styling
st.markdown("""
<style>
.stApp {
    background-color: #0e1117;
    color: white;
}

/* Title */
.main-title {
    text-align: center;
    color: #E50914;
    font-size: 55px;
    font-weight: bold;
}

/* Subtitle */
.sub-text {
    text-align: center;
    font-size: 20px;
    color: #bbbbbb;
}

/* Button */
.stButton>button {
    background-color: #E50914;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    font-weight: bold;
}

/* Card effect */
.movie-card {
    background-color: #181818;
    padding: 10px;
    border-radius: 10px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# Load data
movies_dict = pickle.load(open('movies.pkl','rb'))
movies = pd.DataFrame(movies_dict)

indices = pickle.load(open('indices.pkl','rb'))
tfidf_matrix = pickle.load(open('tfidf_matrix.pkl','rb'))

# Poster fetch
def fetch_poster(movie_name):
    api_key = "d469d013fcefa9da1cf7213d4896dbd0"

    url = f"https://api.themoviedb.org/3/search/movie?api_key={api_key}&query={movie_name}"
    data = requests.get(url).json()

    if len(data['results']) == 0:
        return "https://via.placeholder.com/500x750?text=No+Image"

    movie_id = data['results'][0]['id']

    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}"
    data = requests.get(url).json()

    if data.get('poster_path'):
        return "https://image.tmdb.org/t/p/w500/" + data['poster_path']
    else:
        return "https://via.placeholder.com/500x750?text=No+Image"

# Recommendation
def recommend(movie):
    idx = indices[movie]
    similarity_scores = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()

    movies_list = sorted(list(enumerate(similarity_scores)),
                         reverse=True,
                         key=lambda x: x[1])[1:6]

    names, posters = [], []

    for i in movies_list:
        title = movies.iloc[i[0]].title
        names.append(title)
        posters.append(fetch_poster(title))

    return names, posters

# 🎬 HEADER
st.markdown('<div class="main-title">🎬 Movie Recommender</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-text">Find movies you’ll love instantly 🍿</div>', unsafe_allow_html=True)

st.write("")

# 🔍 Search bar centered
col1, col2, col3 = st.columns([1,2,1])
with col2:
    selected_movie = st.selectbox(
        "Search Movie",
        movies['title'].values
    )

st.write("")

# 🎯 Button centered
col1, col2, col3 = st.columns([1,1,1])
with col2:
    recommend_btn = st.button("🎯 Recommend")

# 🎥 Output
if recommend_btn:
    with st.spinner("Fetching recommendations... 🍿"):
        names, posters = recommend(selected_movie)

        st.markdown("---")
        st.subheader("✨ Recommended for you")

        cols = st.columns(5)

        for i in range(5):
            with cols[i]:
                st.image(posters[i])
                st.markdown(f"<div class='movie-card'><b>{names[i]}</b></div>", unsafe_allow_html=True)