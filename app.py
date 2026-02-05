import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# =================================================
# PAGE CONFIG
# =================================================
st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="📚",
    layout="wide"
)

# =================================================
# HEADER
# =================================================
st.markdown(
    """
    <h1 style="text-align:center;">📚 Book Recommendation System</h1>
    <p style="text-align:center; font-size:18px;">
    Book recommendations using Collaborative Filtering
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# =================================================
# FILE PATHS
# =================================================
USERS_PATH = r"C:\Users\Friends\Downloads\Users.csv"
BOOKS_PATH = r"C:\Users\Friends\Downloads\Books.csv"
RATINGS_PATH = r"C:\Users\Friends\Downloads\Ratings.csv"

# =================================================
# LOAD DATA (ENCODING FIX)
# =================================================
@st.cache_data
def load_data():
    users = pd.read_csv(USERS_PATH, encoding="latin-1")
    books = pd.read_csv(BOOKS_PATH, encoding="latin-1")
    ratings = pd.read_csv(RATINGS_PATH, encoding="latin-1")
    return users, books, ratings

users, books, ratings = load_data()

# =================================================
# PREPROCESS & FEATURE ENGINEERING
# =================================================
@st.cache_data
def preprocess_data(books, ratings):
    data = ratings.merge(books, on="ISBN")

    # Remove implicit ratings
    data = data[data["Book-Rating"] > 0]

    # 🔽 SAFE THRESHOLDS (IMPORTANT)
    user_counts = data["User-ID"].value_counts()
    active_users = user_counts[user_counts >= 10].index
    data = data[data["User-ID"].isin(active_users)]

    book_counts = data["Book-Title"].value_counts()
    popular_books = book_counts[book_counts >= 10].index
    data = data[data["Book-Title"].isin(popular_books)]

    # Pivot Table
    pt = data.pivot_table(
        index="Book-Title",
        columns="User-ID",
        values="Book-Rating"
    ).fillna(0)

    # 🚨 GUARD CHECK
    if pt.shape[0] == 0 or pt.shape[1] == 0:
        return None, None

    similarity_scores = cosine_similarity(pt)

    return pt, similarity_scores

pt, similarity_scores = preprocess_data(books, ratings)

# =================================================
# HANDLE EMPTY DATA SAFELY
# =================================================
if pt is None:
    st.error("⚠️ Not enough data after filtering to generate recommendations.")
    st.stop()

# =================================================
# RECOMMENDATION FUNCTION
# =================================================
def recommend(book_name, top_n=5):
    if book_name not in pt.index:
        return []

    index = pt.index.get_loc(book_name)

    similar_items = sorted(
        enumerate(similarity_scores[index]),
        key=lambda x: x[1],
        reverse=True
    )[1:top_n + 1]

    recommendations = []

    for i, score in similar_items:
        title = pt.index[i]
        info = books[books["Book-Title"] == title].drop_duplicates("Book-Title")

        if info.empty:
            continue

        recommendations.append({
            "Title": info.iloc[0]["Book-Title"],
            "Author": info.iloc[0]["Book-Author"],
            "Year": info.iloc[0]["Year-Of-Publication"],
            "Publisher": info.iloc[0]["Publisher"],
            "Image": info.iloc[0]["Image-URL-M"]
        })

    return recommendations

# =================================================
# UI
# =================================================
st.subheader("🔍 Select a Book")

book_list = sorted(pt.index.unique())

selected_book = st.selectbox(
    "Search and select a book title",
    book_list
)

if st.button("📖 Recommend Books"):
    results = recommend(selected_book)

    if results:
        st.subheader("✅ Recommended Books")
        cols = st.columns(len(results))

        for col, book in zip(cols, results):
            with col:
                st.image(book["Image"], use_container_width=True)
                st.markdown(f"**{book['Title']}**")
                st.caption(f"✍️ {book['Author']}")
                st.caption(f"📅 {book['Year']}")
                st.caption(f"🏢 {book['Publisher']}")
    else:
        st.warning("No recommendations found.")

# =================================================
# FOOTER
# =================================================
st.divider()
st.markdown(
    """
    **Project:** P-621 – Book Recommendation System  
    **Dataset:** Book-Crossing Dataset  
    **Technique:** Collaborative Filtering  
    **Similarity Metric:** Cosine Similarity  
    **Deployment:** Streamlit  
    """
)
