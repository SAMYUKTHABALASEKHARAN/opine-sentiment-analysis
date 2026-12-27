
import html
import hashlib
from pathlib import Path

import streamlit as st
import pandas as pd
import joblib


# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="opiné | The Sentiment Studio",
    page_icon="✧",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent


# =========================================================
# 2. LOAD PROJECT FILES
# =========================================================

@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "opine_model.pkl")
    vectorizer = joblib.load(BASE_DIR / "opine_vectorizer.pkl")
    return model, vectorizer


@st.cache_data
def load_product_summary():
    data = pd.read_csv(
        BASE_DIR / "opine_product_summary.csv",
        encoding="utf-8"
    )

    for column in [
        "average_rating",
        "total_reviews",
        "Positive",
        "Neutral",
        "Negative"
    ]:
        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        ).fillna(0)

    return data


@st.cache_data
def load_review_dataset():
    # Explicitly load the original dataset.
    # encoding_errors handles the unusual character in the CSV.
    return pd.read_csv(
        BASE_DIR / "dataset.csv",
        encoding="cp1252",
        encoding_errors="replace",
        low_memory=False
    )


try:
    model, vectorizer = load_model()
    product_summary = load_product_summary()
    review_dataset = load_review_dataset()

except Exception as error:
    st.error(f"Unable to load the project files: {error}")
    st.info(
        "Make sure dataset.csv, opine_model.pkl, "
        "opine_vectorizer.pkl and opine_product_summary.csv "
        "are all in the same folder as opine.py."
    )
    st.stop()


# =========================================================
# 3. PREPARE DATA
# =========================================================

review_dataset = review_dataset.copy()

review_dataset["reviews.text"] = (
    review_dataset["reviews.text"]
    .fillna("")
    .astype(str)
)

review_dataset["reviews.rating"] = pd.to_numeric(
    review_dataset["reviews.rating"],
    errors="coerce"
)

review_dataset["Customer Sentiment"] = pd.cut(
    review_dataset["reviews.rating"],
    bins=[0, 2, 3, 5],
    labels=["Negative", "Neutral", "Positive"]
)

product_summary = product_summary.copy()

# Clean product names for display.
product_summary["display_name"] = (
    product_summary["name"]
    .fillna("Unnamed product")
    .astype(str)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

if "asins" not in product_summary.columns:
    product_summary["asins"] = ""


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def safe_text(value):
    """Escape text before inserting it into custom HTML."""
    if pd.isna(value):
        return ""
    return html.escape(str(value))


def clean_product_name(value):
    if pd.isna(value):
        return "Unnamed product"

    return " ".join(str(value).split()).strip(" ,")


def sentiment_badge(sentiment):
    styles = {
        "Positive": "positive",
        "Negative": "negative",
        "Neutral": "neutral"
    }

    style = styles.get(sentiment, "neutral")

    return (
        f'<span class="sentiment-badge {style}">'
        f'{safe_text(sentiment)}'
        f'</span>'
    )



def show_review_card(review, product="", brand="", rating=None,
                     sentiment=None, date=None):

    review_text = safe_text(review)
    product_text = safe_text(product)
    brand_text = safe_text(brand)

    rating_text = (
        f"★ {float(rating):.1f}/5"
        if pd.notna(rating)
        else "Customer review"
    )

    sentiment_html = (
        sentiment_badge(str(sentiment))
        if sentiment is not None and pd.notna(sentiment)
        else ""
    )

    details = []

    if product_text:
        details.append(product_text)

    if brand_text:
        details.append(brand_text)

    if date is not None and pd.notna(date):
        details.append(safe_text(date))

    detail_text = " · ".join(details)

    st.html(
        f"""
        <div class="review-card">
            <div class="review-card-top">
                <span class="review-rating">{rating_text}</span>
                {sentiment_html}
            </div>
            <p class="review-content">“{review_text}”</p>
            <div class="review-product">{detail_text}</div>
        </div>
        """
    )



def show_page_heading(eyebrow, heading, description):
    st.markdown(
        f"""
        <div class="page-intro">
            <div class="eyebrow">{safe_text(eyebrow)}</div>
            <h1>{safe_text(heading)}</h1>
            <p>{safe_text(description)}</p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 5. PINTEREST-INSPIRED DESIGN
# =========================================================

st.markdown(
    """
    <style>

    @import url(
        'https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600;700&display=swap'
    );

    :root {
        --background: #EDE5F5;
        --card: #FAF7FC;
        --card-alt: #F3ECF8;
        --lavender: #B9A2D0;
        --lavender-dark: #9277AE;
        --plum: #55405F;
        --muted: #887991;
        --border: #DED1E8;
        --mint: #DDEDE3;
        --rose: #F3E1E8;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(
                circle at 8% 5%,
                rgba(255,255,255,0.75),
                transparent 28%
            ),
            radial-gradient(
                circle at 95% 25%,
                rgba(215,195,233,0.35),
                transparent 30%
            ),
            var(--background);
        color: var(--plum);
    }

    .block-container {
    max-width: 1320px;
    padding-top: 3.5rem;
    padding-bottom: 4rem;
   }

   .brand-row {
    margin-top: 0.5rem;
    margin-bottom: 1.5rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Playfair Display', serif !important;
        color: var(--plum) !important;
    }

    p, label, span, div {
        color: inherit;
    }

    /* BRAND */

    .brand-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1.2rem;
    }

    .brand-name {
        font-family: 'Playfair Display', serif;
        font-size: 3.4rem;
        font-weight: 700;
        letter-spacing: -2px;
        color: var(--plum);
        line-height: 1;
    }

    .brand-dot {
        color: var(--lavender-dark);
    }

    .brand-tagline {
        font-size: 0.67rem;
        letter-spacing: 4px;
        font-weight: 700;
        color: var(--muted);
        margin-top: 8px;
    }

    .brand-side-note {
        color: var(--muted);
        font-size: 0.78rem;
        letter-spacing: 1px;
    }

    /* NAVIGATION */

    div[role="radiogroup"] {
        background: rgba(250,247,252,0.85);
        border: 1px solid var(--border);
        border-radius: 40px;
        padding: 7px;
        gap: 6px;
        width: fit-content;
    }

    div[role="radiogroup"] label {
        background: transparent;
        border-radius: 30px;
        padding: 8px 19px;
        color: var(--plum);
        font-weight: 600;
    }

    div[role="radiogroup"] label:has(input:checked) {
        background: var(--plum);
        color: white;
    }

    div[role="radiogroup"] label:has(input:checked) p {
        color: white !important;
    }

    /* PAGE INTRO */

    .page-intro {
        margin-top: 2rem;
        margin-bottom: 1.5rem;
    }

    .eyebrow {
        color: var(--lavender-dark);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-bottom: 9px;
    }

    .page-intro h1 {
        font-size: clamp(2.3rem, 5vw, 3.7rem);
        line-height: 1.08;
        margin: 0;
    }

    .page-intro p {
        color: var(--muted);
        font-size: 0.96rem;
        margin-top: 10px;
    }

    /* HOME HERO */

    .hero {
        background:
            linear-gradient(
                115deg,
                #FAF7FC 0%,
                #F1E8F7 55%,
                #E8DDF1 100%
            );
        border: 1px solid rgba(185,162,208,0.5);
        border-radius: 28px;
        padding: 35px 38px;
        margin: 1.3rem 0 1.5rem 0;
        position: relative;
        overflow: hidden;
    }

    .hero-kicker {
        color: var(--lavender-dark);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 3px;
        text-transform: uppercase;
    }

    .hero-title {
        font-family: 'Playfair Display', serif;
        font-size: clamp(2rem, 4vw, 3.3rem);
        line-height: 1.12;
        color: var(--plum);
        max-width: 650px;
        margin-top: 12px;
    }

    .hero-copy {
        color: #806F88;
        max-width: 560px;
        font-size: 0.95rem;
        line-height: 1.8;
        margin-top: 12px;
    }

    .hero-decoration {
        font-family: 'Playfair Display', serif;
        color: rgba(146,119,174,0.18);
        font-size: 8rem;
        position: absolute;
        right: 35px;
        top: 10px;
        line-height: 1;
    }

    /* METRICS */

    div[data-testid="stMetric"] {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 19px;
        padding: 19px 20px;
        box-shadow: 0 5px 18px rgba(85,64,95,0.035);
    }

    div[data-testid="stMetricLabel"] {
        color: var(--muted) !important;
        font-size: 0.8rem;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: var(--plum) !important;
        font-family: 'Playfair Display', serif;
        font-size: 1.8rem;
    }

    /* CARDS */

    .soft-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 22px;
        padding: 23px;
        margin: 10px 0;
        box-shadow: 0 6px 20px rgba(85,64,95,0.035);
    }

    .soft-card h3 {
        font-size: 1.35rem;
        margin: 0 0 8px 0;
    }

    .soft-card p {
        color: var(--muted);
        font-size: 0.88rem;
        line-height: 1.7;
    }

    .review-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 19px;
        padding: 20px 22px;
        margin: 11px 0;
        box-shadow: 0 5px 16px rgba(85,64,95,0.035);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .review-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 22px rgba(85,64,95,0.08);
    }

    .review-card-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 10px;
        flex-wrap: wrap;
    }

    .review-rating {
        color: #9277AE;
        font-weight: 700;
        font-size: 0.83rem;
    }

    .review-content {
        color: var(--plum);
        font-family: 'Playfair Display', serif;
        font-size: 1.12rem;
        line-height: 1.65;
        margin: 15px 0;
    }

    .review-product {
        color: var(--muted);
        font-size: 0.75rem;
        letter-spacing: 0.3px;
    }

    .sentiment-badge {
        padding: 5px 11px;
        border-radius: 30px;
        font-size: 0.7rem;
        font-weight: 700;
    }

    .positive {
        background: #DDEDE3;
        color: #47745B;
    }

    .negative {
        background: #F3E1E8;
        color: #A45E78;
    }

    .neutral {
        background: #EEE8F3;
        color: #806A91;
    }

    /* PRODUCT CARDS */

    .product-card {
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 23px;
        padding: 24px;
        min-height: 190px;
        margin-bottom: 12px;
        box-shadow: 0 5px 18px rgba(85,64,95,0.035);
    }

    .product-number {
        color: var(--lavender-dark);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 2px;
    }

    .product-name {
        font-family: 'Playfair Display', serif;
        font-size: 1.3rem;
        line-height: 1.35;
        color: var(--plum);
        margin: 12px 0;
    }

    .product-meta {
        color: var(--muted);
        font-size: 0.78rem;
    }

    /* INPUTS */

    .stTextInput input,
    .stTextArea textarea,
    .stSelectbox div[data-baseweb="select"] {
        background: #FAF7FC !important;
        border: 1px solid var(--border) !important;
        border-radius: 13px !important;
        color: var(--plum) !important;
    }

    .stTextArea textarea {
        padding: 14px;
    }

    .stButton button,
    .stDownloadButton button {
        background: var(--plum);
        color: white;
        border: 1px solid var(--plum);
        border-radius: 30px;
        padding: 0.65rem 1.5rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    .stButton button:hover,
    .stDownloadButton button:hover {
        background: var(--lavender-dark);
        border-color: var(--lavender-dark);
        color: white;
        transform: translateY(-2px);
    }

    .stProgress > div > div > div {
        background: var(--lavender-dark);
        border-radius: 20px;
    }

    div[data-testid="stFileUploader"] {
        background: var(--card);
        border: 1px dashed var(--lavender-dark);
        border-radius: 18px;
        padding: 15px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid var(--border);
        border-radius: 15px;
    }

    hr {
        border-color: var(--border);
        margin: 1.5rem 0;
    }

    .section-label {
        color: var(--lavender-dark);
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 2.5px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .footer {
        text-align: center;
        color: var(--muted);
        font-size: 0.73rem;
        letter-spacing: 2px;
        padding-top: 20px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =========================================================
# 6. BRAND HEADER AND NAVIGATION
# =========================================================

st.markdown(
    """
    <div class="brand-row">
        <div>
            <div class="brand-name">
                opiné<span class="brand-dot">.</span>
            </div>
            <div class="brand-tagline">THE SENTIMENT STUDIO</div>
        </div>
        <div class="brand-side-note">
            A little insight goes a long way ✧
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.radio(
    "Navigation",
    ["Home", "Explore", "Products", "Bulk Check"],
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation"
)

st.divider()


# =========================================================
# 7. HOME
# =========================================================

if page == "Home":

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">WELCOME TO OPINÉ</div>
            <div class="hero-title">
                Every review tells<br> a little story.
            </div>
            <div class="hero-copy">
                Discover customer opinions, explore product feedback
                and understand the sentiment behind every review.
                Your little corner of customer insights starts here.
            </div>
            <div class="hero-decoration">✧</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    total_reviews = len(review_dataset)

    total_products = product_summary["asins"].nunique()

    total_brands = (
        review_dataset["brand"].nunique()
        if "brand" in review_dataset.columns
        else 0
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric("Customer reviews", f"{total_reviews:,}")
    metric2.metric("Products", f"{total_products:,}")
    metric3.metric("Brands", f"{total_brands:,}")

    st.markdown("---")

    show_page_heading(
        "YOUR PERSONAL REVIEW SPACE",
        "The review analyzer",
        "Have a review in mind? Let's find out what it says."
    )

    review_input = st.text_area(
        "Your customer review",
        placeholder="Example: The product works perfectly and the quality is amazing...",
        height=135,
        key="home_review"
    )

    if st.button("Analyze my review ✧", key="home_analyze"):

        if review_input.strip():

            review_vector = vectorizer.transform([review_input])
            prediction = model.predict(review_vector)[0]

            recent = st.session_state.get(
                "recent_predictions",
                []
            )

            recent.insert(
                0,
                {
                    "Review": review_input,
                    "Prediction": prediction
                }
            )

            st.session_state.recent_predictions = recent[:5]

            st.session_state.last_prediction = prediction

        else:
            st.warning("Write a review before analyzing it.")

    if "last_prediction" in st.session_state:

        prediction = st.session_state.last_prediction

        if prediction == "Positive":
            st.success("✧ Positive sentiment detected!")
        else:
            st.warning("Negative sentiment detected.")

        st.markdown(
            f"""
            <div class="soft-card">
                <div class="section-label">ANALYSIS RESULT</div>
                <h3>{safe_text(prediction)} sentiment</h3>
                <p>
                    This is the sentiment predicted by the
                    trained machine learning model.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    recent = st.session_state.get("recent_predictions", [])

    if recent:

        st.markdown("---")

        show_page_heading(
            "YOUR ACTIVITY",
            "Recently analyzed",
            "Your latest review predictions."
        )

        for item in recent:

            show_review_card(
                item["Review"],
                sentiment=item["Prediction"]
            )


# =========================================================
# 8. EXPLORE REVIEWS
# =========================================================

elif page == "Explore":

    show_page_heading(
        "THE CUSTOMER VOICE",
        "Explore reviews",
        "Browse real customer experiences and discover what people think."
    )

    search = st.text_input(
        "Find something specific",
        placeholder="Search a product, keyword or review..."
    )

    filter1, filter2 = st.columns(2)

    sentiment_filter = filter1.selectbox(
        "Sentiment",
        ["All", "Positive", "Neutral", "Negative"]
    )

    if "brand" in review_dataset.columns:

        brands = sorted(
            review_dataset["brand"]
            .dropna()
            .astype(str)
            .unique()
        )

        brand_filter = filter2.selectbox(
            "Brand",
            ["All"] + brands
        )

    else:
        brand_filter = "All"

    filtered = review_dataset.copy()

    if search.strip():

        search_mask = (
            filtered["reviews.text"].str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
        )

        if "name" in filtered.columns:

            name_mask = (
                filtered["name"]
                .fillna("")
                .astype(str)
                .str.contains(
                    search,
                    case=False,
                    na=False,
                    regex=False
                )
            )

            search_mask = search_mask | name_mask

        filtered = filtered[search_mask]

    if sentiment_filter != "All":

        filtered = filtered[
            filtered["Customer Sentiment"] == sentiment_filter
        ]

    if brand_filter != "All":

        filtered = filtered[
            filtered["brand"].astype(str) == brand_filter
        ]

    st.markdown("---")

    st.markdown(
        f'<div class="section-label">{len(filtered):,} MATCHING REVIEWS</div>',
        unsafe_allow_html=True
    )

    if filtered.empty:

        st.info("No reviews found. Try changing your search or filters.")

    else:

        st.caption("Showing up to 30 reviews at a time.")

        for _, row in filtered.head(30).iterrows():

            product_name = (
                clean_product_name(row["name"])
                if "name" in row.index
                else ""
            )

            brand_name = (
                row["brand"]
                if "brand" in row.index
                else ""
            )

            review_date = (
                row["reviews.date"]
                if "reviews.date" in row.index
                else None
            )

            show_review_card(
                review=row["reviews.text"],
                product=product_name,
                brand=brand_name,
                rating=row["reviews.rating"],
                sentiment=row["Customer Sentiment"],
                date=review_date
            )


# =========================================================
# 9. PRODUCTS
# =========================================================

elif page == "Products":

    show_page_heading(
        "A CLOSER LOOK",
        "Product stories",
        "Explore ratings and customer feedback for products in the collection."
    )

    product_options = []

    for index, row in product_summary.iterrows():

        name = clean_product_name(row["display_name"])
        asin = str(row["asins"]).strip()

        label = f"{name} · {asin}" if asin else name

        product_options.append((label, index))

    selected_label = st.selectbox(
        "Choose a product",
        [item[0] for item in product_options]
    )

    selected_index = dict(product_options)[selected_label]

    product = product_summary.loc[selected_index]

    product_name = clean_product_name(product["display_name"])

    average_rating = float(product["average_rating"])
    total = int(product["total_reviews"])

    positive = int(product["Positive"])
    neutral = int(product["Neutral"])
    negative = int(product["Negative"])

    st.markdown(
        f"""
        <div class="product-card">
            <div class="product-number">PRODUCT SPOTLIGHT ✧</div>
            <div class="product-name">{safe_text(product_name)}</div>
            <div class="product-meta">
                A closer look at what customers have to say.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Average rating", f"{average_rating:.2f} / 5")
    col2.metric("Total reviews", f"{total:,}")
    col3.metric("Positive reviews", f"{positive:,}")

    st.markdown("---")

    show_page_heading(
        "THE FEEDBACK BREAKDOWN",
        "What customers are saying",
        "A rating-based view of customer feedback."
    )

    sentiment1, sentiment2, sentiment3 = st.columns(3)

    sentiment1.metric("Positive ✧", f"{positive:,}")
    sentiment2.metric("Neutral ◇", f"{neutral:,}")
    sentiment3.metric("Negative ♡", f"{negative:,}")

    if total > 0:

        st.markdown("### Feedback distribution")

        positive_pct = positive / total
        neutral_pct = neutral / total
        negative_pct = negative / total

        st.write(f"Positive · {positive_pct * 100:.1f}%")
        st.progress(positive_pct)

        st.write(f"Neutral · {neutral_pct * 100:.1f}%")
        st.progress(neutral_pct)

        st.write(f"Negative · {negative_pct * 100:.1f}%")
        st.progress(negative_pct)

    # Reviews belonging to the selected product.
    if "name" in review_dataset.columns:

        st.markdown("---")

        show_page_heading(
            "FROM THE CUSTOMERS",
            "Reviews for this product",
            "Read the experiences behind the ratings."
        )

        product_reviews = review_dataset[
            review_dataset["name"].apply(clean_product_name)
            == product_name
        ].copy()

        feedback_filter = st.selectbox(
            "Filter these reviews",
            ["All", "Positive", "Neutral", "Negative"],
            key="product_review_filter"
        )

        if feedback_filter != "All":

            product_reviews = product_reviews[
                product_reviews["Customer Sentiment"] == feedback_filter
            ]

        st.caption(
            f"{len(product_reviews):,} matching customer reviews"
        )

        if product_reviews.empty:

            st.info("No reviews match this filter.")

        else:

            for _, row in product_reviews.head(20).iterrows():

                show_review_card(
                    review=row["reviews.text"],
                    product=product_name,
                    rating=row["reviews.rating"],
                    sentiment=row["Customer Sentiment"]
                )

            if len(product_reviews) > 20:
                st.caption("Showing the first 20 matching reviews.")

    st.markdown(
        """
        <div class="soft-card">
            <div class="section-label">A NOTE ON THE DATA</div>
            <p>
                Product feedback categories are based on original
                customer star ratings: 1–2 stars are Negative,
                3 stars are Neutral, and 4–5 stars are Positive.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# 10. BULK REVIEW CHECK
# =========================================================

elif page == "Bulk Check":

    show_page_heading(
        "A LITTLE MORE EFFICIENT",
        "Bulk review check",
        "Have multiple reviews? Analyze them together in one go."
    )

    st.markdown(
        """
        <div class="soft-card">
            <h3>Bring your reviews along.</h3>
            <p>
                Upload a CSV file containing a review column.
                Opinè will classify each valid review as Positive
                or Negative and prepare a downloadable results file.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose your CSV file",
        type=["csv"],
        key="bulk_upload"
    )

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()
        file_signature = hashlib.md5(file_bytes).hexdigest()

        try:

            bulk_data = pd.read_csv(
                uploaded_file,
                encoding="utf-8",
                encoding_errors="replace"
            )

            possible_columns = [
                "review",
                "reviews.text",
                "text"
            ]

            review_column = next(
                (
                    column
                    for column in possible_columns
                    if column in bulk_data.columns
                ),
                None
            )

            if review_column is None:

                st.error(
                    "I couldn't find a review column. "
                    "Please use a column named review, "
                    "reviews.text or text."
                )

            else:

                st.success(
                    f"File loaded successfully · "
                    f"{len(bulk_data):,} rows found."
                )

                valid_mask = (
                    bulk_data[review_column]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                    .ne("")
                )

                valid_reviews = bulk_data.loc[valid_mask].copy()

                st.caption(
                    f"{len(valid_reviews):,} non-empty reviews ready to analyze."
                )

                if valid_reviews.empty:

                    st.warning("There are no valid reviews in this file.")

                else:

                    if st.button(
                        "Analyze all reviews ✧",
                        key="bulk_analyze"
                    ):

                        review_texts = (
                            valid_reviews[review_column]
                            .fillna("")
                            .astype(str)
                        )

                        review_vectors = vectorizer.transform(
                            review_texts
                        )

                        predictions = model.predict(review_vectors)

                        results = valid_reviews.copy()

                        results["Predicted Sentiment"] = predictions

                        st.session_state.bulk_results = results
                        st.session_state.bulk_signature = file_signature

                    # Only display results for the currently uploaded file.
                    if (
                        st.session_state.get("bulk_signature")
                        == file_signature
                        and "bulk_results" in st.session_state
                    ):

                        results = st.session_state.bulk_results

                        positive_count = int(
                            (results["Predicted Sentiment"] == "Positive").sum()
                        )

                        negative_count = int(
                            (results["Predicted Sentiment"] == "Negative").sum()
                        )

                        st.markdown("---")

                        result1, result2, result3 = st.columns(3)

                        result1.metric(
                            "Reviews analyzed",
                            f"{len(results):,}"
                        )

                        result2.metric(
                            "Positive",
                            f"{positive_count:,}"
                        )

                        result3.metric(
                            "Negative",
                            f"{negative_count:,}"
                        )

                        show_page_heading(
                            "YOUR RESULTS",
                            "The review breakdown",
                            "Here are the predictions for your uploaded reviews."
                        )

                        st.dataframe(
                            results,
                            use_container_width=True,
                            hide_index=True
                        )

                        csv_output = results.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            "Download results ✧",
                            data=csv_output,
                            file_name="opine_bulk_results.csv",
                            mime="text/csv"
                        )

        except Exception as error:

            st.error(f"Unable to process the uploaded file: {error}")


# =========================================================
# 11. FOOTER
# =========================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        OPINÉ · THE SENTIMENT STUDIO
        <br><br>
        MADE TO UNDERSTAND THE VOICE OF CUSTOMERS ✧
    </div>
    """,
    unsafe_allow_html=True
)

