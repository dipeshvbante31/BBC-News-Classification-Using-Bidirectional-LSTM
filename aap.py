
import streamlit as st
import numpy as np
import pickle
from pathlib import Path
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="BBC News Classifier | Dipesh Bante",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

MAX_LENGTH = 750
BASE_DIR = Path(__file__).resolve().parent


# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263247;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #f8fafc;
    margin-bottom: 5px;
}

.subtitle {
    color: #94a3b8;
    font-size: 16px;
    margin-bottom: 30px;
}

.section-card {
    background-color: #151f32;
    border: 1px solid #263750;
    border-radius: 14px;
    padding: 22px;
    margin-top: 15px;
    margin-bottom: 15px;
}

.prediction-label {
    color: #94a3b8;
    font-size: 14px;
    font-weight: 600;
}

.prediction-result {
    color: #38bdf8;
    font-size: 32px;
    font-weight: 800;
    margin-top: 8px;
}

.footer {
    text-align: center;
    color: #64748b;
    padding: 30px 0 10px 0;
    font-size: 13px;
}

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 45px;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# LOAD SAVED MODEL AND ARTIFACTS
# ---------------------------------

@st.cache_resource
def load_artifacts():

    model = load_model(
        BASE_DIR / "bbc_news_bilstm.keras"
    )

    with open(BASE_DIR / "tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    with open(BASE_DIR / "label_encoder.pkl", "rb") as file:
        label_encoder = pickle.load(file)

    return model, tokenizer, label_encoder


try:
    model, tokenizer, label_encoder = load_artifacts()

except Exception as error:
    st.error(
        "Unable to load the model files. "
        "Make sure all three saved files are in the project folder."
    )
    st.code(str(error))
    st.stop()


# ---------------------------------
# SIDEBAR
# ---------------------------------

with st.sidebar:

    st.markdown("## 📰 BBC Classifier")

    st.caption("AI-powered news categorization")

    st.divider()

    st.markdown("### Model Information")

    st.write("**Architecture:** Bidirectional LSTM")
    st.write("**Dataset:** BBC News")
    st.write("**Categories:** 5")
    st.write("**Max sequence length:** 750")

    st.divider()

    st.markdown("### News Categories")

    for category in label_encoder.classes_:
        st.write(f"• {category.title()}")

    st.divider()

    st.markdown("### Developer")

    st.markdown("**Dipesh Bante**")

    st.markdown(
        "[GitHub Profile](https://github.com/dipeshvbante31)"
    )

    st.caption("Computer Engineering | AI & ML")


# ---------------------------------
# MAIN INTERFACE
# ---------------------------------

st.markdown(
    '<div class="main-title">BBC News Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Classify news articles using a Bidirectional LSTM deep learning model.'
    '</div>',
    unsafe_allow_html=True
)


# ---------------------------------
# ARTICLE INPUT
# ---------------------------------

st.markdown("### 📝 Enter Your News Article")

with st.form("news_prediction_form"):

    article = st.text_area(
        "Paste your article below",
        height=250,
        placeholder="Paste a business, politics, sports, entertainment or technology news article here..."
    )

    submitted = st.form_submit_button(
        "🚀 Classify News Article",
        use_container_width=True
    )


# ---------------------------------
# PREDICTION
# ---------------------------------

if submitted:

    if not article.strip():

        st.warning("Please enter a news article first.")

    else:

        with st.spinner("Analysing your news article..."):

            # Convert article into token IDs
            sequence = tokenizer.texts_to_sequences([article])

            # Pad sequence to match model input
            padded_sequence = pad_sequences(
                sequence,
                maxlen=MAX_LENGTH,
                padding="post",
                truncating="post"
            )

            # Get prediction probabilities
            probabilities = model.predict(
                padded_sequence,
                verbose=0
            )[0]

            # Find category with highest probability
            predicted_index = int(np.argmax(probabilities))

            predicted_category = label_encoder.inverse_transform(
                [predicted_index]
            )[0]

            confidence = float(probabilities[predicted_index]) * 100


        # ---------------------------------
        # DISPLAY RESULT
        # ---------------------------------

        st.divider()

        st.markdown("## 🎯 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                f"""
                <div class="section-card">
                    <div class="prediction-label">
                        PREDICTED CATEGORY
                    </div>
                    <div class="prediction-result">
                        {predicted_category.title()}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            st.markdown(
                f"""
                <div class="section-card">
                    <div class="prediction-label">
                        MODEL CONFIDENCE
                    </div>
                    <div class="prediction-result">
                        {confidence:.2f}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


        # ---------------------------------
        # PROBABILITY BREAKDOWN
        # ---------------------------------

        st.markdown("### 📊 Category Probability Breakdown")

        sorted_indices = np.argsort(probabilities)[::-1]

        for index in sorted_indices:

            category = label_encoder.classes_[index]
            probability = float(probabilities[index])

            col1, col2 = st.columns([1, 5])

            with col1:
                st.write(f"**{category.title()}**")

            with col2:
                st.progress(probability)
                st.caption(f"{probability * 100:.2f}%")


        st.success(
            f"Article classified as {predicted_category.title()}!"
        )


# ---------------------------------
# FOOTER
# ---------------------------------

st.markdown(
    """
    <div class="footer">
        <hr>
        <p>
            Developed by <b>Dipesh Bante</b>
        </p>
        <p>
            © 2026 Dipesh Bante. All Rights Reserved.
        </p>
        <p>
            BBC News Classification using Bidirectional LSTM
        </p>
        <p>
            <a href="https://github.com/dipeshvbante31"
               target="_blank">
               GitHub: dipeshvbante31
            </a>
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
