import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from utils import extract_text_from_pdf
from rag_pipeline import create_rag_pipeline

st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="centered")

DEFAULT_LINKEDIN_URL = "https://www.linkedin.com/in/diwanshu-gangwar"
try:
    LINKEDIN_URL = st.secrets["linkedin_url"]
except (StreamlitSecretNotFoundError, KeyError):
    LINKEDIN_URL = DEFAULT_LINKEDIN_URL

st.markdown(
    """
    <style>
    .main .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
    }
    .section-gap {
        margin-top: 1rem;
    }
    .section-gap-lg {
        margin-top: 1.5rem;
    }
    .hero-wrap {
        margin: 0.75rem 0 1.5rem 0;
        padding: 1.5rem 1.25rem;
        border-radius: 16px;
        background: linear-gradient(135deg, #f7fafc 0%, #edf2f7 100%);
        border: 1px solid #e2e8f0;
    }
    .hero-title {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #1a202c;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        margin-top: 0.45rem;
        margin-bottom: 0;
        color: #4a5568;
        font-size: 1.02rem;
        line-height: 1.55;
    }
    .bottom-space {
        margin-top: 2.25rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero-wrap">
        <h1 class="hero-title">AI Resume Analyzer</h1>
        <p class="hero-subtitle">
            Upload your resume, ask targeted questions, and get practical improvement suggestions in one clean workflow.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, center, right = st.columns([1, 2.4, 1])

with center:
    with st.container(border=False):
        file = st.file_uploader("Upload Resume", type="pdf")

if file:
    text = extract_text_from_pdf(file)
    try:
        qa = create_rag_pipeline(text)
    except Exception as exc:
        st.error(f"Failed to initialize resume analyzer: {exc}")
        st.stop()

    with center:
        st.markdown("<div class='section-gap'></div>", unsafe_allow_html=True)
        with st.container(border=False):
            st.success("Resume processed!")

        st.markdown("<div class='section-gap'></div>", unsafe_allow_html=True)
        with st.container(border=False):
            query = st.text_input("Ask something about the resume")

            if query:
                try:
                    answer = qa(query)
                    st.write(answer)
                    if getattr(qa, "used_fallback", False):
                        st.warning("Gemini model was unavailable, so local fallback logic was used for this answer.")
                except Exception as exc:
                    st.error(f"Failed to answer query: {exc}")

        st.markdown("<div class='section-gap-lg'></div>", unsafe_allow_html=True)
        with st.container(border=False):
            action_col_1, action_col_2 = st.columns(2)

            with action_col_1:
                if st.button("Give Improvement Suggestions", use_container_width=True):
                    try:
                        st.write(qa("Give improvement suggestions for this resume"))
                        if getattr(qa, "used_fallback", False):
                            st.warning("Gemini model was unavailable, so local fallback logic was used for this answer.")
                    except Exception as exc:
                        st.error(f"Failed to generate suggestions: {exc}")

            with action_col_2:
                if st.button("Rate Resume", use_container_width=True):
                    try:
                        st.write(qa("Rate this resume out of 10 and explain"))
                        if getattr(qa, "used_fallback", False):
                            st.warning("Gemini model was unavailable, so local fallback logic was used for this answer.")
                    except Exception as exc:
                        st.error(f"Failed to rate resume: {exc}")

st.markdown("<div class='bottom-space'></div>", unsafe_allow_html=True)
with center:
    st.link_button("Connect with Dev.", LINKEDIN_URL, use_container_width=True)