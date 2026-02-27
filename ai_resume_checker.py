import streamlit as st
import pdfplumber
import re
import nltk
from nltk.corpus import stopwords
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# --- 1. SETUP & CACHING ---
@st.cache_resource
def load_essentials():
    # Download stopwords
    nltk.download('stopwords')
    stop_words = set(stopwords.words('english'))
    # Load SBERT model
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return stop_words, model

stop_words, model = load_essentials()

# --- 2. LOGIC FUNCTIONS ---

def preprocess_text(text):
    """Clean the text: lowercase, remove links, emails, and special characters."""
    text = text.lower()
    text = re.sub(r'http\S+\s*', ' ', text)
    text = re.sub(r'\S*@\S*\s?', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()
    cleaned_words = [w for w in words if w not in stop_words]
    return " ".join(cleaned_words)

def get_skills(text):
    """Match text against a predefined database of skills."""
    SKILL_DB = [
        'python', 'django', 'flask', 'react', 'postgresql', 'sql', 'machine learning', 'nlp',
        'bert', 'fastapi', 'docker', 'kubernetes', 'aws', 'java', 'c++', 'git', 'tensorflow',
        'pytorch', 'pandas', 'numpy', 'scikit-learn', 'rest api'
    ]
    found_skills = set()
    for skill in SKILL_DB:
        if re.search(r'\b' + re.escape(skill) + r'\b', text.lower()):
            found_skills.add(skill)
    return found_skills

def get_important_keywords(text, top_n=10):
    """Extract top keywords using TF-IDF."""
    try:
        tfidf = TfidfVectorizer(stop_words='english')
        matrix = tfidf.fit_transform([text])
        feature_names = tfidf.get_feature_names_out()
        scores = matrix.toarray()[0]
        sorted_keywords = [feature_names[i] for i in scores.argsort()[::-1]]
        return sorted_keywords[:top_n]
    except:
        return []

# --- 3. STREAMLIT UI ---

st.set_page_config(page_title="AI Resume Checker", page_icon="📄")
st.title("🎯 AI Resume Screening & Matcher")
st.markdown("Rank resumes against Job Descriptions using Semantic AI.")

# Sidebar for Inputs
with st.sidebar:
    st.header("Input Data")
    uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf")
    jd_raw = st.text_area("Paste Job Description", height=300)

if st.button("Analyze Match"):
    if uploaded_file and jd_raw:
        with st.spinner("Processing documents..."):
            # A. Extract text from PDF
            with pdfplumber.open(uploaded_file) as pdf:
                resume_raw = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        resume_raw += page_text + " "
            
            # B. Preprocess both texts
            clean_resume = preprocess_text(resume_raw)
            clean_jd = preprocess_text(jd_raw)

            # C. SBERT Vectorization & Cosine Similarity
            resume_vec = model.encode([clean_resume])
            jd_vec = model.encode([clean_jd])
            score = cosine_similarity(resume_vec, jd_vec)[0][0]
            # Change this part in your code:
            match_percentage = round(float(score) * 100, 2) # Added float() here

            # D. Skill & Keyword Analysis
            resume_skills = get_skills(clean_resume)
            jd_skills = get_skills(clean_jd)
            matched_skills = resume_skills.intersection(jd_skills)
            missing_skills = jd_skills - resume_skills
            top_keywords = get_important_keywords(clean_jd)

            # --- DISPLAY RESULTS ---
            st.divider()
            
            # 1. Main Score
            col1, col2 = st.columns([1, 1])
            with col1:
                st.metric("Overall Match Score", f"{match_percentage}%")
            with col2:
                if match_percentage >= 70:
                    st.success("Strong Match")
                elif match_percentage >= 40:
                    st.warning("Potential Match")
                else:
                    st.error("Low Match")

            # 2. Progress Bar
            st.progress(float(match_percentage) / 100)
            # 3. Detailed Analysis
            tab1, tab2 = st.tabs(["Skill Analysis", "JD Keywords"])
            
            with tab1:
                st.subheader("✅ Matched Skills")
                st.write(", ".join(matched_skills) if matched_skills else "No direct tech skill matches found.")
                
                st.subheader("❌ Missing Skills")
                st.write(", ".join(missing_skills) if missing_skills else "No major skill gaps identified from DB.")
            
            with tab2:
                st.subheader("📌 Key Terms in JD")
                st.write(", ".join(top_keywords))

    else:
        st.info("Please upload a resume and provide a job description to start.")