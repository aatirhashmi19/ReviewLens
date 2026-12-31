import os
import json
from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from utils import clean_text, analyze, generate_report

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='ReviewLens', page_icon='🔎', layout='wide')
st.markdown('''<style>
.block-container {max-width: 1150px; padding-top: 2.5rem;}
[data-testid="stMetric"] {border: 1px solid #cbd5e144; border-radius: 12px; padding: 16px;}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    return joblib.load(ROOT / 'models/sentiment_pipeline.pkl')

@st.cache_data
def load_data():
    return pd.read_csv(ROOT / 'data/cleaned_reviews.csv')

metadata = json.loads((ROOT / 'models/metadata.json').read_text())
results = pd.read_csv(ROOT / 'data/model_results.csv')
with st.sidebar:
    st.title('ReviewLens.')
    st.caption('Customer feedback intelligence')
    page = st.radio('Navigate', ['Review Analyzer', 'Analytics Dashboard', 'About Project'])
    st.divider()
    st.caption('Optional Gemini integration')
    api_key = st.text_input('Gemini API key', type='password')
    if not api_key:
        api_key = os.getenv('GEMINI_API_KEY', '')
        if not api_key:
            try:
                api_key = st.secrets.get('GEMINI_API_KEY', '')
            except Exception:
                pass
    model_name = st.text_input('Gemini model', 'gemini-2.5-flash')
    st.caption('ML and LIME work without an API key. Generating a report sends the review and model results to Google.')

if page == 'Review Analyzer':
    st.title('Understand every review.')
    st.caption('Predict sentiment, explore word contributions and generate actionable insights.')
    review = st.text_area('Customer review', 'The dress looks beautiful but the fabric quality is terrible.', height=130, max_chars=5000)
    if st.button('Analyze review', type='primary'):
        if not clean_text(review):
            st.warning('Enter a valid review first.')
        else:
            try:
                with st.spinner('Analyzing sentiment and word contributions...'):
                    result = analyze(review, load_model())
                st.session_state.analysis = (review, result)
                st.session_state.pop('report', None)
            except Exception as exc:
                st.error(f'Analysis failed: {exc}')
    if 'analysis' in st.session_state and st.session_state.analysis[0] == review:
        result = st.session_state.analysis[1]
        a,b,c = st.columns(3)
        a.metric('Predicted sentiment', result['sentiment'])
        b.metric('Model probability', f"{result['confidence']:.1%}")
        c.metric('LIME local fidelity', f"{result['local_fidelity']:.2f}")
        if result['confidence'] < .6:
            st.info('Low model confidence: interpret this prediction cautiously. The 60% threshold is a display heuristic, not a calibrated rule.')
        left,right = st.columns(2)
        with left:
            st.subheader('Class probabilities')
            for name, prob in result['probabilities'].items():
                st.write(f'{name} · {prob:.1%}')
                st.progress(prob)
        with right:
            st.subheader('Why this prediction?')
            features = pd.DataFrame(result['features'], columns=['Word','Contribution']).sort_values('Contribution')
            features['Direction'] = features.Contribution.apply(lambda x: 'Supports class' if x >= 0 else 'Opposes class')
            fig = px.bar(features, x='Contribution', y='Word', color='Direction', orientation='h', color_discrete_map={'Supports class':'#0d9488','Opposes class':'#e76f51'})
            fig.update_layout(height=350, margin=dict(l=0,r=0,t=10,b=0), legend_title_text='')
            st.plotly_chart(fig, use_container_width=True)
        st.caption('LIME is a local approximation. Contributions support or oppose the predicted class, not necessarily positive sentiment.')
        st.divider()
        st.subheader('AI business insights')
        if st.button('Generate Gemini report', disabled=not bool(api_key)):
            try:
                with st.spinner('Generating report...'):
                    st.session_state.report = generate_report(review, result, api_key, model_name)
            except Exception as exc:
                st.error(f'Gemini request failed. Check your key, model access and quota. ({type(exc).__name__})')
        if not api_key:
            st.caption('Add a Gemini API key in the sidebar to enable reports.')
        if 'report' in st.session_state:
            st.markdown(st.session_state.report)
            st.download_button('Download report', st.session_state.report, 'reviewlens_report.md')
    elif 'analysis' in st.session_state:
        st.caption('Review changed. Analyze again to refresh the results.')
elif page == 'Analytics Dashboard':
    st.title('Customer review analytics')
    df = load_data()
    a,b,c = st.columns(3)
    a.metric('Reviews', f'{len(df):,}')
    b.metric('Average rating', f"{df.Rating.mean():.2f}/5")
    c.metric('Positive reviews', f"{(df.Sentiment == 'Positive').mean():.1%}")
    left,right = st.columns(2)
    with left:
        counts = df.Sentiment.value_counts().rename_axis('Sentiment').reset_index(name='Reviews')
        st.plotly_chart(px.pie(counts, names='Sentiment', values='Reviews', hole=.55, title='Sentiment distribution'), use_container_width=True)
    with right:
        counts = df.Rating.value_counts().sort_index().rename_axis('Rating').reset_index(name='Reviews')
        st.plotly_chart(px.bar(counts, x='Rating', y='Reviews', title='Rating distribution'), use_container_width=True)
    dept = pd.crosstab(df['Department Name'], df.Sentiment, normalize='index').mul(100).reset_index()
    st.plotly_chart(px.bar(dept, x='Department Name', y=['Negative','Neutral','Positive'], title='Sentiment share by department (%)'), use_container_width=True)
    st.subheader('Model comparison')
    st.dataframe(results.style.format({c:'{:.2%}' for c in results.columns if c != 'Model'}), hide_index=True, use_container_width=True)
    st.plotly_chart(px.bar(results, x='Model', y=['Accuracy','F1-Score'], barmode='group'), use_container_width=True)
    st.caption('Precision, recall and F1 are macro averages. These are development test results from the supplied notebook exports.')
else:
    st.title('About ReviewLens')
    st.write('A student NLP project combining sentiment classification, explainable AI and generative AI for e-commerce feedback.')
    st.subheader('Methodology')
    st.write('Clean reviews → stratified split → TF-IDF → Logistic Regression / Naive Bayes → cross-validation → LIME → optional Gemini report.')
    st.json(metadata)
    st.subheader('Limitations')
    st.markdown('''- Ratings are proxy sentiment labels, not manually annotated sentiment.
- The dataset is imbalanced and specific to clothing reviews.
- Short and mixed reviews may be misclassified; probabilities are not calibrated.
- LIME explanations are approximate and local.
- Gemini can produce unsupported claims; verify reports before acting.
- This project uses prompt-based LLM integration, not RAG.''')
    st.markdown('[Original dataset on Kaggle](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews)')
