"""NewsLens web app. Run locally with: streamlit run app/streamlit_app.py"""
import functools
import json
import re
import string
import unicodedata
from collections import Counter
from pathlib import Path

import keras.src.layers.preprocessing.index_lookup as index_lookup
import numpy as np
import streamlit as st
import tensorflow as tf

# Keras reads and writes its word list in the computer's default encoding, which fails on
# Windows for some characters. This makes it use UTF-8 everywhere.
index_lookup.open = functools.partial(open, encoding='utf-8')

APP = Path(__file__).parent
CARD = json.loads((APP / 'model' / 'model_card.json').read_text(encoding='utf-8'))
EXAMPLES = json.loads((APP / 'examples.json').read_text(encoding='utf-8'))
LENGTH = CARD['words_read']


@st.cache_resource(show_spinner='Loading the model...')
def load_model():
    model = tf.keras.models.load_model(APP / 'model' / 'model.keras')
    vocabulary = set(model.get_layer('text_vectorization').get_vocabulary()[2:])
    return model, vocabulary


# The next three functions match the ones in NewsLens_FakeNews.py. They are repeated
# here so that the app does not need MLflow or scikit-learn installed.
def normalize(value):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(value))).strip()


def standardize(text):
    text = normalize(text).translate(str.maketrans(string.ascii_uppercase, string.ascii_lowercase))
    return text.translate(str.maketrans('', '', string.punctuation))


def check_article(body, vocabulary, length):
    words = standardize(body).split()
    usable = [word for word in words if re.search('[a-z]', word)]
    if len(normalize(body)) > 100000:
        raise ValueError('The article is too long. Keep it under 100,000 characters.')
    if len(usable) < 30:
        raise ValueError('The article is too short. Paste at least 30 words.')
    if len(set(usable)) < 10 or max(Counter(usable).values()) / len(usable) > .25:
        raise ValueError('The text repeats the same words too much to judge.')
    known = sum(word in vocabulary for word in words[:length]) / len(words[:length])
    if known < .40:
        raise ValueError('The model does not know most of these words. Use an English news article.')
    return known


def use_example():
    choice = st.session_state.example
    st.session_state.article = next((e['body'] for e in EXAMPLES if e['title'] == choice), '')


st.set_page_config(page_title='NewsLens', page_icon='📰')
st.title('NewsLens')
st.write('Paste a news article to see whether its writing looks more like the reliable or the '
         'unreliable articles that our model learned from.')
st.info('This model judges **writing style**. It does not check facts, so a false story in calm '
        'newspaper language can still be scored as reliable.')

st.selectbox('Try an invented example, or paste your own below', [e['title'] for e in EXAMPLES],
             index=None, placeholder='Choose an example', key='example', on_change=use_example)
article = st.text_area('Article text (English, at least 30 words, without the headline)',
                       height=240, key='article')

if st.button('Check article', type='primary'):
    model, vocabulary = load_model()
    try:
        known = check_article(article, vocabulary, LENGTH)
    except ValueError as problem:
        st.warning(str(problem))
    else:
        score = float(np.asarray(model(tf.constant([normalize(article)]), training=False))[0, 0])
        unreliable = score >= CARD['threshold']
        st.subheader('Looks like the unreliable articles' if unreliable else 'Looks like the reliable articles')
        st.progress(score, text=f'Unreliable score: {score:.3f} (0 = reliable, 1 = unreliable)')
        count = len(standardize(article).split())
        left, right = st.columns(2)
        left.metric('Words read', f'{min(count, LENGTH)} of {count}')
        right.metric('Words the model knows', f'{known:.0%}')
        if count > LENGTH:
            st.caption(f'The model reads only the first {LENGTH} words.')

with st.expander('About the model'):
    metrics = CARD['test_metrics']
    st.write(f"A Keras CNN trained on the Kaggle Fake News dataset. On {CARD['test_articles']:,} test articles "
             f"kept separate from training, it reached {metrics['accuracy']:.1%} accuracy and an F1 score of "
             f"{metrics['f1']:.3f}. Expect lower accuracy on recent news.")
    for limit in CARD['limits']:
        st.write('- ' + limit)
st.caption('Mohamed Barakat and Ahmed Barakat, Durham College')
