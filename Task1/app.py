import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import streamlit as st


LANGUAGES = {
    "English": "en",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Italian": "it",
    "Portuguese": "pt",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese (Simplified)": "zh-CN",
    "Arabic": "ar",
    "Hindi": "hi",
    "Russian": "ru",
    "Dutch": "nl",
    "Swedish": "sv",
    "Turkish": "tr",
}


def translate_text(text: str, source: str, target: str) -> str:
    query = urlencode({"q": text, "langpair": f"{source}|{target}"})
    request = Request(
        f"https://api.mymemory.translated.net/get?{query}",
        headers={"User-Agent": "LinguaTranslator/1.0"},
    )

    try:
        with urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise RuntimeError(f"Translation service returned HTTP {error.code}.") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError("Could not reach the translation service. Check your connection and try again.") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("The translation service returned an unreadable response.") from error

    if not isinstance(data, dict):
        raise RuntimeError("The translation service returned an unreadable response.")

    if data.get("responseStatus") != 200:
        detail = data.get("responseDetails") or "The translation service could not translate this text."
        raise RuntimeError(detail)

    response_data = data.get("responseData")
    if not isinstance(response_data, dict):
        raise RuntimeError("The translation service returned an empty translation.")

    translated_text = response_data.get("translatedText")
    if not isinstance(translated_text, str) or not translated_text:
        raise RuntimeError("The translation service returned an empty translation.")

    return translated_text


st.set_page_config(
    page_title="Lingua — Language Translator",
    page_icon="🌿",
    layout="centered",
)

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(ellipse at 50% 17%, #e9f3eb 0, #f6f8f7 42%);
        color: #26372f;
      }
      [data-testid="stHeader"] { background: transparent; }
      [data-testid="stMainBlockContainer"] { max-width: 900px; padding-top: 2rem; }
      .brand {
        color: #367e58;
        font-size: 1rem;
        font-weight: 700;
        letter-spacing: .02em;
      }
      .eyebrow {
        margin-top: 3.5rem;
        color: #63816e;
        font-size: .7rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-align: center;
      }
      .hero-title {
        margin: .75rem 0 .6rem;
        color: #23342d;
        font-size: clamp(2rem, 5vw, 3rem);
        font-weight: 700;
        letter-spacing: -.055em;
        line-height: 1.15;
        text-align: center;
      }
      .hero-title span { color: #5b9b6a; }
      .hero-copy {
        max-width: 34rem;
        margin: 0 auto 2rem;
        color: #7a8780;
        font-size: .95rem;
        line-height: 1.65;
        text-align: center;
      }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        border-color: #e7ebe8;
        border-radius: 16px;
        background: rgba(255, 255, 255, .94);
        box-shadow: 0 16px 44px rgba(48, 73, 57, .07);
      }
      div.stButton > button[kind="primary"] {
        border: 0;
        border-radius: 9px;
        background: #438357;
        font-weight: 700;
      }
      div.stButton > button[kind="primary"]:hover {
        background: #36754a;
      }
      .privacy-note {
        color: #8d9991;
        font-size: .75rem;
      }
      .footer-note {
        padding-top: 1.5rem;
        color: #a0aaa3;
        font-size: .75rem;
        text-align: center;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="brand">🌿 lingua.</div>', unsafe_allow_html=True)
st.markdown('<div class="eyebrow">YOUR WORDS, ANYWHERE</div>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="hero-title">Say it in <span>another language.</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-copy">A little help crossing language barriers. Type something in and let’s find the right words.</p>',
    unsafe_allow_html=True,
)

if "source_language" not in st.session_state:
    st.session_state.source_language = "English"
if "target_language" not in st.session_state:
    st.session_state.target_language = "Spanish"

with st.container(border=True):
    source_column, swap_column, target_column = st.columns([1, 0.2, 1])
    with source_column:
        source_language = st.selectbox(
            "FROM",
            options=LANGUAGES,
            key="source_language",
        )
    with swap_column:
        st.write("")
        if st.button("⇄", help="Swap languages", use_container_width=True):
            st.session_state.source_language, st.session_state.target_language = (
                st.session_state.target_language,
                st.session_state.source_language,
            )
            st.session_state.translation = None
            st.rerun()
    with target_column:
        target_language = st.selectbox(
            "TO",
            options=LANGUAGES,
            key="target_language",
        )

    source_text = st.text_area(
        "Your text",
        placeholder="Write something to translate...",
        max_chars=5000,
        height=160,
        key="source_text",
    )
    st.caption(f"{len(source_text):,} / 5,000 characters")

    if st.button("Translate  →", type="primary", use_container_width=True):
        if not source_text.strip():
            st.session_state.translation = None
            st.error("Enter some text to translate.")
        elif source_language == target_language:
            st.session_state.translation = None
            st.error("Choose two different languages.")
        else:
            with st.spinner("Finding the right words..."):
                try:
                    result = translate_text(
                        source_text.strip(),
                        LANGUAGES[source_language],
                        LANGUAGES[target_language],
                    )
                except RuntimeError as error:
                    st.session_state.translation = None
                    st.error(str(error))
                else:
                    st.session_state.translation = (
                        source_text.strip(),
                        source_language,
                        target_language,
                        result,
                    )

    translation = st.session_state.get("translation")
    if (
        translation
        and translation[:3] == (source_text.strip(), source_language, target_language)
    ):
        st.markdown("**Translation**")
        st.text_area(
            "Translated text",
            value=translation[3],
            height=160,
            disabled=True,
            label_visibility="collapsed",
        )
        st.success("Translation complete")
    else:
        st.markdown("**Translation**")
        st.text_area(
            "Translated text",
            value="Your translation will appear here.",
            height=160,
            disabled=True,
            label_visibility="collapsed",
        )

    st.markdown(
        '<p class="privacy-note">Your text is sent securely to MyMemory for translation.</p>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="footer-note">Words connect us. &nbsp;·&nbsp; Powered by MyMemory</div>',
    unsafe_allow_html=True,
)
