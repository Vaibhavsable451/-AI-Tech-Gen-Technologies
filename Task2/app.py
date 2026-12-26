import streamlit as st

from faq_data import FAQS
from faq_matcher import FAQMatcher


@st.cache_resource
def get_matcher() -> FAQMatcher:
    return FAQMatcher(FAQS)


st.set_page_config(
    page_title="Luma Help Desk",
    page_icon="💬",
    layout="centered",
)

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(ellipse at 50% 12%, #e9f3eb 0, #f6f8f7 44%);
        color: #26372f;
      }
      [data-testid="stHeader"] { background: transparent; }
      [data-testid="stMainBlockContainer"] { max-width: 860px; padding-top: 2rem; }
      .brand { color: #367e58; font-size: 1rem; font-weight: 700; }
      .eyebrow {
        margin-top: 3.25rem;
        color: #63816e;
        font-size: .7rem;
        font-weight: 700;
        letter-spacing: .16em;
        text-align: center;
      }
      .hero-title {
        margin: .7rem 0 .5rem;
        color: #23342d;
        font-size: clamp(2rem, 5vw, 2.8rem);
        font-weight: 700;
        letter-spacing: -.05em;
        line-height: 1.15;
        text-align: center;
      }
      .hero-title span { color: #5b9b6a; }
      .hero-copy {
        max-width: 35rem;
        margin: 0 auto 1.5rem;
        color: #7a8780;
        font-size: .92rem;
        line-height: 1.65;
        text-align: center;
      }
      [data-testid="stChatMessage"] {
        border: 1px solid #e8ede9;
        border-radius: 14px;
        background: rgba(255, 255, 255, .8);
      }
      [data-testid="stChatMessageContent"] { line-height: 1.6; }
      [data-testid="stChatInput"] {
        border-color: #dce6de;
        border-radius: 12px;
      }
      .footer-note {
        padding-top: 1.25rem;
        color: #98a49c;
        font-size: .73rem;
        text-align: center;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="brand">🌿 Luma Help Desk</div>', unsafe_allow_html=True)
st.markdown('<div class="eyebrow">HERE TO HELP</div>', unsafe_allow_html=True)
st.markdown(
    '<h1 class="hero-title">Questions? <span>We’ve got answers.</span></h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-copy">Ask about orders, shipping, returns, payments, or your account. '
    "I’ll find the closest answer in our FAQs.</p>",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.subheader("About this demo")
    st.write(
        "This sample chatbot uses NLTK to clean, tokenize, and stem text, then "
        "matches your question to a Luma Store FAQ with TF-IDF and cosine similarity."
    )
    st.caption("FAQ answers are sample content stored locally in this project.")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! I’m the Luma Store FAQ assistant. What can I help you with "
                    "today? You can ask about an order, shipping, returns, or payments."
                ),
            }
        ]
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hi! I’m the Luma Store FAQ assistant. What can I help you with "
                "today? You can ask about an order, shipping, returns, or payments."
            ),
        }
    ]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a question about Luma Store...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    match = get_matcher().find_match(prompt)
    if match is None:
        response = (
            "I couldn’t find a close match in these FAQs. Try asking about order "
            "tracking, shipping costs, returns, refunds, payments, or your account."
        )
        similarity_note = None
    else:
        response = f"**Closest FAQ: {match.question}**\n\n{match.answer}"
        similarity_note = f"FAQ similarity: {match.similarity:.0%}"

    st.session_state.messages.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)
        if similarity_note:
            st.caption(similarity_note)

with st.expander("Browse sample FAQs"):
    for faq in FAQS:
        st.markdown(f"**{faq['question']}**  \n{faq['answer']}")

st.markdown(
    '<div class="footer-note">Answers come from the sample FAQ dataset; no generative AI is used.</div>',
    unsafe_allow_html=True,
)
