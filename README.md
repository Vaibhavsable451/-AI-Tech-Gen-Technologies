<div align="center">

# 🤖 AI Projects Portfolio

### Four hands-on projects: Language • Chat • Music • Vision

**AI Tech Gen Technologies** | [aitechgentechnologies.com](https://aitechgentechnologies.com)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-Vision-5C3EE8?logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-FF6F00?logo=tensorflow&logoColor=white)

</div>

---

## 📌 Projects

| # | Project | What it does | Tech |
|---|---------|--------------|------|
| 1 | 🌍 [Language Translation Tool](#-task-1-language-translation-tool) | Translates text between languages | Translation API, Streamlit |
| 2 | 💬 [FAQ Chatbot](#-task-2-faq-chatbot) | Answers questions from a FAQ list | NLTK/spaCy, scikit-learn |
| 3 | 🎵 [AI Music Generation](#-task-3-ai-music-generation) | Composes new MIDI music | music21, LSTM |
| 4 | 🎯 [Object Detection & Tracking](#-task-4-object-detection-and-tracking) | Detects and tracks objects live | OpenCV, YOLO, SORT |

---

## 🌍 Task 1: Language Translation Tool

- 📝 Enter text and pick source and target languages
- 🔗 Send it to the Google Translate or Microsoft Translator API
- ✨ Show the translation clearly on screen
- 📋 *Optional:* copy button and text-to-speech

**Flow:** `User Input → Translation API → Translated Text`

## 💬 Task 2: FAQ Chatbot

- 📚 Collect FAQs on a topic or product
- 🧹 Tokenize and clean text with NLTK or spaCy
- 🧠 Match questions using cosine similarity or intent matching
- 🖥️ Reply with the best answer (*optional:* chat UI)

**Flow:** `Question → Preprocess → Similarity Match → Answer`

## 🎵 Task 3: AI Music Generation

- 🎼 Collect MIDI data (classical, jazz, etc.)
- 🔢 Convert it to note sequences with `music21`
- 🏗️ Build and train an LSTM or GAN model
- 🔊 Generate new music and save it as MIDI or audio

**Flow:** `MIDI → Notes → Train Model → Generate → Play`

## 🎯 Task 4: Object Detection and Tracking

- 📹 Read video from a webcam or file using OpenCV
- 🔍 Detect objects with YOLO or Faster R-CNN
- 🆔 Track them with SORT or Deep SORT
- 📺 Show boxes, labels and tracking IDs in real time

**Flow:** `Video → Detect → Track → Display`

---

## 📂 Suggested Structure

```
ai-projects/
├── task1_translator/app.py
├── task2_faq_chatbot/app.py
├── task3_music_generation/train.py, generate.py
├── task4_object_tracking/track.py
├── requirements.txt
└── README.md
```

## ⚙️ Setup

```bash
git clone <your-repo-url>
cd ai-projects
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**requirements.txt**

```
streamlit
requests
gTTS
nltk
spacy
scikit-learn
music21
tensorflow
opencv-python
ultralytics
```

SORT / Deep SORT needs its own package or source code. Ultralytics also has built-in trackers (ByteTrack, BoT-SORT) as alternatives.

## ▶️ Run

```bash
streamlit run task1_translator/app.py
streamlit run task2_faq_chatbot/app.py
python task3_music_generation/train.py
python task3_music_generation/generate.py
python task4_object_tracking/track.py
```

🔐 Keep API keys in environment variables and never commit them.

---

<div align="center">

⭐ **If you like this project, give it a star!** ⭐

</div>
