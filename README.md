# Yuto-kun

**An AI VTuber that talks with me in real time, sees my screen, and remembers our conversations.**

Inspired by Neuro-sama. Yuto listens through my mic, watches what I'm doing on screen, replies out loud with an animated Live2D avatar in VTube Studio, and builds long-term memories of our chats in a vector database.

## Why I built it

I just really wanted a little AI anime buddy that would hang out with me while I play games or watch things, react to what's on my screen, throw snarky lines at me, and remember things we've done together. I learned Python specifically just to build this, and I spent about a month on it, spending at least 12 hours a day on it, cause I really wanted my AI buddy 🥺.

## Demo
I made little "home videos" to document his growth as I worked on him.

https://github.com/user-attachments/assets/d15c89d5-ac44-44cf-8a03-aec4f36aef22

---

## What it does

- **Real-time voice conversation.** Voice-activated recording streams to Google Cloud Speech-to-Text. Yuto replies with Gemini 2.0 Flash and speaks with Azure Text-to-Speech.
- **Live subtitles.** Word-boundary callbacks from the TTS engine write subtitles that OBS shows in sync with Yuto's voice.
- **Expressive avatar.** Yuto picks his own emotion for each reply. Gemini tags its response with an emote like `[EMOTE: happy]`, the tag is parsed out before speaking, and a WebSocket client for the VTube Studio API triggers the matching expression hotkey (12 in all, from happy to shy). Yuto holds the expression while he talks, then resets.
- **Sees my screen.** Screen capture (dxcam) plus Gemini image analysis lets Yuto describe and react to what I'm doing, and answer questions like "what am I hovering over?"
- **Long-term memory (RAG).** Facts and memories are embedded with Sentence Transformers and stored in Pinecone. Retrieval combines cosine similarity with a recency bias and date-phrase parsing, so "what did we talk about last week?" works. Coreference resolution (fastcoref) turns "he" and "it" into real names before memories are saved. Old memories get summarized to keep context small.
- **Moods and sleep.** Yuto can put himself to sleep and wake back up, with matching expressions.
- **Webcam vision.** Yuto can see me through the webcam and comment on what he sees (his favorite topic: how tired I look).
- **Experimental:** a Discord client.

## Architecture

Everything runs as async modules under one `asyncio.TaskGroup` in `src/main.py`, with a coordinated startup and a graceful shutdown that cancels and reports on every task.

| Module | Role |
| --- | --- |
| `voice_recorder.py` | Voice-activated mic capture, streamed to Google Cloud Speech v2 |
| `yuto_kun.py` | The core: builds prompts with memories and mood, calls Gemini, runs commands |
| `speech_synthesis.py` | Azure TTS, plus subtitle output for OBS |
| `vtube_client.py` | VTube Studio WebSocket API: authentication and expression hotkeys |
| `screen_capture.py` | Screen capture and Gemini image analysis |
| `text_analysis.py` | Embeddings (Sentence Transformers) and coreference resolution (fastcoref) |
| `vector_database.py` | Pinecone storage and retrieval with recency bias and date filtering |
| `yuto_facts.py` | Stored facts about me and about Yuto |
| `tools/` | Data pipeline for intent experiments: event collector, filter, LLM labeler, random forest classifier, spaCy textcat trainer |

## Running it

> Built and tested on Windows. It needs a mic, VTubeStudio, and OBS to see the subtitles.

**Requirements**
- Python 3.11+
- [VTube Studio](https://denchisoft.com/) with the API enabled (port 8001) and a Live2D model with expression hotkeys
- OBS, with a text source that reads `res/subtitles.txt`
- API access: Google Gemini, Google Cloud Speech-to-Text, Azure Speech, Pinecone

**Environment variables**
```
GEMINI_API_KEY=...
PINECONE_API_KEY=...
AZURE_SPEECH_KEY=...
AZURE_SPEECH_REGION=...
GOOGLE_APPLICATION_CREDENTIALS=path/to/service-account.json
```

**Install and run**
```
poetry install
cd src
python main.py
```

## Built with

Python · asyncio · Google Gemini · Google Cloud Speech-to-Text · Azure Speech · Pinecone · Sentence Transformers · fastcoref · spaCy · scikit-learn · VTube Studio API · OBS
