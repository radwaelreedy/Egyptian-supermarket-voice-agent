# Egyptian Supermarket Voice Agent

> A real-time voice assistant that answers supermarket price questions in Egyptian Arabic. It listens with Deepgram Nova-3, retrieves prices from PDF price lists using BGE-M3 embeddings and Qdrant, generates answers with GPT-OSS 120B on Groq, and speaks them with an ElevenLabs Arabic voice. Talk to it from a simple Arabic web page over WebRTC.

![uv](https://img.shields.io/badge/Package_Manager-uv-DE5FE9?logo=uv&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Framework](https://img.shields.io/badge/Voice-LiveKit_Agents-1FD5F9?logo=webrtc&logoColor=white)
![Agent](https://img.shields.io/badge/Agent-LangChain-1C3C3C?logo=langchain&logoColor=white)
![LLM](https://img.shields.io/badge/LLM-GPT--OSS_120B-412991)
![STT](https://img.shields.io/badge/STT-Deepgram_Nova--3-13EF93)
![TTS](https://img.shields.io/badge/TTS-ElevenLabs-000000?logo=elevenlabs&logoColor=white)
![Turn detection](https://img.shields.io/badge/Turn_Detection-LiveKit-555555)
![Embeddings](https://img.shields.io/badge/Embeddings-BAAI%2Fbge--m3-FFD21E?logo=huggingface&logoColor=black)
![Vector store](https://img.shields.io/badge/Vector_Store-Qdrant-DC244C?logo=qdrant&logoColor=white)
![PDF](https://img.shields.io/badge/PDF-pdfplumber-8A8A8A)
![Web UI](https://img.shields.io/badge/Web_UI-HTML_%7C_CSS_%7C_JavaScript-E34F26?logo=html5&logoColor=white)
![Realtime](https://img.shields.io/badge/Realtime-WebRTC-333333?logo=webrtc&logoColor=white)

## Demo
[https://github.com/radwaelreedy/Egyptian-supermarket-voice-agent/blob/main/Demo.mp4]
(https://github.com/radwaelreedy/Egyptian-supermarket-voice-agent/issues/new)

## Features

- Real-time voice conversation in Egyptian Arabic
- Answers come from the PDF price lists, not from the model's memory
- Arabic table extraction that keeps words in the right order
- Live transcript on an Arabic web page


## How it works

```mermaid
flowchart LR
    U["Customer<br>Web page"] -- "voice<br>WebRTC" --> L["LiveKit"]
    L --> S["Speech to text<br>Deepgram Nova-3"]
    S --> T["Turn detector<br>Finished talking?"]
    T --> A["LangChain agent<br>GPT-OSS 120B on Groq"]
    A --> V["Text to speech<br>ElevenLabs"]
    V -- "voice reply" --> U

    A <-- "search prices" --> Q[("Qdrant")]

    P["PDF price lists"] --> X["pdfplumber<br>Read tables"]
    X --> M["BGE-M3<br>Text to vectors"]
    M -- "ingest.py<br>run once" --> Q
```
## Retrieval settings

| Setting | Value |
|---|---|
| Chunking | Structure-aware: one chunk per price table, with its heading |
| Total chunks | 15, from 2 PDF files |
| Embedding model | BAAI/bge-m3 (1024 dimensions) |
| Similarity | Cosine |
| Top K | 5 |

## Project structure

| Path | What it does |
|---|---|
| `voice_agent/` | Real-time voice session (STT, TTS, turns) |
| `langchain_agent/` | Agent, search tool and RAG |
| `web/` | Arabic web UI and token server |
| `docs/` | PDF price lists |
| `ingest.py` | Indexes the price lists into Qdrant |
| `config.py` | Settings |
| `pyproject.toml` | Project dependencies |
| `uv.lock` | Exact package versions for `uv sync` |

## Prerequisites

- Python 3.13 and [uv](https://docs.astral.sh/uv/)
- A [LiveKit Cloud](https://cloud.livekit.io) project
- A [Groq](https://console.groq.com) API key
- An [ElevenLabs](https://elevenlabs.io) API key
- A microphone

## Run it

1. Create the virtual environment and install the packages:

```bash
uv sync
```

2. Activate it:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

3. Copy `.env.example` to `.env` and add your keys:

```env
LIVEKIT_URL=wss://your-project-id.livekit.cloud
LIVEKIT_API_KEY=your_livekit_api_key
LIVEKIT_API_SECRET=your_livekit_api_secret
GROQ_API_KEY=your_groq_api_key
ELEVEN_API_KEY=your_eleven_api_key
```

4. Index the price lists (the first run downloads the embedding model, about 2 GB):

```bash
python ingest.py
```

5. Start the agent and the web page in two terminals:

```bash
python voice_agent/main.py dev
```

```bash
python web/server.py
```

6. Open `http://localhost:8000`.

## Limitations

- Runs locally only; the token server has no authentication.
- Ingestion reads tables only, not regular paragraphs.
- Prices in the sample files are made up for testing.

## License

MIT
