# AI Conflict Resolution Assistant

A multi-agent system that analyzes tense text conversations, maps emotional escalation, and suggests empathetic, boundary-respecting replies. Two local scikit-learn classifiers estimate emotion and flag potentially offensive language. CrewAI agents use Groq (`openai/gpt-oss-20b`) to interpret the exchange.

Start with [installation](#installation) and [dataset setup](#dataset-setup). The [dataset guide](docs/datasets.md) explains the preprocessing steps with real examples and test results.

## Architecture

The pipeline has two layers.

1. **Classification layer** — GoEmotions supplies eight labels including Anger, Caring and Neutral. TweetEval supplies Offensive and Not offensive labels. Both classifiers use the original `TfidfVectorizer()` and `LogisticRegression(max_iter=1000)` settings.
2. **Agent layer** — CrewAI checks the surrounding messages for evidence of escalation or a possible underlying disagreement and drafts response options.

```text
Conversation transcript
        │
        ▼
Analyze Emotional Timeline  ──►  TF-IDF + LogisticRegression
        │
        ▼
Emotional Analyst
        │
        ▼
Perspective Balancer
        │
        ▼
De-escalation Coach
        │
        ▼
Final Resolution Report
```

| Agent | Role in the run |
| --- | --- |
| Emotional Analyst | Uses the timeline tool and summarizes escalation points |
| Perspective Balancer | Explains what the other person may be feeling |
| De-escalation Coach | Synthesizes prior outputs into the final report |

## Project structure

```text
AI-Conflict-Resolution-Assistant/
├── main.py              # Sample conversation and crew kickoff
├── crew.py              # LLM config, agents, tasks, sequential crew
├── tools.py             # CrewAI tool wrapping the ML predictors
├── ml_models.py         # Dataset loaders, model training, caching and predictions
├── download_datasets.py # Downloads or verifies the ten data files
├── datasets/            # Local GoEmotions and TweetEval splits, ignored by Git
├── tests/               # Loader, cache and timeline tests
├── requirements.txt     # Python dependencies
├── .env.example         # Template for Groq API key
└── models/              # Created at runtime (vectorizers & classifiers)
```

## Prerequisites

- Python **3.10–3.12** (Python 3.14 is not supported by this dependency stack)
- A [Groq](https://console.groq.com/) API key for the full report. Training and local tests need no key.

## Installation

Use a project virtual environment to keep dependencies separate.

```bash
# Prefer an explicit 3.10/3.11/3.12 interpreter when multiple are installed
# Windows example: py -3.10 -m venv .venv
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

Always activate `.venv` before running or installing packages for this project.

## Dataset setup

Run these commands from the repository root after installation.

```bash
python download_datasets.py          # Download or verify the data
python ml_models.py                  # Train both models or load the saved pair for each
python -m unittest discover -s tests -v
```

The downloader verifies each file against its SHA-256 checksum. Training uses only the training splits and `emotions.txt`. The app saves each classifier and its vocabulary in `models/`. It can then run the classifiers offline.

To retrain one model, move its pair of files out of `models/` and run `python ml_models.py`. The filenames start with `goemotions_8_v2` or `tweeteval_offensive_v1`.

### Try the classifiers locally

Run this in Python from the project directory. No Groq key is needed.

```python
from ml_models import predict_emotion, predict_conflict

message = "I'm sorry, I made a mistake."
print(predict_emotion(message))   # Remorse
print(predict_conflict(message))  # Not offensive
```

## Configuration

Copy the example file if you do not already have a `.env` file.

```bash
cp .env.example .env
```

Set your key in `.env`.

```bash
GROQ_API_KEY=your_groq_api_key_here
```

If the key is missing, the crew still builds but LLM calls will fail; `crew.py` prints a warning when `GROQ_API_KEY` is unset.

## Usage

Run the sample conversation in `main.py`.

```bash
python main.py
```

If a model pair is missing, the app trains it from the local files. The crew then sends the conversation and analysis to Groq for the report.

### Analyze your own conversation

Replace the `sample_conversation` string in `main.py` with lines in `Speaker: utterance` form.

```text
User: I can't believe you changed the report last minute without telling me.
Other: You always overreact, it's not a big deal.
```

Then run `python main.py` again.

## Example output

Example output from the local timeline tool

```text
[User] said 'You're an idiot.' -> Emotion: Annoyance | Communication: Offensive
[Other] said 'I'm sorry, I made a mistake.' -> Emotion: Remorse | Communication: Not offensive
```

The De-escalation Coach returns four sections.

1. **Emotional Summary** — Who escalated and where
2. **Escalation Points** — Specific messages flagged as high risk
3. **Suggested Responses**
   - Option 1: De-escalation
   - Option 2: Boundary-respecting
   - Option 3: Empathy-forward
4. **Ethical Disclaimer** — Reminder that human judgment is required before sending any reply

## Limitations

- The models learn from public posts. The emotion model often predicts Neutral. On TweetEval the second model found 74 of 240 offensive test posts. A message labeled Not offensive can still be dismissive or indicate a serious conflict.
- This is **not** a substitute for professional mediation, counseling, or legal advice.
- Always apply human judgment before sending AI-suggested messages.

## Contributing

Issues and pull requests are welcome. For larger changes, open an issue first so the approach can be discussed.