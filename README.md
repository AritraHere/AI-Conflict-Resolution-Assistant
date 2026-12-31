# AI Conflict Resolution Assistant

A multi-agent system that analyzes tense text conversations, maps emotional escalation, and suggests empathetic, boundary-respecting replies. Two local scikit-learn classifiers estimate emotion and flag potentially offensive language. CrewAI agents use Groq (`openai/gpt-oss-20b`) to interpret the exchange.

Start with [installation](#installation) and [dataset setup](#dataset-setup). The [dataset guide](docs/datasets.md) explains the preprocessing steps with real examples and test results.

## Architecture

The timeline tool runs two independent classifiers on each nonempty message. Each classifier uses TF-IDF to represent short character sequences within words and logistic regression to predict one label.

| Classifier | Training data | Timeline output |
| --- | --- | --- |
| Emotion | 19,229 GoEmotions comments | Caring, Disapproval, Frustration, Neutral, Remorse or Sadness |
| Offensive language | 11,916 TweetEval posts | Offensive or Not offensive |

Frustration covers anger and annoyance. Sadness covers sadness and disappointment. The Emotional Analyst reads each prediction alongside the surrounding messages and cites wording that suggests escalation. The remaining agents use that analysis to develop response options.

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
├── evaluate_models.py   # Prints accuracy and per-class metrics on test data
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
```

The downloader verifies each file against its SHA-256 checksum. Training uses only the training splits and `emotions.txt`. The app saves each classifier and its vocabulary in `models/`. It can then run the classifiers offline.

To retrain one model, move its pair of files out of `models/` and run `python ml_models.py`. The filenames start with `goemotions_6_v1` or `tweeteval_offensive_v2`.

### Try the classifiers locally

Run this in Python from the project directory. No Groq key is needed.

```python
from ml_models import predict_emotion, predict_conflict

message = "I'm sorry, I made a mistake."
print(predict_emotion(message))   # Remorse
print(predict_conflict(message))  # Not offensive
```

### Run tests and evaluate the models

From the repository root, run both commands in the activated virtual environment.

```shell
python -m unittest discover -s tests -v
python evaluate_models.py
```

The test suite checks dataset parsing, label grouping, model caching and timeline output. The evaluation script measures accuracy, precision, recall and F1 on each published test split. It reuses each model's training vocabulary and trains any missing model pair on its training split. Both commands run locally.

| Model | Test messages | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Emotion (six groups) | 2,446 | 73.30% | 0.517 |
| Offensive language | 860 | 80.00% | 0.708 |

The [dataset guide](docs/datasets.md#validation-and-test-results) compares these results with the word-based models using the same labels.

Accuracy is the fraction of messages labeled correctly. Macro F1 averages the F1 scores of individual labels equally, so it gives rare emotions such as Remorse the same weight as Neutral.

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
[User] said 'You're an idiot.' -> Emotion: Frustration | Communication: Offensive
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

- The models learn from public posts. The emotion model often predicts Neutral. On TweetEval the second model found 103 of 240 offensive test posts. A message labeled Not offensive can still be dismissive or indicate a serious conflict.
- This is **not** a substitute for professional mediation, counseling, or legal advice.
- Always apply human judgment before sending AI-suggested messages.

## Contributing

Issues and pull requests are welcome. For larger changes, open an issue first so the approach can be discussed.
