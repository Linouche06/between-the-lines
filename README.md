# Between the Lines

[Technical report](report.pdf) · [Analysis notebook](notebooks/analysis.ipynb)

## Overview

How far back should a model look to explain a reaction? In a conversation about a scholarship, “I'm so happy!” might refer to an offer two messages ago. A recent question about travel dates could distract the model.

This project predicts the emotion of a selected message, links it to one or more possible causes and highlights the relevant words. It uses English dialogue from RECCON-DD. Each prediction can use the reaction itself and messages that precede it.

The central experiment compares the full history with a two-message window. The short window improves overall pair F1 but loses all access to 535 distant links. In the demo, change the available history to see this trade-off for yourself.

## Installation

Use Python 3.12 and a CPU. Run commands from the repository root.

```bash
git clone https://github.com/Linouche06/between-the-lines.git
cd between-the-lines
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Download the three original [RECCON](https://github.com/declare-lab/RECCON/tree/main/data/original_annotation) splits with `python data/scripts/download.py`. The script verifies their checksums. The raw dialogues and trained models stay local.

| Split | Dialogues | Turns | Cause links | Neutral | Happiness | Surprise | Anger | Sadness | Disgust | Fear |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 834 | 8,206 | 7,027 | 3,644 | 3,557 | 366 | 276 | 212 | 106 | 45 |
| Validation | 47 | 493 | 328 | 293 | 127 | 18 | 26 | 23 | 2 | 4 |
| Test | 225 | 2,405 | 1,767 | 1,306 | 677 | 100 | 149 | 116 | 32 | 25 |

The loader merges spelling variants and maps excited to happiness. It preserves neutral turns, ignores 403 latent evidence markers and excludes two references to future messages. Multiple spans in a single source turn count as one link. Offsets use the first case-insensitive match for each annotated phrase.

## Model Architecture

- Both baselines use a TF-IDF unigram and bigram emotion classifier. They select either the current message or its predecessor for non-neutral predictions.
- The pipeline trains a binary logistic regression on emotional targets using the gold emotion during training and the predicted emotion at inference. Features include word overlap, speaker identity relative to the target, length, distance and words in each message.
- The joint classifier predicts one of six linked emotions or no link for each candidate. It uses the strongest emotional link to choose the reaction label and predicts neutral if all scores fall below threshold. This makes latent emotions difficult.
- A shared token classifier uses word identity, adjacent words, position and whether the source is the reaction. At inference it runs only on selected messages.

Validation macro F1 for C = 0.5, 2 and 8 was 0.442, 0.450 and 0.443. We use C = 2 for emotion and link classifiers. Thresholds maximize validation pair F1 over five values from 0.25 to 0.65. The pipeline selected 0.35 and the joint model selected 0.25. The token classifier uses C = 1.

## Training

```bash
python train.py --config configs/config.yaml
python -m unittest discover -s tests -v
```

Use `python train.py --demo-only` to fit just the interactive pipeline. The full run writes the trained pipeline to `models/pipeline.joblib` and the metrics and categorized errors to `data/processed/`. The two notebooks can be opened in Jupyter with the project environment.

## Evaluation

Emotion macro F1 gives rare classes equal weight. Cause F1 measures turn selection across all reactions. Pair F1 also requires the correct emotion. Token F1 counts matching positions in the same source and target. Distance-weighted cause F1 assigns each link weight min(3, gap + 1). All except emotion F1 use micro counts.

| Method | Emotion | Cause | Pair | Token | Distance-weighted | Recall 2+ turns back |
|---|---:|---:|---:|---:|---:|---:|
| Current | .454 | .311 | .253 | .259 | .201 | .000 |
| Previous | .454 | .302 | .262 | .270 | .309 | .000 |
| Pipeline | .454 | .390 | .330 | .310 | .330 | .150 |
| Last two turns | .454 | .415 | .352 | .349 | .354 | .000 |
| Joint | .412 | .386 | .333 | .304 | .328 | .157 |
| Without speaker flag | .454 | .390 | .330 | .310 | .330 | .150 |
| Without gap feature | .454 | .306 | .258 | .246 | .229 | .159 |
| Without source word indicators | .454 | .402 | .340 | .328 | .344 | .077 |

The last-two condition filters pipeline links by distance at inference. Pair F1 increases by .0215, with a paired 95% bootstrap interval of [.0087, .0340] across 1,000 resamples of 225 dialogues. The joint model's small advantage over the pipeline is inconclusive. Removing the gap feature costs .072 pair F1. Removing source words leaves overlap and length available but roughly halves distant recall.

Among 1,517 pipeline failures, the first applicable category was wrong emotion (892), misplaced evidence (137), missing evidence (139), extra evidence (208) or token boundary disagreement (141). This ordering hides some downstream errors. The analysis notebook includes examples, a check for repeated conversations and a diagnostic that supplies the true emotion. Removing ten test dialogues seen in training lowers pair F1 from .330 to .320. Supplying true emotions on the full test split raises it to .574.

## Demo

```bash
streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). Try Scholarship with full history and then just the last two turns. A difficult case shows a confident-looking link can point to an unrelated message. Scores are model estimates. The app processes inputs in memory.

## Docker

```bash
docker build -t nlp-project .
docker run --rm -p 8501:8501 nlp-project
```

Building downloads the data, fits the demo models and runs the tests. To reproduce the comparison inside the image, run `docker run --rm nlp-project python train.py`.

## Project Structure

```text
data/          raw/  processed/  scripts/download.py
models/        baseline.py  advanced.py  utils.py
src/           preprocessing.py  training.py  evaluation.py  inference.py
notebooks/     exploration.ipynb  analysis.ipynb
configs/       config.yaml
tests/         test_model.py
train.py       experiment entry point
app.py         Streamlit demo
Dockerfile     CPU build
requirements.txt
README.md
report.pdf     technical report and error analysis
```

## Future Work

Test a contextual emotion encoder and compare per-emotion recall on a second dialogue corpus. Add a separate latent-cause class and evaluate how often the system should abstain. The seven labels simplify mixed reactions and the training data contain only 45 examples of fear.

## References

- Poria et al. (2021). [Recognizing Emotion Cause in Conversations](https://arxiv.org/abs/2012.11820). RECCON annotations and task definition.
- Li et al. (2017). [DailyDialog](https://aclanthology.org/I17-1099/). Source conversations.
- [scikit-learn](https://scikit-learn.org/) and [Streamlit](https://streamlit.io/). Model and interface libraries.

Codex assisted with implementation, experiments and documentation.
