# Between the Lines

**Lina Oumhand · NLP · Option 9 — Emotion cause detection**

[Technical report](report.pdf) · [Exploration](notebooks/exploration.ipynb) · [Analysis](notebooks/analysis.ipynb) · [Reference results](results/reference.json) · [Builds](https://github.com/Linouche06/between-the-lines/actions)

## Overview

Lea gets a scholarship. Max asks when she leaves. Lea replies “I’m so happy!” Which message explains the reaction? A simple rule that always selects the last two messages will miss the offer.

This project predicts a reaction’s emotion, selects zero or more source messages and highlights the words that could support each link. A reaction can explain itself. Only the reaction and its history are available at prediction time.

On RECCON-DD, the two-message rule beats the original learned selector. I test whether pretrained representations improve the emotion estimate, whether a learned selector finds earlier evidence, and how much the result changes once repeated conversations are removed from training. The demo lets you edit a message and inspect all three decisions.

## Installation

Use Python 3.12 on CPU. Run commands from the repository root. For a container-only setup, skip to [Docker](#docker).

```bash
git clone https://github.com/Linouche06/between-the-lines.git
cd between-the-lines
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Dataset

```bash
python data/scripts/download.py
python data/scripts/weights.py
```

The scripts check SHA-256 digests for the [RECCON-DD annotations](https://github.com/declare-lab/RECCON/tree/579ea8a726f6705f7a3a02f7535b8f5595ec35aa/data), the separate Fold 1 classification file, and both frozen ONNX models and tokenizers. The first run needs internet access. Verified copies are reused. Check the upstream terms before redistributing data or weights.

| Split | Dialogues | Turns | Cause links | Neutral | Happiness | Surprise | Anger | Sadness | Disgust | Fear |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 834 | 8,206 | 7,027 | 3,644 | 3,557 | 366 | 276 | 212 | 106 | 45 |
| Validation | 47 | 493 | 328 | 293 | 127 | 18 | 26 | 23 | 2 | 4 |
| Test | 225 | 2,405 | 1,767 | 1,306 | 677 | 100 | 149 | 116 | 32 | 25 |

The loader normalizes label variants, merges spans on the same source and retains neutral reactions. It flags latent evidence, excludes two future references and maps the first case-insensitive occurrence of each phrase to intersecting tokens. Repeated phrases can be ambiguous.

The official train and test splits share ten full transcripts. The broader screen flags 27 test dialogues by also matching at least half the messages of ten or more characters anywhere in training, ignoring case and surrounding whitespace. This can include stock phrases. The main fit removes supporting conversations from earlier splits and collapses exact repeats within training and validation. This leaves 751 training dialogues and 46 validation dialogues. All 225 test IDs stay in place. The code also evaluates dropping affected test IDs without refitting.

## Model architecture

- **Position controls** select the current turn, its predecessor or both when the emotion is non-neutral. The latter makes no learned source decision. The filtered pipeline intersects learned predictions with these two positions.
- **Pipeline and Joint** use class-balanced TF-IDF emotion prediction and lexical candidate features in the pipeline, or one joint linked-emotion classifier. The joint decoder cannot attach an emotion without a link.
- **Context** combines target word features, a 384-dimensional MiniLM vector, a separate previous-message vector and a frozen DistilRoBERTa emotion estimate. A 100-iteration boosted classifier compares each source with the target and intervening text. Independent decisions allow multiple sources. A weak emotion estimate can suppress all links.
- **Both turns** uses Context’s emotion estimate with the position rule. **Tone check** adjusts earlier links for agreement in positive or negative tone. It is exploratory and loses overall. The offline **pair encoder** reads distant source–target pairs together, averages its estimates with the boosted model and preserves Context cutoffs.
- **Evidence** uses a logistic token classifier. Its revised features include target overlap and punctuation. The comparison with selecting every word uses identical source messages.

All trainable heads fit only training labels. [Configuration](configs/config.yaml) fixes seed 42 and the parameter grids. Validation selects lexical regularization, the emotion mixture, and link and token cutoffs. The screened reference uses previous weight 0.25, affect weight 0.25, link cutoffs 0.35 local and 0.25 distant, an emotion gate of 0.55 and a token cutoff of 0.40. The 20% validation distant-recall floor was revised during exploration. This is an exploratory study.

## Training

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python train.py --config configs/config.yaml
python -m unittest discover -s tests -v
python tests/check_results.py
python -m src.robustness
```

For the app alone, use `python train.py --demo-only` after downloading the assets. This fits the screened demo models and skips the offline pair encoder and full evaluation. The complete run writes `models/pipeline.joblib`, cached features, categorized errors and `data/processed/results.json`. Only load a model you trained or trust.

Both notebooks include executed outputs. After the data steps, install the optional notebook environment with `python -m pip install -r requirements-notebooks.txt` and run `jupyter lab`. The analysis notebook reads local results if present and otherwise uses the reference. Individual error inspection requires full training.

## Evaluation

Pair F1 requires the correct emotion and source. Cause F1 ignores emotion. Token F1 compares positions in a given source and reaction. Distant means at least two turns back. All F1 measures below use micro counts except emotion macro F1. The last column alone uses the official training split.

| System | Emotion | Pair precision | Pair recall | Pair F1 | Distant pair recall | Official pair F1 |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF pipeline | .329 | .265 | .347 | .300 | .084 | .330 |
| Filtered pipeline | .329 | .314 | .321 | .317 | .000 | .351 |
| Joint | .270 | .291 | .355 | .320 | .103 | .333 |
| Both with TF-IDF | .329 | .284 | .396 | .331 | .000 | .367 |
| Both with TF-IDF and MiniLM | .370 | .311 | .424 | .359 | .000 | .378 |
| Both with fused emotion | .429 | .342 | .441 | .385 | .000 | .405 |
| Context | .429 | .434 | .356 | .391 | .110 | .406 |
| Pooled F1 selection | .429 | .466 | .344 | .396 | .071 | .408 |
| Distant pair encoder | .429 | .420 | .354 | .384 | .105 | .401 |

**What improves?** With the rule held fixed, the fused emotion model gains .054 pair F1 over TF-IDF. The paired 95% interval is +.040 to +.069. With the emotion head held fixed, Context gains .006 over Both, with an interval from −.014 to +.025. Intervals use 1,000 paired resamples of 222 distinct test transcripts, keeping repeated IDs together.

**Does it replicate within training?** The [supplementary run](results/robustness.json) holds out dialogue groups in three folds, repeats overlap screening, refits on the remainder and selects on the dedicated validation split. Both with fused emotions beats Both with TF-IDF in all three folds. Context beats the fused rule in one fold in the macOS reference. This uses the same corpus and is exploratory.

| Held-out fold | Reactions | Both with TF-IDF | Both with fused emotion | Context |
|---|---:|---:|---:|---:|
| 1 | 2,449 | .387 | .428 | .412 |
| 2 | 2,446 | .376 | .427 | .413 |
| 3 | 2,446 | .369 | .383 | .396 |

The [Linux ARM64 Docker rerun](results/robustness-linux-arm64.json) changes the selected thresholds. Its three fused-rule scores are .429, .427 and .431. Context scores .462, .422 and .445, winning two of the three folds. The emotion improvement survives all six comparisons. The ranking of the selectors is unstable. These are two executions on the same three folds, so they do not constitute six independent samples.

The supplementary command also retunes link regularization separately, compares six distance windows at four emotion gates and bootstraps word selection with the correct sources supplied. Run it after full training. Its output goes to `data/processed/robustness.json`. The separately tuned filtered pipeline gets .311. The validation-selected window returns the two local positions above an emotion score of .55 and gets .384 with fused emotions.

**What does that cost?** Context finds 59 of 535 distant pairs and gives 167 neutral messages false explanations, down from 384. It recovers 151 fewer correct pairs overall than the matched rule. The revised highlighter reaches .347 token F1 versus .342 for all words on the same selected sources. With gold sources, the gain over all words is .0143 (paired 95% interval +.0087 to +.0203). Only 25 of 1,075 explicit targets match the label, sources and every token.

**Separate published task.** On RECCON’s 7,224 Fold 1 binary rows with the emotion supplied, the position rule gets 64.12 positive F1. [Poria et al., p. 16](https://arxiv.org/pdf/2012.11820#page=16) report 64.28 for contextual RoBERTa Base. These scores use a different unit of evaluation from end-to-end pair F1.

The reference comes from an Apple silicon Mac. CPU kernels and quantized inference can change scores and selected policies. The verification script checks immutable counts, both protocols and score tolerances. The workflow stores its own full run as a downloadable artifact. Use counts and scores from a single fit.

## Demo

```bash
streamlit run app.py --server.address=127.0.0.1 --browser.gatherUsageStats=false
```

Open [localhost](http://127.0.0.1:8501). Enter 1–40 English messages, each on a new line in `Name: message` form. The app accepts at most 5,000 characters. Inference runs locally.

1. Start with **Scholarship**. Compare Context and Both turns. Expand **How were these sources selected?** for scores, cutoffs and decisions, then restrict the available history. Cropping recomputes predictions. It differs from filtering the original links.
2. Restore full history. Expand **Change one message and compare** and select message 2. Inspect how withdrawing the offer changes the earlier link score.
3. Try **Cancelled venue** and **Negation**. Compare Pipeline, Context and Tone check. Context may still select the menu on some CPUs. The app flags disagreements. Tone check can suppress it but hurts aggregate F1.
4. Choose **Watch · annotated** and compare reactions 2–4. Green marks predicted evidence. Amber marks human annotations. Editing the original transcript hides the reference. Try **Divorce · annotated** at turn 4 to see why a high link score can still be withheld. Changing the threshold is an interactive sensitivity test. Reset it to zero for the fitted policy.

Scores are uncalibrated. Highlights estimate annotated words and cannot establish intent. Use fictional or consented conversations.

## Docker

```bash
docker build -t nlp-project .
docker run --rm -p 127.0.0.1:8501:8501 nlp-project
```

The build verifies or downloads the files, trains the demo and runs the test suite. Open [localhost](http://127.0.0.1:8501). To run the full evaluation in a second terminal and keep its scores, use a fresh container name.

```bash
docker run --name btl-eval --no-healthcheck -v "$PWD/results:/app/results:ro" nlp-project sh -c 'python train.py && python tests/check_results.py'
docker cp btl-eval:/app/data/processed/results.json ./docker-results.json
docker rm btl-eval
```

## Repository structure

```text
data/scripts/    Verified dataset and weight downloads
models/          Lexical models, encoders, source and evidence features
src/             Data preparation, split checks, tuning, training, inference and metrics
configs/         Experiment settings
notebooks/       Executed exploration and analysis
tests/           Unit, integration, interface and numerical checks
results/         Reproducible reference metrics, counts and validation grids
train.py         Command-line entry point
app.py           Streamlit demo
Dockerfile       CPU training and demo environment
report.pdf       Methods, results, limitations and error analysis
```

## Future work

Freeze the overlap screen and operating policy before evaluating on an independent corpus. Compare complete source sets and false alarms in a blinded reader study. Distinguish implicit causes from abstention. Multilabel feelings and real-world intent remain outside this experiment.

## References

See the [report](report.pdf) for eleven research publications, including [DailyDialog](https://aclanthology.org/I17-1099/) and [RECCON](https://arxiv.org/abs/2012.11820). The project uses [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [Hartmann’s emotion classifier](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base) and its [ONNX conversion](https://huggingface.co/onnx-community/emotion-english-distilroberta-base-ONNX). Exact revisions and checksums are in [weights.py](data/scripts/weights.py).

ChatGPT and OpenAI Codex assisted extensively with code, experiment design and execution, debugging, literature checks and drafting. External review prompted the two-turn control and the broader overlap audit.
