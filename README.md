# Movie review sentiment with TextCNN

Can short phrases reveal how a reviewer felt about a movie? This notebook learns filters over three to seven consecutive tokens, then combines their strongest responses to predict positive or negative sentiment.

[Open the notebook](experiment.ipynb) · [Dependencies](requirements.txt)

## Current evaluation · December 31, 2026

The saved **compact 40-dimensional, six-epoch TextCNN** reproduced **84.97% accuracy on 25,000 official test reviews** and **84.98% on 24,672 reviews** after filtering exact encoded-input development overlap, repeats and conflicting groups. Full-set scores use the matching PyTorch checkpoint. Its NumPy deployment matched within 1.1921e-7 probability on 200 checked reviews; the full test set was not rescored through NumPy.

The reviews were previously evaluated. **The original 300-dimensional, 20-epoch experiment and GloVe variant remain incomplete**, and must not inherit results of the compact model.

[Evaluation details and limitations](reports/current-evaluation/EVALUATION.md) · [Aggregate metrics](reports/current-evaluation/evaluation.json)

## How the experiment works

- **Split first.** Reserve a stratified 20% of labeled training reviews for validation. Learn the 50,000 most common words from the remaining reviews. Padding uses index 0 and unseen words use index 1.
- **Extract phrases.** Each of five convolution widths produces 128 feature maps. The network masks windows made entirely of padding before max pooling. It concatenates 640 features per review, followed by dropout and a two-class linear head.
- **Select a checkpoint.** Adam uses a warm-up, a plateau and inverse decay. Compare checkpoints on validation accuracy and measure the best one on the official test split.

The 400-token limit can discard a late change of opinion. A binary classifier also forces ambiguous and neutral reviews into one of the two labels. Short example sentences illustrate the interface and cannot establish accuracy.

## Data preparation

1. Get the [Large Movie Review Dataset v1.0](https://ai.stanford.edu/~amaas/data/sentiment/) from Maas et al. Extract the labeled reviews to `data/aclImdb/{train,test}/{pos,neg}/`. The notebook ignores the unlabeled split.
2. Optionally, obtain [GloVe 6B](https://nlp.stanford.edu/projects/glove/) from Stanford NLP. Place `glove.6B.300d.txt` in `data/glove/` and enable `USE_GLOVE` to reproduce the embedding setup in the original experiment. The notebook reads local files only.

## Run the experiment

Start in the repository root with Python 3.11 or 3.12. Create an isolated environment with `python -m venv .venv`, then activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.txt
python -m jupyterlab experiment.ipynb
```

The default trains embeddings from random initialization for 20 epochs. A first check can use `EPOCHS = 1`. Set `USE_GLOVE = True` to fine-tune the optional 300-dimensional vectors. The selected model and its vocabulary share a filename stem under `runs/`. Keep the JSON vocabulary with the matching weights. The last cell predicts labels for two example sentences.

Use **Restart Kernel and Run All Cells** after changing settings. The notebook seeds the split and training process with 42. Results may vary with hardware and PyTorch builds. Only local outputs appear in `runs/`. Copy the checkpoint before repeating the same run if you want to keep it.

## Check the notebook offline

Run `python -m unittest -v test_imdb` from the repository root. The test executes every code cell twice on temporary reviews, once with random embeddings and once with a small GloVe fixture. It runs one CPU epoch per configuration and verifies the saved vocabulary, unknown words, truncation, padding masks and malformed embedding handling. It does not require the IMDb or GloVe downloads.

## Provenance and limits

Adapted from the Kaggle notebooks by `omarmohamedfathy` ([`textcnn`](https://www.kaggle.com/code/omarmohamedfathy/textcnn)). Access to an original notebook may require permission. Dataset files and trained weights are not distributed in this repository.

**Verification.** A short CPU run with synthetic examples and reduced settings checked training, checkpoint restoration and evaluation using Python 3.12 and PyTorch 2.13. This check covers the code path only. The compact deployed model has the separate inference evaluation linked above; full training and evaluation of the original 300-dimensional and GloVe configurations remain incomplete.
