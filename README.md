# Bayesian cross-lingual vowel recognition

Use token-level F1/F2 midpoint measurements from https://huggingface.co/datasets/pacscilab/VoxCommunis/tree/main (or the original formants_cv7 release). Download only selected language tables, not audio. Reference: Ahn & Chodroff (2022), https://aclanthology.org/2022.lrec-1.566/.

## Setup
`pip install -r requirements.txt`

Inspect the downloaded table headers. Select one midpoint measurement per vowel token, using the corpus-recommended formant tracking setting; do not concatenate high/low settings or quartiles as independent tokens. If speaker IDs are in separate metadata, join on recording ID before conversion. This repository does not automate that release-specific join. Use consistent global speaker IDs if speakers occur in multiple languages; namespace local IDs only if known to refer to different people.

`python prepare_data.py --input es spanish.tsv --input id indonesian.tsv --speaker SPEAKER_COLUMN --vowel VOWEL_COLUMN --f1 F1_COLUMN --f2 F2_COLUMN --out formants.csv`

Replace placeholder columns with actual headers. Alternatively provide a CSV with language,speaker,vowel,f1,f2 (Hz). The converter assumes the input is already one row per token. Exact source schema not verified. 

`python explore_dataset.py formants.csv`

`python main.py --data formants.csv --languages es id --vowels a i u e o`

Languages and vowel labels are illustrative: select shared IPA labels with adequate speaker counts. The task is restricted to these shared categories, not full inventory recognition. No automatic merging of phonetic symbols. Broad formant range filters are heuristic. The pooled likelihood is token-weighted; inspect language imbalance. Empirical priors are corpus token frequencies conditional on selected vowels, not human perceptual priors. Train/test split is speaker-disjoint. All four models use identical observations and splits.

## Models
Fit bivariate Gaussian means and covariance by MLE with a small diagonal regularizer (25 Hz²). Compare pooled vs language-specific likelihoods and uniform vs smoothed empirical language priors. Compute posterior using log-sum-exp; MAP predicts maximum posterior. Noise experiment adds independent Gaussian measurement error to F1/F2 and integrates it into each Gaussian likelihood by adding noise variance to the covariance. This is a known-noise ideal observer, not a model of actual auditory degradation. Same noise draw is shared across models and scaled across levels. Report accuracy, balanced accuracy, negative log likelihood and multiclass Brier score; calibration plot uses top-label confidence at zero noise. Outputs include split tables, predictions, metrics and figures. No inference about human behavior without behavioral data.

## Smoke test
`python smoke_test.py` creates synthetic data in a temporary directory and executes the pipeline. Synthetic outputs are not corpus results.
