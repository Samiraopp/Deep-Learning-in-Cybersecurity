# Operation Night Shift

## Folders

    notebooks/    the five notebooks (run in order)
    src/          data loading, models, training loop
    checkpoints/  trained CNN and GRU, both baselines, thresholds
    redteam/      the ten red-team URLs and their scores
    results/      training histories, test tables, predict.py outputs

## Quick start

Use Python 3.12 and run these commands from the extracted folder.

    python -m pip install -r requirements.txt
    python predict.py redteam/redteam_urls.csv results/urls_out.csv
    python predict.py results/blocks.csv results/blocks_out.csv
    python -m nbclassic

The two predict commands work immediately with the saved models.

## Live scoring

    python predict.py input.csv output.csv

Supply a url column or an events column with space-separated event IDs such as
E5 E22 E5 E11 E9. The tool preserves input rows and adds score and alert.
Positive labels mean phishing or anomaly. All ten manual cases use reserved
.test names. Treat URLs as text only. Never open or resolve them.
The first five rows are strings with phishing intent (brand imitation and lures).
The last five represent benign public information pages.
These selected errors illustrate model limitations. They do not estimate prevalence.

## Run order (trains everything from the datasets)

Put PhiUSIIL_Phishing_URL_Dataset.csv and the folder preprocessed/ from HDFS_v1.zip
in the parent folder of this project:

- https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
- https://zenodo.org/records/8196385

preprocessed/ must contain Event_traces.csv, anomaly_label.csv and HDFS.log_templates.csv.
Then run `python -m nbclassic` and execute the notebooks in order:

1. 01_urls_baseline - data, split, TF-IDF baseline (saves checkpoints/url.joblib)
2. 02_char_cnn - trains the CNN (checkpoints/cnn.pt) and evaluates both URL models
3. 03_redteam - red-team scores (redteam/redteam_scored.csv)
4. 04_hdfs_rnn - count baseline (checkpoints/counts.joblib), trains the GRU (checkpoints/gru.pt), tests, examples
5. 05_handover - predict.py on both files and the forecast

Running them replaces the saved models. All seeds are 42. The datasets are not included.
