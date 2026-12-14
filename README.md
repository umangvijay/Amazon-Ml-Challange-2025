# Product price prediction · Amazon ML Challenge 2025

This project studies how catalog descriptions and product images can help estimate prices. It combines text features, optional image embeddings and regression models, then compares validation errors before generating predictions.

## Inputs and configuration

The competition CSV files are not bundled. Obtain the authorized dataset and keep it outside the repository. The runner checks for `train.csv` and `test.csv` in the configured data directory. Keep sample identifiers intact and make sure the catalog text and training prices are available.

[config.json](config.json) contains absolute paths from the original development machine. Adjust the following in a local checkout before running the scripts.

| Setting | Local value to supply |
| --- | --- |
| `dataset_path` | Directory containing the training and test CSVs |
| `image_download_path` | Writable directory for images named by sample ID |
| `src_path` | Location of the challenge source utilities |
| `output_path` and `model_save_path` | Writable result and model directories |

## Run the pipeline

From the repository root on macOS or Linux, create an isolated environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Review the configured inputs before downloading images. The image helper makes network requests and requires disk space. Run it when using image features.

```bash
python download_images_helper.py
python run_enhanced_model.py
```

The runner reports the output location for `complete_test_out.csv`. Check that each test sample appears exactly once and that predictions are finite before using the file.

## How it works

1. [The runner](run_enhanced_model.py) checks dependencies, data files and image availability.
2. [The main pipeline](latest_complete_ml_pipeline.py) extracts attributes such as text length, quantity, brand and weight. Optional feature paths use ResNet50 and Sentence Transformers.
3. The pipeline compares regression models and ensembles. [pricing_model.py](pricing_model.py) contains additional modelling experiments.

## Evaluation and limitations

Compare MAE, RMSE, R² and SMAPE on the same validation split. Lower SMAPE indicates smaller relative error. Record the enabled feature sets, data split and random seed with each run. Competition scores require an actual submission, and local validation alone cannot establish a leaderboard result.

Missing images, unavailable model weights and hardware differences can change the features, runtime and results. For a controlled comparison, start with text features and add images while keeping the split fixed.

The [earlier experiment notes](https://github.com/umangvijay/Amazon-Ml-Challange-2025/blob/3fd77b20a2aaaff8192a0f84d68a90fb4a42bf36/README.md) preserve the original troubleshooting and model comparisons. Treat historical score targets and runtime estimates as unverified.
