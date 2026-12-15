# Email Spam Detector

[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://email-spam-detector-akash.streamlit.app/)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-LinearSVC-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

Classify email and message text as **spam** or **not spam** using a machine-learning web app built with Python, scikit-learn, and Streamlit.

> **[Launch the Live App](https://email-spam-detector-akash.streamlit.app/)** — No setup required.

---

## Quick Navigation

- [Features](#features)
- [How It Works](#how-it-works)
- [Getting Started](#getting-started)
- [Usage Guide](#usage-guide)
- [Dataset Format](#dataset-format)
- [Project Structure](#project-structure)

---

## Features

- **Flexible Data Input:** Load the included `emails_dataset.csv` or upload your own CSV dataset.
- **Data Overview:** Automatically cleans records and displays spam vs. not-spam counts.
- **Model Training & Evaluation:** Vectorizes text with TF-IDF (unigrams and bigrams) and trains a `LinearSVC` classifier, reporting test accuracy.
- **Real-Time Prediction:** Classify any email or message text as spam or not spam.
- **Feedback & Retraining:** Submit corrections on predictions and retrain the model with the updated dataset.
- **CLI Support:** Includes `cli.py` for training and interactive predictions from the terminal.

## How It Works

<details>
<summary>Click to expand the ML pipeline</summary>

1. **Text Cleaning:** Removes missing or invalid rows and prepares the `text` and `spam` columns.
2. **Feature Extraction:** Converts raw text into TF-IDF features using single words (unigrams) and two-word phrases (bigrams).
3. **Classification:** Trains a `LinearSVC` (Linear Support Vector Machine) model on the vectorized features.
4. **Continuous Improvement:** User feedback on predictions can be added to the dataset to retrain the model.

</details>

## Getting Started

### Prerequisites

- Python 3.11
- Dependencies listed in [`requirements.txt`](requirements.txt)

### Run Locally

```bash
git clone https://github.com/akashkushwaha1092-ctrl/Email-Spam-Detector.git
cd Email-Spam-Detector
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

Open the local URL printed in the terminal (typically `http://localhost:8501`).

<details>
<summary>Prefer the command line? Click for CLI instructions</summary>

Run the interactive terminal version:

```bash
py cli.py
```

</details>

## Usage Guide

1. Use the included dataset or upload a custom CSV file.
2. Click **Train Spam Detection Model** (requires at least 10 valid records).
3. Enter an email or message and click **Detect Spam**.
4. Optionally submit feedback on the prediction and click **Retrain Model**.

## Dataset Format

Uploaded CSV files must include the following columns:

| Column | Description | Example |
| --- | --- | --- |
| `text` | Email or message content | `You have won a prize!` |
| `spam` | Class label (`1` = spam, `0` = not spam) | `1` |

<details>
<summary>View sample CSV snippet</summary>

```csv
text,spam
"Congratulations! You have won a free gift card.",1
"Hi team, please find the meeting notes attached.",0
```

</details>

## Project Structure

```text
├── app.py
├── cli.py
├── emails_dataset.csv
├── requirements.txt
├── runtime.txt
└── .streamlit/
    └── config.toml
```
