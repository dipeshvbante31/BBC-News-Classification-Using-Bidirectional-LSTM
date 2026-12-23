# BBC News Classification Using Bidirectional LSTM

A Deep Learning project that classifies BBC news articles into five categories using a **Bidirectional Long Short-Term Memory (BiLSTM)** neural network.

The project uses TensorFlow/Keras for model development and Streamlit to provide an interactive web application for news classification.

## Project Overview

This model analyzes the textual content of a news article and predicts which category it belongs to.

The model supports five categories:

- Business
- Entertainment
- Politics
- Sport
- Tech

**Dataset:** BBC Full Text Dataset  
**Total Articles:** 2,225  
**Model:** Bidirectional LSTM  
**Framework:** TensorFlow / Keras  
**Interface:** Streamlit  
**Test Accuracy:** 94.38%

## Model Architecture

The neural network consists of the following layers:

1. **Embedding Layer** – Converts words into dense numerical vectors.
2. **Bidirectional LSTM Layer** – Processes text in both forward and backward directions to capture contextual information.
3. **Dropout Layer** – Helps reduce overfitting.
4. **Dense Layer** – Learns higher-level features.
5. **Output Layer** – Uses Softmax activation to predict one of the five news categories.

### Architecture Configuration

| Parameter | Value |
|---|---|
| Embedding Dimension | 128 |
| LSTM Units | 64 per direction |
| Dropout | 0.3 |
| Maximum Sequence Length | 750 |
| Output Classes | 5 |
| Optimizer | Adam |
| Loss Function | Sparse Categorical Crossentropy |

## Model Performance

The model achieved the following results on the test dataset:

| Metric | Score |
|---|---:|
| Test Accuracy | 94.38% |
| Test Loss | 0.2090 |
| Macro F1-Score | 0.94 |
| Weighted F1-Score | 0.94 |

### Classification Results

| Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Business | 0.95 | 0.96 | 0.96 |
| Entertainment | 0.84 | 0.94 | 0.88 |
| Politics | 0.97 | 0.87 | 0.92 |
| Sport | 0.99 | 0.98 | 0.99 |
| Tech | 0.96 | 0.96 | 0.96 |

## Project Structure

```text
bidirectional_rnn/
│
├── dataset/
│   └── bbc/
│       ├── business/
│       ├── entertainment/
│       ├── politics/
│       ├── sport/
│       └── tech/
│
├── app.py
├── expriments.ipynb
├── bbc_news_bilstm.keras
├── tokenizer.pkl
├── label_encoder.pkl
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/dipeshvbante31/BBC-News-Classification-using-Bidirectional-LSTM.git
```

### 2. Navigate to the Project Folder

```bash
cd BBC-News-Classification-using-Bidirectional-LSTM
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install tensorflow streamlit numpy pandas scikit-learn
```

### 6. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default browser.

## How to Use

1. Open the Streamlit application.
2. Enter or paste a news article into the text area.
3. Click the prediction button.
4. View the predicted news category.
5. Explore the confidence score and probability distribution.

## Technologies Used

- Python
- TensorFlow
- Keras
- Bidirectional LSTM
- NumPy
- Pandas
- Scikit-learn
- Streamlit
- Jupyter Notebook

## Future Improvements

- Improve classification of articles containing multiple topics.
- Experiment with attention mechanisms.
- Compare BiLSTM with other deep learning architectures.
- Improve handling of padding and variable-length sequences.
- Deploy the application for public access.

## Developer

**Dipesh Bante**

Computer Engineering Student | Deep Learning & AI/ML Enthusiast

- GitHub: [@dipeshvbante31](https://github.com/dipeshvbante31)

## Acknowledgements

This project uses the BBC Full Text Dataset for educational and experimental purposes. Please retain the dataset's original attribution and comply with its applicable usage and redistribution terms.

---

**© 2026 Dipesh Bante. All Rights Reserved.**

*Built with Python, TensorFlow and a passion for Deep Learning.*