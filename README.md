# URL Sentinel

Offline phishing URL risk analyzer built with Python, scikit-learn, and Streamlit. Scores URLs purely from raw URL text without visiting, pinging, or scraping external webpages.

## Features
- Single URL scanner with Low (< 30%), Medium (30%-70%), and High (>= 70%) risk bands
- Side-by-side comparison of TF-IDF + Logistic Regression (primary) and Lexical Random Forest
- Per-URL top character n-gram explanations and 13 plain-English lexical signals
- Batch scanner for pasted URLs or CSV uploads (`URL` column) with CSV export
- Evaluation tab loading locked test metrics and Module 05 diagnostic charts

## Dataset and Split
- Dataset: UCI PhiUSIIL Phishing URL Dataset (235,370 cleaned URLs across 219,094 unique hostnames)
- Split: 70% / 15% / 15% stratified and grouped by hostname (zero domain overlap)

## Locked Test Results (35,806 Unseen URLs)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TF-IDF (3-5) + Logistic Regression (Primary) | 99.61% | 1.0000 | 0.9911 | 0.9955 | 0.9985 | 0.9989 |
| Lexical (13 Features) + Random Forest | 99.79% | 0.9998 | 0.9954 | 0.9976 | 0.9984 | 0.9988 |

## Known Limitations
- **Offline URL-only scope:** No live DNS, SSL certificate, or webpage content checks.
- **PhiUSIIL homepage bias:** Legitimate examples in PhiUSIIL are mostly bare `https://www.` homepages, so safe deep links (paths, queries, or `/@` handles) can score as high risk. Stripping protocol/`www.` reduced validation accuracy from 99.59% to 90.11%, and hostname-only classification scored 85.95%.

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
