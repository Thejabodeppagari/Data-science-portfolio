# 🚀 Data Science & AI Portfolio

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange?logo=pytorch)](https://pytorch.org)
[![AWS](https://img.shields.io/badge/AWS-Deployed-yellow?logo=amazon-aws)](https://aws.amazon.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A collection of end-to-end AI/ML projects spanning NLP, Computer Vision, and Time Series Forecasting.

---

## 📁 Projects Overview

| Project | Domain | Tech Stack | Status |
|--------|--------|------------|--------|
| [Sentiment Analysis & Readability](#1-sentiment-analysis--readability) | NLP | Python, NLTK, TextBlob | ✅ Complete |
| [Egg Segmentation in Poultry Industry](#2-egg-segmentation-in-poultry-industry) | Computer Vision | YOLOv5, PyTorch, AWS | ✅ Complete |
| [Medical Inventory Optimization](#3-medical-inventory-optimization) | Forecasting | Python, MySQL, Streamlit | ✅ Complete |

---

## 1. Sentiment Analysis & Readability

📅 **Duration:** June 2023  
🎯 **Domain:** Natural Language Processing (NLP) for Financial Texts

### 📌 Objective
Conducted comprehensive text analysis to extract sentiment scores and readability metrics for financial documents, enabling data-driven decision-making.

### 🔧 Methods

**Sentiment Analysis:**
- Cleaned text using curated Stop Words Lists
- Built custom Positive/Negative word dictionaries from Master Dictionary
- Derived: `Positive Score`, `Negative Score`, `Polarity Score`, `Subjectivity Score`

**Readability Analysis:**
- Calculated `Average Sentence Length`, `Percentage of Complex Words`, `Fog Index`
- Additional: `Word Count`, `Syllable Count`, `Personal Pronouns`, `Average Word Length`

### 📂 Folder Structure
```
sentiment-analysis/
├── data/
│   ├── stop_words/          # Stop word lists
│   ├── master_dictionary/   # Positive & Negative word lists
│   └── articles/            # Input financial texts
├── outputs/
│   └── results.csv          # Final output with all metrics
├── sentiment_analysis.py    # Main analysis script
├── text_extractor.py        # Web scraping / text extraction
├── requirements.txt
└── README.md
```

### ▶️ Quick Start
```bash
cd sentiment-analysis
pip install -r requirements.txt
python text_extractor.py        # Extract articles
python sentiment_analysis.py   # Run analysis → outputs/results.csv
```

---

## 2. Egg Segmentation in Poultry Industry

📅 **Duration:** April – May 2023  
🏢 **Associated with:** INNODATATICS  
🎯 **Domain:** Computer Vision / Object Detection

### 📌 Business Problem
Manual egg counting was slow and error-prone. The client needed automated, real-time detection and color-based segmentation.

### 💡 Solution
AI-based egg segmentation using **YOLOv5** trained on Roboflow-preprocessed images, deployed on **AWS**.

### 🛠️ Tech Stack
| Component | Technology |
|-----------|-----------|
| Dataset | Roboflow |
| Language | Python |
| Framework | PyTorch |
| Algorithm | YOLOv5 |
| Deployment | AWS EC2 + S3 |

### 📂 Folder Structure
```
egg-segmentation/
├── data/
│   └── images/              # Training images
├── models/
│   └── best.pt              # Trained YOLOv5 weights
├── outputs/
│   └── detections/          # Inference results
├── train.py                 # Model training
├── detect.py                # Run inference
├── utils.py                 # Helper functions
├── requirements.txt
└── README.md
```

### ▶️ Quick Start
```bash
cd egg-segmentation
pip install -r requirements.txt
python train.py --data data.yaml --epochs 100 --weights yolov5s.pt
python detect.py --source data/images/ --weights models/best.pt
```

### 📈 Business Benefits
- ✅ Automated egg counting → Reduced labor costs
- ✅ Accurate color-based classification → Better QC
- ✅ Real-time live camera tracking

---

## 3. Medical Inventory Optimization

📅 **Duration:** January – April 2023  
🏢 **Associated with:** INNODATATICS  
🎯 **Domain:** Time Series Forecasting & Inventory Management

### 📌 Business Problem
Client faced stockouts and excess inventory due to poor demand visibility across multiple drug types and regions.

### 💡 Solution
ML-based demand forecasting tool with a **Streamlit** dashboard for real-time inventory tracking.

### 🛠️ Tech Stack
| Component | Technology |
|-----------|-----------|
| Database | MySQL |
| Language | Python |
| Visualization | Power BI, Tableau, Streamlit |
| ML Models | Prophet, ARIMA, XGBoost |

### 📂 Folder Structure
```
medical-inventory/
├── data/
│   └── inventory_data.csv   # Historical data
├── models/
│   ├── forecasting_model.py # ML forecasting
│   └── trained_model.pkl    # Saved model
├── dashboard/
│   └── app.py               # Streamlit dashboard
├── db_connector.py          # MySQL connection
├── requirements.txt
└── README.md
```

### ▶️ Quick Start
```bash
cd medical-inventory
pip install -r requirements.txt
python models/forecasting_model.py   # Train model
streamlit run dashboard/app.py       # Launch dashboard
```

### 📈 Business Benefits
- ✅ Reduced stockouts and excess inventory
- ✅ Accurate demand forecasting → Lower operational costs
- ✅ Real-time inventory dashboard

---

## 🧰 Global Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn torch torchvision
pip install streamlit plotly sqlalchemy pymysql prophet xgboost
pip install nltk textblob roboflow ultralytics
```

---

## 👤 Author

Theja Bodeppagri  
📧 tejabodeppagari@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/theja-bodeppagari-b22590255/) | [GitHub](https://github.com/Thejabodeppagari)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
