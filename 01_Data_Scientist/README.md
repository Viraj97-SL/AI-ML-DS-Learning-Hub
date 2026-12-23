# Data Scientist Learning Track

> **"Turn data into decisions that move the world."**

Data Scientists extract insights from data, build predictive models, and communicate findings to drive business decisions. This track takes you from complete beginner to job-ready Data Scientist.

> **Library versions (updated 22 December 2026):** The notebooks in this track were re-run against pandas 3.1, NumPy 2.5, scikit-learn 1.10 and Matplotlib 3.11, and fixed where those releases broke older code. If you follow an outside tutorial or book written before 2026 and hit errors, the [Library Upgrade Guide](../04_Foundations/programming/library_upgrade_guide_2026.md) lists the fix for each one. Use Python 3.12 or newer.

---

## Track Overview

```
PHASE 1: Foundations (2-3 months)
    Python → SQL → Statistics → EDA
         ↓
PHASE 2: Core ML (3-4 months)
    ML Algorithms → Feature Engineering → Model Evaluation → Visualization
         ↓
PHASE 3: Advanced (4-6 months)
    Deep Learning → NLP → Time Series → Experiment Design
         ↓
PHASE 4: Portfolio & Career
    End-to-end Projects → Interview Prep → Job Search
```

---

## Prerequisites

Before starting this track, make sure you have:

- [ ] Basic Python programming (loops, functions, data structures)
- [ ] Basic SQL (SELECT, JOIN, GROUP BY)
- [ ] High school math comfort level (algebra, basic stats)
- [ ] A computer with Python 3.10+ installed

> **Don't have these?** Start at [Foundations →](../04_Foundations/)

---

## Skills You Will Build

### Technical Skills
| Category | Skills |
|----------|--------|
| Programming | Python, SQL, R (optional) |
| Data Manipulation | pandas, NumPy, polars |
| Visualization | matplotlib, seaborn, Plotly, Tableau |
| Statistics | Hypothesis testing, regression, Bayesian inference |
| Machine Learning | scikit-learn, XGBoost, LightGBM |
| Deep Learning | PyTorch, TensorFlow, Keras (overview) |
| NLP | NLTK, spaCy, Transformers (basics) |
| Big Data | Spark (basics), SQL on cloud |
| Version Control | Git, DVC |
| Cloud | AWS/GCP/Azure data services (basics) |

### Soft Skills
- Data storytelling and visualization
- Stakeholder communication (explaining ML to non-technical audiences)
- Problem framing and hypothesis formation
- Experimental design and statistical rigor
- Business acumen and domain knowledge

---

## Beginner Phase — Foundations

**Goal:** Be able to load, clean, analyze, and visualize any dataset confidently.

**Duration:** 2-3 months (10-15 hrs/week)

### What You'll Learn
1. Python for Data Science
2. Data manipulation with pandas and NumPy
3. Statistics and probability fundamentals
4. Exploratory Data Analysis (EDA)
5. Data visualization
6. SQL for data analysis

### Learning Path

| Week | Topic | Resource | Practice |
|------|-------|----------|----------|
| 1-2 | Python for DS refresher | [Python for DS](../04_Foundations/programming/python_for_ds.md) | [Exercises](beginner/01_python_exercises.ipynb) |
| 3-4 | pandas & NumPy | [Data Manipulation Guide](beginner/02_pandas_numpy.ipynb) | Analyze Titanic dataset |
| 5-6 | Statistics Foundations | [Stats Guide](../04_Foundations/statistics/) | [Stats Notebook](beginner/03_statistics_fundamentals.ipynb) |
| 7-8 | Data Visualization | [Visualization Guide](beginner/04_data_visualization.ipynb) | Create 10 chart types |
| 9-10 | EDA Workflow | [EDA Notebook](beginner/05_eda_workflow.ipynb) | Full EDA on 2 datasets |
| 11-12 | SQL for Analysis | [SQL Guide](../04_Foundations/programming/sql_basics.md) | [SQL Exercises](beginner/06_sql_exercises.ipynb) |

**[→ Start Beginner Phase](beginner/)**

---

## Intermediate Phase — Core Machine Learning

**Goal:** Build, evaluate, and improve ML models for real-world problems.

**Duration:** 3-4 months (10-15 hrs/week)

### What You'll Learn
1. ML fundamentals and theory
2. Supervised learning algorithms
3. Unsupervised learning
4. Feature engineering
5. Model evaluation and validation
6. Introduction to ensemble methods

### Learning Path

| Week | Topic | Resource | Practice |
|------|-------|----------|----------|
| 1-2 | ML Fundamentals | [ML Overview](intermediate/01_ml_fundamentals.ipynb) | Implement linear regression from scratch |
| 3-4 | Supervised Learning | [Classification & Regression](intermediate/02_supervised_learning.ipynb) | Kaggle House Prices |
| 5-6 | Feature Engineering | [Feature Engineering Guide](intermediate/03_feature_engineering.ipynb) | Engineer 10 new features |
| 7-8 | Model Evaluation | [Evaluation Metrics](intermediate/04_model_evaluation.ipynb) | Cross-validate 5 models |
| 9-10 | Ensemble Methods | [Ensembles Guide](intermediate/05_ensemble_methods.ipynb) | XGBoost competition entry |
| 11-12 | Unsupervised Learning | [Clustering & Dimensionality](intermediate/06_unsupervised_learning.ipynb) | Customer segmentation project |
| 13-14 | ML Pipelines | [sklearn Pipelines](intermediate/07_ml_pipelines.ipynb) | Build production-ready pipeline |

**[→ Start Intermediate Phase](intermediate/)**

---

## Advanced Phase — Specialization & Depth

**Goal:** Develop expertise in one or more specialized areas of data science.

**Duration:** 4-6 months (10-15 hrs/week)

### What You'll Learn
1. Deep Learning fundamentals
2. Natural Language Processing
3. Computer Vision (overview)
4. Time Series analysis
5. Bayesian Statistics
6. Causal Inference and A/B Testing
7. Model interpretability (XAI)

### Learning Path

| Week | Topic | Resource | Practice |
|------|-------|----------|----------|
| 1-3 | Deep Learning Intro | [Deep Learning Guide](advanced/01_deep_learning_intro.ipynb) | Train neural network from scratch |
| 4-6 | NLP Fundamentals | [NLP Guide](advanced/02_nlp_fundamentals.ipynb) | Sentiment analysis project |
| 7-9 | Time Series | [Time Series Guide](advanced/03_time_series.ipynb) | Sales forecasting project |
| 10-12 | A/B Testing & Experimentation | [Experiment Design Guide](advanced/04_ab_testing_advanced.ipynb) | Design and analyze experiment |
| 13-15 | Bayesian Statistics | [Bayesian Guide](advanced/05_bayesian_statistics.ipynb) | Bayesian A/B test |
| 16-18 | Model Interpretability | [XAI Guide](advanced/06_model_interpretability.ipynb) | Explain black-box model |
| 19-21 | Causal Inference | [Causality Guide](advanced/07_causal_inference.ipynb) | Propensity score matching |
| 22-24 | Computer Vision | [Computer Vision Guide](advanced/08_computer_vision.ipynb) | Train a CNN from scratch on digits |
| — | Reinforcement Learning Fundamentals: MDPs, Q-Learning, and Policy Gradients | [Reinforcement Learning Fundamentals: MDPs, Q-Learning, and Policy Gradients](advanced/09_reinforcement_learning_fundamentals_mdps_q_learning_and_poli.ipynb) | — |

**[→ Start Advanced Phase](advanced/)**

---

## Projects

Portfolio projects are what get you hired. Build at least 3-5 of these:

### Beginner Projects
- [ ] Titanic Survival Analysis (EDA + classification)
- [ ] Movie Recommendation Analysis (collaborative filtering)
- [ ] COVID-19 Dashboard (data viz + storytelling)

### Intermediate Projects
- [ ] House Price Prediction (full ML pipeline)
- [ ] Customer Churn Prediction (classification + business framing)
- [ ] Credit Card Fraud Detection (imbalanced classification)
- [ ] E-commerce Customer Segmentation (clustering + insights)

### Advanced Projects
- [ ] NLP: News Category Classifier with BERT
- [ ] Time Series: Stock Price Forecasting with LSTM
- [ ] A/B Test: Marketing Campaign Analysis with Causal Inference
- [ ] End-to-end: Choose a domain you care about + a real dataset

**[→ See All Projects](projects/)**

---

## Skills Checklist

Use this to track your progress. Fork this repo and check off as you complete each item.

### Beginner Level
- [ ] Can load and clean a messy CSV file with pandas
- [ ] Can write SQL queries with JOINs and aggregations
- [ ] Understand mean, median, standard deviation, variance
- [ ] Can create 5+ different chart types (line, bar, scatter, heatmap, histogram)
- [ ] Can perform a basic EDA and write a summary
- [ ] Understand normal distribution, central limit theorem
- [ ] Can explain p-value to a non-technical person
- [ ] Have completed 1 end-to-end EDA project

### Intermediate Level
- [ ] Can implement linear and logistic regression
- [ ] Understand bias-variance tradeoff
- [ ] Can tune hyperparameters with cross-validation
- [ ] Know when to use which algorithm (decision tree vs SVM vs XGBoost)
- [ ] Can engineer features from raw data
- [ ] Understand precision, recall, F1, AUC-ROC
- [ ] Have competed in a Kaggle competition
- [ ] Can build an sklearn Pipeline
- [ ] Have completed 2 ML projects

### Advanced Level
- [ ] Understand backpropagation and gradient descent
- [ ] Can fine-tune a pre-trained NLP model
- [ ] Can build and evaluate time series models
- [ ] Understand SHAP values and model explainability
- [ ] Can design and analyze A/B tests statistically
- [ ] Understand Bayesian inference
- [ ] Have 3+ portfolio projects on GitHub
- [ ] Have written a technical blog post about a DS topic

---

## Recommended Learning Resources

### Free Books
| Book | Author | Link |
|------|--------|------|
| Python Data Science Handbook | Jake VanderPlas | [Free on GitHub](https://github.com/jakevdp/PythonDataScienceHandbook) |
| Hands-on ML with Scikit-Learn, Keras, TF | Aurélien Géron | [GitHub notebooks](https://github.com/ageron/handson-ml3) |
| Dive into Deep Learning | Zhang et al. | [d2l.ai](https://d2l.ai) |
| Think Stats | Allen Downey | [Green Tea Press (free)](https://greenteapress.com/thinkstats/) |
| The Elements of Statistical Learning | Hastie et al. | [Free PDF (official)](https://hastie.su.domains/ElemStatLearn/) |

### Free Courses
| Course | Platform | Duration |
|--------|----------|----------|
| Machine Learning Specialization | Coursera (Andrew Ng) | 3 months |
| Data Science for Beginners | Microsoft GitHub | 10 weeks |
| Practical Deep Learning for Coders | fast.ai | 14 weeks |
| Kaggle Learn | Kaggle | Self-paced |
| Statistics and Data Science MicroMasters | edX (MIT) | 1 year part-time |

### Practice Platforms
- [Kaggle](https://kaggle.com) — Competitions and datasets
- [LeetCode](https://leetcode.com) — SQL and Python practice
- [Mode Analytics](https://mode.com) — SQL for analysis
- [StrataScratch](https://stratascratch.com) — DS interview questions

### Certifications Worth Getting
- ~~Microsoft Certified: Azure Data Scientist Associate (DP-100)~~ — retired; check Microsoft Learn for its current replacement
- Google Advanced Data Analytics Professional Certificate
- IBM Data Science Professional Certificate
- AWS Certified Machine Learning Engineer — Associate (if working cloud-side; the ML Specialty exam was retired on 31 March 2026)

---

## Interview Preparation

- [DS Interview Questions →](../06_Interview_Prep/data_scientist/)
- Focus areas: Statistics, ML algorithms, SQL, case studies, coding

---

*Back to: [Main README](../README.md) | [Role Comparison](../00_Overview/role_comparison.md)*
