# NLP Assignment – Word Embeddings and Context Search Engine

This project implements Word2Vec and GloVe word embedding models from scratch, evaluates them using standard NLP benchmarks, and builds a web-based application to retrieve similar textual contexts using dot-product similarity.


# Repository Structure - 

Main.ipynb        → All experiments and training
app/app.py        → Flask web application
search_data.pt    → Precomputed vectors
README.md         → Documentation
---

## Dataset

We use the **Reuters news corpus from NLTK**, which is a publicly available and reputable dataset.

Source: https://www.nltk.org/book/ch02.html

---

## Task 1 – Preparation and Training

### Papers Studied
- Word2Vec: https://arxiv.org/pdf/1301.3781.pdf  
- GloVe: https://aclanthology.org/D14-1162.pdf  

### Implemented Models
- Word2Vec Skip-gram (Full Softmax)
- Word2Vec Skip-gram with Negative Sampling
- GloVe

### Features
- Dynamic window size (default = 2)
- Vocabulary construction
- Training pair generation
- Gradient updates
- Co-occurrence matrix for GloVe
- Training loss tracking
- Training time measurement

All models were implemented from scratch without using pretrained embeddings.

---

## Task 2 – Model Comparison and Analysis

### 2.1 Training Time and Loss

| Model | Window | Dim | Training Time (s) | Total Time (s) | Final Loss |
|------|--------|-----|------------------|---------------|-----------|
| Skip-gram | 2 | 100 | 693.83 | 693.83 | 14.6086 |
| Skip-gram NEG | 2 | 100 | 12.94 | 12.94 | 4.0048 |
| GloVe | 2 | 100 | 1.60 | 3.18 | 0.1442 |

---

### 2.2 Word Analogy Evaluation

Dataset:  
https://www.fit.vutbr.cz/~imikolov/rnnlm/word-test.v1.txt  

Used categories:
- capital-common-countries (semantic)
- gram7-past-tense (syntactic)

| Model | Syntactic Accuracy | Semantic Accuracy |
|------|-------------------|------------------|
| Skipgram | 0.00 | 0.00 |
| Skipgram (NEG) | 0.00 | 0.00 |
| GloVe | 0.00 | 0.00 |
| GloVe (Gensim) | 55.45 | 0.00 |

Due to limited corpus size, scratch-trained models could not learn strong analogy relations.

---

### 2.3 Word Similarity Evaluation

Dataset:  
http://alfonseca.org/eng/research/wordsim353.html  

Metric: Spearman Correlation

| Model | Spearman | MSE | Skipped |
|------|----------|-----|---------|
| Skipgram | 0.026 | 37.289 | 114 |
| Skipgram (NEG) | 0.026 | 37.289 | 114 |
| GloVe | -0.036 | 38.501 | 114 |
| GloVe (gensim) | 0.536 | 33.298 | 0 |

Pretrained GloVe shows strong correlation with human judgment.

---

### Final Comparison Table

| Model | Window | Loss | Time | Syn Acc | Sem Acc | Spearman | MSE |
|------|--------|------|------|--------|--------|----------|-----|
| Skipgram | 2 | 14.61 | 693.83 | 0 | 0 | 0.026 | 37.29 |
| Skipgram NEG | 2 | 4.00 | 12.94 | 0 | 0 | 0.026 | 37.29 |
| GloVe | 2 | 0.144 | 1.60 | 0 | 0 | -0.036 | 38.50 |
| GloVe (gensim) | - | - | - | 55.45 | 0 | 0.536 | 33.30 |

---
# Observations

Scratch models perform poorly due to limited corpus size.

Negative sampling improves training efficiency.

GloVe converges fastest.

Pretrained embeddings outperform scratch models.

Dot-product search successfully retrieves relevant contexts.

# Conclusion

This project demonstrates the full pipeline of training word embeddings from scratch, evaluating them using intrinsic benchmarks, and deploying them in a real-world web application. The results highlight the importance of dataset size, training strategy, and pretrained embeddings for semantic quality in NLP systems.


## Task 3 – Context Search Web Application

A Flask-based web application was developed to retrieve similar textual contexts using dot-product similarity.

### Features
- Query input box
- Model selection (Skipgram, Skipgram NEG, GloVe)
- Dot-product similarity
- Top-10 results display
- Real-time inference

---

### How It Works

1. Convert query into embedding vector.
2. Compute dot product with each context vector.
3. Rank by similarity score.
4. Display top 10 most similar sentences.

---

### Run Web App

```bash
python app.py


