# Lightweight Multimodal Recommender System

## Project Overview

This project implements a lightweight multimodal recommendation system designed to handle:

- Cold-Start Problem (CSP)
- Missing-Modality Scenario (MMS)

using text and image features.

The system combines TF-IDF text embeddings and MobileNet image embeddings using multimodal fusion strategies to generate recommendations efficiently without requiring GPU-heavy deep learning architectures.

This work was developed as part of an MSc Artificial Intelligence thesis project.

---

# Problem Statement

Traditional collaborative filtering recommender systems struggle when:

- new items have little or no interaction history,
- product information becomes incomplete,
- or datasets contain missing descriptions and images.

Modern deep learning recommender systems solve these problems using transformers, Graph Neural Networks, or reconstruction models, but these methods are computationally expensive.

This project investigates whether lightweight multimodal recommendation approaches can still provide stable recommendation performance under practical constraints.

---

# Features

- Text-only recommendation
- Image-only recommendation
- Early fusion recommendation
- Weighted late fusion
- Cold-start recommendation
- Missing-modality simulation
- Streamlit interactive demo
- Cosine similarity recommendation pipeline

---

# Tech Stack

## Languages & Frameworks
- Python
- Streamlit

## Libraries
- Pandas
- NumPy
- scikit-learn
- TensorFlow / Keras
- Matplotlib

## Recommendation Techniques
- TF-IDF (Term Frequency–Inverse Document Frequency)
- MobileNet embeddings
- SVD (Singular Value Decomposition)
- PCA (Principal Component Analysis)
- Cosine Similarity
- Early Fusion
- Weighted Late Fusion

---

# Methodology

## Step 1 — Data Collection

Two datasets were used:

### MovieLens
Used initially to validate the recommendation pipeline in a simpler environment.

### Amazon Electronics
Used as the primary multimodal dataset containing:
- product text,
- metadata,
- interaction history,
- and image information.

---

## Step 2 — Feature Extraction

### Text Features
TF-IDF was used to convert textual product information into numerical vectors.

### Image Features
MobileNet was used as a pretrained CNN feature extractor for generating image embeddings.

---

## Step 3 — Dimensionality Reduction

- SVD applied to text embeddings
- PCA applied to image embeddings

to reduce computational complexity.

---

## Step 4 — Multimodal Fusion

Two fusion strategies were implemented:

### Early Fusion
Text and image embeddings combined into one vector before similarity computation.

### Weighted Late Fusion
Text similarity and image similarity computed separately and combined using weighting parameter alpha.

---

## Step 5 — Recommendation

Cosine similarity used to generate Top-K recommendations.

---

# Experimental Settings

Experiments were conducted under:

- Full-modality setting
- Missing-modality setting
- Cold-start setting
- Combined CSP + MMS setting

---

# Results

Multimodal fusion consistently outperformed single-modality recommendation under:
- full-modality conditions,
- missing-modality conditions,
- and cold-start conditions.

The experiments demonstrated that lightweight multimodal recommendation can remain stable without relying on GPU-heavy architectures.

---

# Repository Structure

```text
lightweight-multimodal-recommender/
│
├── app.py
├── requirements.txt
├── screenshots/
├── src/
└── results/
```

---

# Screenshots

## Streamlit Interface

Add screenshots here:
- main dashboard
- recommendation output
- cold-start demonstration
- missing-modality demonstration

---

# How to Run

## Install dependencies

```bash
pip install -r requirements.txt
```

## Run Streamlit app

```bash
streamlit run app.py
```

---

# Future Improvements

- Runtime benchmarking
- Additional datasets
- Missing image experiments
- Lightweight neural fusion
- Scalability analysis
- Cross-domain recommendation evaluation

---

# Author

Samiksha Dnyaneshwar Gharge  
MSc Artificial Intelligence  
Munster Technological University
