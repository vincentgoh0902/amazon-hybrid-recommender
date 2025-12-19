# Amazon Hybrid Recommendation Engine

### A "Graph + NLP" Recommender System for Amazon Electronics

This project implements a **Hybrid Recommender System** that combines **Graph Neural Networks (LightGCN)** with **Semantic Search (BERT)** to solve the classic "Cold Start" problem in e-commerce.

It is designed to handle two distinct user scenarios:

1. **Warm Start (Existing Users):** Uses collaborative filtering on the graph to recommend items based on purchase history.
2. **Cold Start (New Users):** Uses a "Hybrid Pivot" strategy—first matching intent via BERT (NLP), then pivoting to the graph to find behavioral complements.

---

## 1. Project Rationale

### The Problem

Traditional recommender systems face two major failures:

* **The Cold Start Problem:** Collaborative Filtering (CF) fails for new users or new items because they have no interaction history (edges in the graph).
* **The "Context Blindness" Problem:** Standard graph models treat items as abstract IDs. They don't know that "Sony Headphones" and "Bose Headphones" are similar products, only that the same people bought them.

### The Solution: Hybrid Architecture

This system injects **Content Knowledge** (Text) into the **Behavioral Graph** (Structure).

* **Behavioral Layer:** A LightGCN (Light Graph Convolutional Network) learns user preferences from millions of purchase patterns.
* **Semantic Layer:** A Sentence-BERT model (`all-MiniLM-L6-v2`) encodes product titles into dense vectors.
* **The Fusion:** Instead of initialising the Graph with random noise, we "inject" the BERT vectors as the starting point. This gives the graph immediate "common sense" about product similarities before it even sees a single purchase.

---

## 2. The Dataset

* **Source:** Amazon Product Data (Electronics Category).
* **Scale Strategy:** To ensure graph connectivity and computational feasibility on local hardware:
* **Volume:** Processed **~33k products**, **~77k users**, and **~100k reviews**.
* **Filtering:** Applied **3-core filtering** in the training stage (retaining only users/products with at least 3 interactions).
* **Cleaning:** "Orphan" reviews (pointing to non-existent products) were removed to prevent index errors during graph construction.

---

## 3. Architecture & Handling of User States

The system dynamically switches algorithms based on the user's state.

| User State | Scenario | Algorithm Used | Logic |
| --- | --- | --- | --- |
| **Warm Start** | User has a purchase history (ID exists in Graph). | **Collaborative Filtering** (LightGCN) | "Users like you bought X." <br>

<br> *Propagates preferences across the graph structure.* |
| **Cold Start** | User is new OR has sparse history (< 3 purchases). | **Semantic Search** (BERT) | "This matches your search text." <br>

<br> *Encodes query to vector space for nearest neighbor lookup.* |
| **Hybrid Pivot** | User searches, but wants "related" items. | **Graph Pivot** (BERT \to Graph) | "People who viewed this Match also bought..." <br>

<br> *Uses BERT to find the entry point, then uses Graph embeddings to find complementary items.* |

---

## 4. Technical Pipeline

### A. Data Engineering

* **`0_convert_json_to_csv.py`:** Handles the raw JSON dump. It cleans currency strings (`"$19.99"` \to `19.99`), enforces referential integrity, and downsamples the massive dataset.
* **`1_export_for_training.py`:** The bridge between Data and AI. It applies the **"3-Core" filter** (removing sparse noise), translates string IDs (ASINs) into integer tensors, and constructs the `edge_index` ("skeleton" of the graph).

### B. NLP & Feature Engineering

* **`1b_encode_content.py`:** The "Brain" builder. It uses `SentenceTransformer` to convert every product title into a 384-dimensional vector. These vectors enable the system to "read" products it has never sold before, solving the Item Cold Start problem.

### C. Model Training

* **`2b_train_hybrid.py`:** The training loop.
* **Initialisation:** Instead of random weights, it loads the pre-computed BERT vectors into the Graph nodes.
* **Learning:** It runs LightGCN optimisation to learn latent user preferences, updating the embeddings based on purchase patterns.
* **Validation** Achieved an **AUC of 0.80** on the test set, indicating strong ability to distinguish positive user-item interactions from negative samples.
* **Outcome:** A `.pth` model file containing "Hybrid Embeddings" that capture both *what an item is* (Text) and *who buys it* (Graph).

### D. Evaluation

* **`3_evaluate_cold_start.py`:** A simulation script for the "Next Item Prediction" task.
* **Goal** Evaluate the quality of "Related Product" recommendations for cold-start scenarios.
* **Methodology** It hides the last item a user bought and attempts to predict it solely based on the semantic similarity to their previous purchase.
* **Result** Achieved a **Hit Rate @ 10 of 26.15%**.
* **Interpretation** In >26% of cases, the exact item a user bought next was found in the top 10 suggestions generated purely from the product's semantic meaning (without using the user's ID).

### E. Deployment (API & Dashboard)

* **`app.py` (FastAPI Backend):** The inference engine.
* **Optimisation:** Uses a `lifespan` manager to load heavy models into RAM once at startup, ensuring millisecond-latency responses.
* **Transparency:** Returns `display_reason` (User-friendly) and `algorithm` (Technical) tags in the JSON response, enabling the frontend to explain *why* a recommendation was made.
* **Honesty:** Returns the raw semantic similarity score, allowing the UI to flag low-confidence matches (e.g., if a user searches for "Pizza" in an Electronics database).

* **`dashboard.py` (Streamlit Frontend):** The interactive demo.
* **User Simulator:** Allows toggling between "Existing Customer" (History-based) and "New Visitor" (Search-based).
* **Confidence Guardrails:** Automatically warns the user if the semantic match score drops below **35%**, preventing "hallucinated" results for out-of-domain queries.
* **Tech Badges:** Visually labels each recommendation with the algorithm that produced it (e.g., `GRAPH PIVOT`, `SEMANTIC MATCH`).