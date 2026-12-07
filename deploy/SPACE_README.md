---
title: Retail Visual Search
emoji: 🛒
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: Upload a product photo, get the 10 most similar products
---

# Retail Visual Search

Upload a photo of a pharmacy or grocery product and get the ten most visually similar
products from a 10,000-item catalogue, with cosine scores and per-stage latency.

- **Embeddings:** CLIP ViT-B/32, SigLIP 2 B/16, DINOv2 ViT-B/14 (switchable)
- **Indexes:** FAISS Flat, FAISS HNSW, and pgvector HNSW running in Postgres inside this container
- **Code, benchmark and write-up:** https://github.com/Sanjiv01/retail-visual-search

Product images and data: Open Food Facts / Open Beauty Facts contributors (ODbL, CC BY-SA).
