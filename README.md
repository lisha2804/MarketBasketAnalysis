# MarketBasketAnalysis
Market basket and cross-sell analysis using association rules, sequential patterns and an autoencoder

## What this project does
Company asked which of its products are bought together, and whether this changes by channel, season or brand. The notebook:

1. Cleans the order data and builds order baskets and customer baskets.
2. Finds frequent itemsets with Apriori and FP-Growth (`mlxtend`) and compares them.
3. Keeps only pairs that pass four reliability checks, including a hypergeometric test with Bonferroni correction.
4. Tests channel, season and brand differences with Fisher's exact test.
5. Finds what repeat customers buy next with sequential pattern mining.
6. Compares a denoising autoencoder (PyTorch) with simple baselines (most popular, co-occurrence, EASE).
7. Backtests 2025 patterns on 2026 orders and repeats the method on a second Loft 25 dataset.


## How to run
1. Open the notebook in Google Colab.
2. Upload the data files when the first cell asks for them.
3. Choose **Runtime, Restart and run all**.

## Libraries
`pandas`, `numpy`, `matplotlib`, `mlxtend`, `scipy`, `torch`.
