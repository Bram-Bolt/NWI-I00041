# NWI-I00041

# Before We Get Stuck: Lightweight Retrieval-Aware Agent Control

![Assessment Repository](https://img.shields.io/badge/status-assessment%20repository-orange)

> [!IMPORTANT]
> This repository will be made private once the assessment is completed.

## Abstract

> Deep research agents (DRAs) combine reasoning with retrieval. However, they often stagnate: extra search iterations stop improving the answer while still adding cost. Current retrieval-aware controllers counter this with LLM calls at every step, which is expensive.

> We study a lightweight alternative: a tabular controller, trained offline with fitted Q-iteration on cheap retrieval-trajectory signals, that decides when Search-R1 should stop searching. Its reward is article coverage minus a per-search cost.

> After reproducing TRQA with BM25+MiniLM-L6 under limited compute, we trained on 169 Wiki1 trajectories. In live runs on TRQA-Ecommerce, the controller used **49% fewer searches** than no control (8.03 vs. 15.79) at relatively similar answer quality, with a significant drop only at 90% soft-match tolerance.

##  Contents

Data folder contains collected data.

Notebooks contains Jupyter notebooks used to run experiments and analyse results

Q-learning folder (Q-learning implementation and controller training code)

Output folders for generated plots, learned policies, and experiment outputs.

