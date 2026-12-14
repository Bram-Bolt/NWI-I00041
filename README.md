# NWI-I00041

Note: this repository will be made private when assessment is finished.

## Supportive analysis code for the RU Information Retrieval course. 

Data folder contains collected data.

Notebooks contain notebooks to run experiment.

Q-learning folder.

Output folders save plots and policies.

## Abstract
Deep research agents (DRAs) combine reasoning with retrieval. However, they often stagnate: extra search iterations stop improving the answer while still adding cost. Current retrieval-aware controllers counter this with LLM calls at every step, which is expensive. We study a lightweight alternative: a tabular controller, trained offline with fitted Q-iteration on cheap retrieval-trajectory signals, that decides when Search-R1 should stop searching. Its reward is article coverage minus a per-search cost. After reproducing TRQA with BM25+MiniLM-L6 under limited compute, we trained on 169 Wiki1 trajectories. In live runs on TRQA-Ecommerce the controller used 49\% fewer searches than no control (8.03 vs.\ 15.79) at relatively similar answer quality, with a significant drop only at 90\% soft-match tolerance