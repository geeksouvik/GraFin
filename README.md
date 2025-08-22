# GraFiN-Gen MVP

Minimal viable implementation proving LASSO graph learning outperforms baselines.

## MVP Scope
- **10 assets** (2 per sector) instead of 193
- **AR(1) generators** instead of Fin-GAN  
- **2018-2023 data** (6 years)
- **Core algorithms only**

## Quick Start
Step 1: python 01_setup_environment.py
Step 2: python 02_data_preparation.py 
Step 3: python 03_train_generators.py
Step 4: python 04_cross_evaluation.py
Step 5: python 05_learn_weights.py (CORE ALGORITHM)
Step 6: python 06_evaluate.py

## MVP Success Criteria
- LASSO Sharpe Ratio > 1.5x Identity baseline  
- Sparse weight matrix (~20% non-zero)  
- End-to-end pipeline in <30 minutes  

## Assets
- **XLU**: AEP, SO (utilities - best sector)
- **XLF**: JPM, BAC (financial)  
- **XLV**: JNJ, PFE (healthcare)
- **XLI**: BA, CAT (industrials)
- **XLK**: AAPL, MSFT (technology)

Total: 10 assets × 10 generators = 100 evaluations (vs 37,249 in full paper)
