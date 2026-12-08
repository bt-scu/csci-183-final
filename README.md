# CSCI 183 Final: The Effect of AI Usage on Student Performance
Authors: Benson Tran, Emily Ramos, Yann Chan

A data exploration, prediction, and visualization project studying how AI usage and other student features affect GPA.

## Data
The dataset, ["Impact of Ai on Students,"](https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students) is from Kaggle. A copy of the dataset is included in the repository, so there is no need to download it separately. The dataset has 50,000 rows (students) and 16 columns.

## Prerequisites
- Python 3 (we used 3.12)
- Jupyter Notebook
- Python packages: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `xgboost`, `torch`

## Setup
```bash
git clone https://github.com/bt-scu/csci-183-final.git
cd csci-183-final
pip install pandas numpy scikit-learn matplotlib seaborn xgboost torch notebook
jupyter notebook
```
Open the `notebooks/` folder and run any notebook with Run All. Each one loads and splits the data itself (80/20, random_state=42), so they can be run in any order.

## Project Structure
- `data/`: the dataset
- `pkg/data_utils.py`: loading, encoding, scaling, and the train/test split
- `pkg/eval.py`: metrics, baselines, and permutation importance
- `pkg/viz.py`: predicted vs. actual plot
- `notebooks/eda.ipynb`: exploratory data analysis
- `notebooks/linear_regression.ipynb`, `xgboost.ipynb`, `neural_net.ipynb`: the three models

## Tech Stack
- **Language:** Python
- **Data and plots:** pandas, NumPy, matplotlib, seaborn
- **Models:** scikit-learn (linear regression), XGBoost, PyTorch (neural network)
- **Interface:** Jupyter Notebook

## Dev Notes
To avoid dependency management, run all models from Jupyter Notebook.

If you are implementing helpers (e.g., `data_utils.py` or `eval.py`), feel free to test them in your own dev environment before pushing.