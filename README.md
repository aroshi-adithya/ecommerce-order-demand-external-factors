# E-commerce order demand forecasting with external factors

Forecast daily orders per sales channel. Marketing spend, rainfall and holidays go in as external regressors, so the features are scaled before a ridge regression is fitted.

## How to run
Open the folder that **directly contains** `main.py` in PyCharm (File > Open). If you only see another folder with the same name inside, open that inner one. Then use PyCharm's Terminal tab:

```
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
python main.py
```
Check: `dir` (Mac/Linux `ls`) must list `main.py` and `requirements.txt`, and `python -c "import sys; print(sys.prefix)"` must end with this project's `venv` folder.

## Data
`data/raw/ecommerce_orders.csv` columns: `date`, `channel`, `marketing_spend`, `rainfall_mm`, `is_holiday`, `orders`
Target column: `orders`

## Pipeline
1. `src/data_preprocessing.py`  read and clean `data/raw/ecommerce_orders.csv`
2. `src/feature_engineering.py` calendar features plus external regressors and train/test split
3. `src/train_model.py`         ridge regression inside a scaling pipeline
4. `src/evaluate_model.py`      MAE, MSE, R2, MAPE
5. `src/run_inference_future_predict.py` predict `data/inference/future_data.csv`

## Tests
```
pytest
```

## Suggested feature branches (one per task)
- `feature/data-preprocessing` - validation of the external columns
- `feature/external-regressors` - marketing and weather features
- `feature/model-tuning` - alpha search in `src/train_model.py`
- `feature/channel-report` - web vs app error comparison

Tested by Aroshi Adithya