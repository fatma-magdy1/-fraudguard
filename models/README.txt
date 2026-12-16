FINAL CATBOOST BEHAVIORAL MODEL
Reconstructed from the original notebook and original Sparkov data; 600 trees, 19 features.
Load using CatBoostClassifier().load_model("Final_CatBoost_Behavioral.cbm").
Use pandas DataFrame in metadata feature order; category must be string.
Use predict_proba(X)[:, 1]; score >= 0.17183 is Fraud, otherwise Normal.
No retraining needed. For API install catboost and pandas (and FastAPI/uvicorn as needed).
Behavioral features must be computed strictly from transactions earlier than the current timestamp.
For cards with no history use NaN (JSON null converted to numeric NaN) for previous average, maximum, time since last transaction and ratio, and zero for counts, sums and history indicator.
Amounts are in the dataset monetary units (USD); dayofweek Monday=0; weekend Saturday/Sunday.
This model was evaluated on simulated card transactions, not verified for real bank transfers or SMS authenticity.
Fraud score is not a calibrated probability or proof of fraud.
See evaluation_results.json for the reconstructed model results.
