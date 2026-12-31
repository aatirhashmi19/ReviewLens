# ReviewLens
A fresher-level NLP project for explainable customer sentiment analysis and Gemini-powered business insights.

## Run locally (Windows)
Use Python 3.11 or 3.12. Extract the ZIP, open the ReviewLens folder in VS Code, then run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
If using Python 3.11 replace `-3.12` with `-3.11`. Open the local URL printed by Streamlit. Enter a Gemini API key in the sidebar only if you want generated reports. Obtain one at https://aistudio.google.com/apikey. Select a model available to your account if the default is unavailable. Never commit keys. For deployment, use Streamlit Community Cloud and configure `GEMINI_API_KEY` in app secrets, or use a session key. No API key is needed for sentiment or LIME.

## Files
- `app.py`: Streamlit interface and analytics
- `utils.py`: preprocessing, prediction, LIME and Gemini integration
- `models/`: original exported model and metadata
- `data/`: original cleaned dataset and model comparison

## Results
The exported optimized Logistic Regression model achieved 77.56% accuracy and 61.68% macro F1 on 4,527 development test samples. The original LR achieved 78.88% accuracy and 61.93% macro F1. The final pipeline was selected in the notebook using training cross-validation. The test set had already been inspected during development. These are supplied results, not newly reproduced metrics.

## Data and limitations
Dataset: [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews). Ratings are proxy sentiment labels. The dataset is imbalanced and domain-specific. Predictions may be incorrect, particularly for short or mixed reviews. LIME is an approximate local explanation. Gemini reports require verification. Review the dataset's redistribution terms before publishing the data on GitHub. The app sends reviews and model outputs to Google only when a report is requested. Avoid entering personal information.

## GitHub
Create a repository, add your original training notebook if desired, and upload these files after checking dataset redistribution permissions. Keep secrets out of Git. For Streamlit Community Cloud select `app.py` as the entrypoint and Python 3.12 where available.
