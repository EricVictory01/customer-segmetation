STREAMLIT APP: https://customer-segmetation-victoryeric.streamlit.app/
RENDER API URL:  https://customer-segmetation.onrender.com
# Customer Segmentation and Business Intelligence System

An unsupervised machine learning project that groups customers by **age, annual income and spending score**, so a business can see who its high-value customers are and market to each group differently.

- **Model:** scikit-learn Pipeline (`StandardScaler` + `KMeans`, k = 6)
- **Backend:** FastAPI, deployed on Render
- **Frontend:** Streamlit dashboard, deployed on Streamlit Community Cloud
- **Dataset:** Mall Customers (200 customers)

**Live links**
- Dashboard: _add your Streamlit link here_
- API docs (Swagger): _add your Render link here_/docs

## Results

Silhouette score **0.428** at k = 6. PCA with 2 components keeps **78%** of the variance.

| Segment | Customers | Avg age | Avg income (k$) | Avg spending |
|---|---|---|---|---|
| Premium Spenders | 39 | 33 | 87 | 82 |
| Cautious High Earners | 33 | 42 | 89 | 17 |
| Young Trendsetters | 23 | 25 | 25 | 78 |
| Budget Conscious | 21 | 46 | 26 | 19 |
| Young Moderates | 39 | 27 | 57 | 48 |
| Mature Moderates | 45 | 56 | 54 | 49 |

**Main finding:** income alone does not predict spending. The Cautious High Earners earn as much as the Premium Spenders but spend far less, which makes them the biggest opportunity.

## Method

1. Load and clean the data (no missing values, no duplicates).
2. EDA: distributions, boxplots, outliers, correlation.
3. Features: Age, Income, SpendingScore. Gender is used only to profile segments. CustomerID is dropped.
4. Scale with `StandardScaler`.
5. Choose k with the Elbow Method and the Silhouette Score. Two feature sets were compared. The 3-feature set peaks at k = 6.
6. Train K-Means inside a Pipeline.
7. PCA for visualisation (the clustering itself uses all 3 features).
8. Name and profile each segment, then write business recommendations.

## Project structure

```
customer-segmentation/
├── data/Mall_Customers.csv
├── notebooks/customer_segmentation_using_K-means_clustering.ipynb   # analysis, step by step
├── src/train.py                    # trains the pipeline and saves everything
├── model/segmentation_pipeline.joblib
├── reports/                        # segmented customers, segment profiles, model summary
├── backend/                        # FastAPI backend
│   ├── main.py
│   └── requirements.txt
├── frontend/                       # Streamlit dashboard
│   ├── app.py
│   └── requirements.txt
├── tests/test_api.py
├── render.yaml                     # Render deployment config
└── requirements.txt                # everything, for local use
```

## Run it locally

```bash
git clone https://github.com/EricVictory01/customer-segmentation.git
cd customer-segmentation
pip install -r requirements.txt

python src/train.py                  # rebuilds the model and report files
uvicorn backend.main:app --reload        # API at http://127.0.0.1:8000/docs
streamlit run frontend/app.py        # dashboard at http://localhost:8501
pytest -q                            # run the tests
```

Start the API first, then the dashboard.

## API

| Method | Endpoint | What it does |
|---|---|---|
| GET | `/health` | Checks the model is loaded and returns model metrics |
| GET | `/segments` | Lists all segments with descriptions and recommendations |
| POST | `/predict` | Assigns one customer to a segment |

Example request:

```json
{ "age": 24, "income": 22, "spending_score": 85 }
```

Example response (shortened):

```json
{
  "cluster": 4,
  "segment": "Young Trendsetters",
  "closeness_score": { "Young Trendsetters": 0.63, "Young Moderates": 0.103, "...": 0.0 },
  "pca": { "pc1": -1.636, "pc2": -1.553 }
}
```

`closeness_score` is **not** a statistical probability. K-Means gives one hard label, so this score shows how close the customer is to each segment centre (nearer = higher, adds up to 1).

## Deploy

**1. API on Render**
1. Push this repo to GitHub.
2. On Render: New > Web Service > connect the repo.
3. Build command: `pip install -r backend/requirements.txt`
4. Start command: `uvicorn backend.main:app --host 0.0.0.0 --port $PORT`
5. Add environment variable `PYTHON_VERSION` = `3.12.3`
6. Open `https://<your-service>.onrender.com/docs` and test `/predict` in Swagger.

(`render.yaml` holds the same settings if you prefer New > Blueprint.)

The free plan sleeps after inactivity, so the first request can take about a minute.

**2. Dashboard on Streamlit Community Cloud**
1. New app > pick this repo, branch `main`.
2. Main file path: `frontend/app.py`
3. Advanced settings > Secrets:
   ```toml
   API_URL = "https://<your-service>.onrender.com"
   ```
4. Deploy.

## Limitations

- Only 200 customers from one mall, so the segments describe this sample.
- No purchase history or time data, so true customer lifetime value cannot be measured.
- Spending Score is supplied by the mall and its formula is unknown.
- K-Means assumes roughly round clusters and needs k chosen in advance.

## Author

Eric Victory Onyinyechi. [GitHub](https://github.com/EricVictory01)
