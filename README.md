# Crop Classification & Recommendation (Flask + scikit-learn)

<!-- Replace <your-username>/<repo-name> with your GitHub repo path -->
[![CI](https://github.com/<your-username>/<repo-name>/actions/workflows/ci.yml/badge.svg)](https://github.com/<your-username>/<repo-name>/actions/workflows/ci.yml)
[![Deploy](https://github.com/<your-username>/<repo-name>/actions/workflows/deploy.yml/badge.svg)](https://github.com/<your-username>/<repo-name>/actions/workflows/deploy.yml)
[![Deploy Staging](https://github.com/<your-username>/<repo-name>/actions/workflows/deploy-staging.yml/badge.svg)](https://github.com/<your-username>/<repo-name>/actions/workflows/deploy-staging.yml)

## Setup
1. Create venv and install dependencies:
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

2. Train the model and scalers:
```bash
python train_model.py
```
This writes `model.pkl`, `standscaler.pkl`, `minmaxscaler.pkl` in the project root.

3. Run the web app:
```bash
python app.py
```
Then open `http://127.0.0.1:5000/`.

## Notes
- Training uses `Crop_recommendation (7).csv` with columns: `N,P,K,temperature,humidity,ph,rainfall,label`.
- The label mapping aligns with `app.py` crop names.
- Place a background image at `static/img.jpg` (optional).

## Deploy

### 1) GitHub
```bash
git init
git add .
git commit -m "Initial crop recommender"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

### 2) Render (free tier)
- Create a new Web Service from your GitHub repo.
- Render auto-detects Python from `requirements.txt`.
- It will run the build command and start command from `render.yaml`:
  - Build: `pip install -r requirements.txt && python train_model.py`
  - Start: `gunicorn wsgi:application --workers=2 --threads=4 --timeout=120 --bind=0.0.0.0:$PORT`
- Set `PYTHON_VERSION` env var if needed (already in `render.yaml`).

#### Auto-deploy via GitHub Actions
- In Render service settings, create a Deploy Hook and copy the URL.
- In GitHub repo Settings → Secrets and variables → Actions, add:
  - `RENDER_DEPLOY_HOOK` = <your-production-deploy-hook-url>
  - Optional staging: `RENDER_STAGING_DEPLOY_HOOK` for PR previews
- The following workflows will trigger:
  - `.github/workflows/deploy.yml` on pushes to `main` (production)
  - `.github/workflows/deploy-staging.yml` on PRs to `main` (staging)

### 3) Heroku (optional alternative)
```bash
heroku create crop-reco-app
heroku buildpacks:set heroku/python
git push heroku main
heroku open
```
Heroku uses `Procfile` and `requirements.txt` automatically.

