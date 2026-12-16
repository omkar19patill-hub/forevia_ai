# ForeVia AI

ForeVia AI predicts how crowded places in Mumbai will be (railway stations, beaches, temples, markets) so commuters can pick a better time or route. You ask in plain English, a machine learning model gives a crowd score from 0 to 100, and an AI agent explains the result.

Based on the original [CrowdSense-AI](https://github.com/<FRIEND'S GITHUB>/CrowdSense-AI) project by <FRIEND'S REAL NAME>.

---

## How it works (honest version)

- **Model:** a Random Forest **Regressor** (scikit-learn). It outputs one crowd score from 0 to 100. The label comes from that score: Low (under 30), Moderate (30-54), High (55-79), Very High (80+).
- **10 input features:** day of week, hour, is weekend, is workday, zone, category, area type, weather condition, is monsoon season, is public holiday.
- **Training data is simulated.** The model was trained on `backend/datasets/mumbai_master_dataset_v3.csv`, a generated dataset for 23 Mumbai locations across 2025. It is not real ticketing or sensor data.
- **Weather is context only.** The model's weather feature comes from the month (for example monsoon months), not from today's live weather. Live weather is shown to the AI agent as extra context.
- **Public holidays are always "no"** for now, because there is no holiday calendar yet.
- **Live traffic adjustment:** in the chat answer, the score is nudged up or down by live traffic data. The dashboard charts (heatmap, best time) show the plain model score, so the two can differ by a few points.
- **Some tools return stand-in data.** Weather, traffic, tides, events and air quality call real APIs when their keys are set. When a key is missing or the API fails, the tool returns generated stand-in values instead. Social (X) signals are always generated; no X API is called.
- **The AI explanation needs an LLM key.** With `OPENROUTER_API_KEY` (or `GROQ_API_KEY` / `GEMINI_API_KEY`) the agent writes the explanation. Without one, it uses a built-in template.
- **Login is demo-only.** Without Supabase, accounts are kept in server memory and disappear on restart. With Supabase, passwords are stored as plain text. Do not use a real password.

---

## What was changed from the original
- Removed 6 model features that were empty or constant in the training data, and retrained the model on the remaining 10.
- Made all API routes use the real model. The heatmap and best-time views now score each day with the model.
- Pinned the Python dependencies to the versions the model was saved with, and fixed the Render and Vercel deploy config.
- Removed unused files and old docs, and renamed the project to ForeVia AI.

Developed with AI coding assistance (Claude).

---

## Project structure

- `backend/`: FastAPI server.
  - `main.py`: app entry point.
  - `api/routes.py`: REST endpoints.
  - `model/`: trained model (`crowd_model.pkl`, `encoders.joblib`), `inference.py`, and `train_model.py` to retrain.
  - `agents/`: LangGraph agent and LLM provider.
  - `tools/`: live-data tools (weather, traffic, tides, events, air quality).
  - `config.yaml`: location metadata.
  - `tests/`: test scripts. `tests/test_model_routes.py` checks that the API uses the real model.
- `frontend/`: Next.js app (commuter chat, map, alerts, analytics, dashboard).
- `render.yaml`: Render Blueprint for the backend.
- `supabase_setup.sql`: optional Supabase tables (`users`, `live_stations`, `ticker_alerts`). The alerts page also uses a `crowd_alerts` table that this file does not create.

---

## Run locally

### Requirements
- Python **3.12** (the model was saved with scikit-learn 1.9.1 on Python 3.12)
- Node.js **20.9** or newer

### 1. Environment file
Create a `.env` file in the **repo root** (not inside `backend/` or `frontend/`). Both the backend and the frontend read it. Add the keys you have; every key is optional for local use.

```env
OPENROUTER_API_KEY=
OPENWEATHER_API_KEY=
TOMTOM_API_KEY=
GOOGLE_MAPS_API_KEY=
WORLD_TIDES_API_KEY=
PREDICT_HQ_API_KEY=
AIRVISUAL_API_KEY=
NEXT_PUBLIC_API_URL=http://localhost:5000
NEXT_PUBLIC_GOOGLE_MAPS_API_KEY=
```

### 2. Backend
```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```
The API runs at `http://localhost:5000`. Interactive API docs are at `http://localhost:5000/api/docs`.

### 3. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`.

You can also start both from the repo root with `npm install` and then `npm run dev`. It runs `python backend/main.py`, so activate the backend virtual environment first.

### 4. Check the model
```bash
cd backend
.venv/bin/python tests/test_model_routes.py
```

---

## Deploy

### Backend on Render
1. In Render, click **New**, then **Blueprint**, and pick this repository. Render reads `render.yaml` (service `forevia-backend`, root directory `backend`, free plan, Python 3.12.15).
2. Render asks for each env var marked `sync: false`. The backend reads these:
   - `OPENROUTER_API_KEY`
   - `OPENWEATHER_API_KEY`
   - `TOMTOM_API_KEY`
   - `GOOGLE_MAPS_API_KEY` (server key, used for traffic)
   - `WORLD_TIDES_API_KEY`
   - `PREDICT_HQ_API_KEY`
   - `AIRVISUAL_API_KEY`

   `SUPABASE_URL`, `SUPABASE_KEY`, `X_BEARER_TOKEN` and `ENTERPRISE_API_KEY` are also listed but the backend does not need them. If Render requires a value, enter any placeholder.
3. After the deploy, open `https://<your-service>.onrender.com/api/docs` to check it is running. On the free plan the service sleeps when idle, so the first request after a break is slow.

### Frontend on Vercel
1. In Vercel, import this repository and set **Root Directory = `frontend`**. The framework is Next.js.
2. Set these env vars:
   - `NEXT_PUBLIC_API_URL`: your Render URL, for example `https://<your-service>.onrender.com`, with no trailing slash. **Required:** the build fails without it.
   - `NEXT_PUBLIC_GOOGLE_MAPS_API_KEY`: a browser key restricted to your Vercel domain. Without it the map page shows no map. Do not set `GOOGLE_MAPS_API_KEY` on Vercel.
   - Optional, for Supabase login: `NEXT_PUBLIC_SUPABASE_URL`, `NEXT_PUBLIC_SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`.
3. `NEXT_PUBLIC_` values are built into the site, so redeploy after you change one.
