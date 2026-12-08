# ForeVia AI (CrowdSense Mumbai) — Master Architectural Blueprint & Dataset Catalog

> **Predict the crowd. Beat the rush.**  
> An enterprise-grade, ambient urban intelligence and predictive crowd surge platform for Mumbai's multi-modal transit ecosystem.

---

## Table of Contents

1. [Executive Summary & Problem Statement](#1-executive-summary--problem-statement)
2. [Current Project Repository & Complete File Breakdown](#2-current-project-repository--complete-file-breakdown)
3. [Exhaustive Datasets Inventory (With Direct Links & Schemas)](#3-exhaustive-datasets-inventory-with-direct-links--schemas)
4. [External APIs & Services Guide (Keys, Quotas, Endpoints, Fallbacks)](#4-external-apis--services-guide-keys-quotas-endpoints-fallbacks)
5. [Machine Learning Pipeline & Directed Graph Cascade Engine](#5-machine-learning-pipeline--directed-graph-cascade-engine)
6. [Multi-Signal AI Agent & LangGraph Pipeline](#6-multi-signal-ai-agent--langgraph-pipeline)
7. [Backend Server Architecture & API Specification](#7-backend-server-architecture--api-specification)
8. [Database & Persistence Architecture](#8-database--persistence-architecture)
9. [Frontend Architecture (Next.js 16 + React 19 + TypeScript)](#9-frontend-architecture-nextjs-16--react-19--typescript)
10. [Proposed Modern & Clean Folder Structure for the New Project](#10-proposed-modern--clean-folder-structure-for-the-new-project)
11. [Step-by-Step Blueprint to Build ForeVia From Scratch](#11-step-by-step-blueprint-to-build-forevia-from-scratch)
12. [Key Technical Lessons & Edge Cases](#12-key-technical-lessons--edge-cases)
13. [Complete Master Location Registry & Sensitivity Matrix](#13-complete-master-location-registry-mumbai_locations--sensitivity-matrix)
14. [Gaussian Rush-Hour Mathematical Formulations](#14-gaussian-rush-hour-mathematical-formulations)
15. [Complete Supabase PostgreSQL Production Schema](#15-complete-supabase-postgresql-production-schema)
16. [Standalone Python Synthetic Dataset Generator Script](#16-standalone-python-synthetic-dataset-generator-script)
17. [Model Context Protocol (MCP) Server Specification](#17-model-context-protocol-mcp-server-specification-mcp_serverpy)
18. [Curated Spot Narratives & Demo Intelligence](#18-curated-spot-narratives--demo-intelligence-demo_judge_spotspy)
19. [Mathematical Confidence Scoring Engine](#19-mathematical-confidence-scoring-engine)
20. [The "City-Swap" Architecture Pattern](#20-the-city-swap-architecture-pattern-configyaml)
21. [Full Design Token System & Transit Color Palette](#21-full-design-token-system--transit-color-palette-stylejson--style2json)
22. [Multilingual Commuter Accessibility Widget](#22-multilingual-commuter-accessibility-widget-googletranslatetsx)
23. [Interactive Data Visualization Component](#23-interactive-data-visualization-component-crowddensitygraphtsx)
24. [Real-time Telemetry & SQLite ORM Models](#24-real-time-telemetry--sqlite-orm-models-backenddatabasemodelspy)
25. [OpenStreetMap Geocoding & Dynamic Classification Engine](#25-openstreetmap-geocoding--dynamic-classification-engine-geocodetoolpy)
26. [Async ASGI Load-Testing & Stress Benchmarking](#26-async-asgi-load-testing--stress-benchmarking-load_testpy)
27. [Production Deployment Specifications & Auth Route Handlers](#27-production-deployment-specifications--auth-route-handlers)

---

## 1. Executive Summary & Problem Statement

### 1.1 The Urban Transit Crisis in Mumbai
Mumbai is one of the densest metropolitan regions in the world. Its transit infrastructure carries over **14 million passenger trips every single day**:
- **Mumbai Suburban Railway (Local Trains):** Western, Central, and Harbour lines handle over **8 million passengers daily**. Stations such as *Dadar, Andheri, Kurla, CST, Thane, and Borivali* experience extreme platform crush loads during morning (08:00–10:30) and evening (17:30–20:30) rush hours.
- **Metro Lines (1, 2A, 7, and 3):** Rapid transit corridors connecting east-west and north-south commercial corridors.
- **BEST Bus Network:** Over 3,000 buses operating across 500+ routes, heavily affected by arterial road congestion.
- **Pedestrian & Leisure Hotspots:** Coastal zones (*Juhu Beach, Marine Drive, Girgaon Chowpatty*) and religious sites (*Siddhivinayak, Haji Ali, Mount Mary*) subject to astronomical high-tide flooding, weather changes, and festival crowds.

### 1.2 The Innovation Gap
Existing commercial navigation solutions (Google Maps, Apple Maps) offer only:
- **Retrospective / Present-State Traffic:** They reflect existing jams or past "typical" crowding.
- **Single-Mode Isolation:** They do not correlate how a train platform delay at Dadar triggers immediate surges at neighboring auto stands or Metro Line 1.
- **No Cascade Modeling:** They cannot predict how a disruption at one station ripples through the network over the next 15–60 minutes.
- **No Localized AI Reasoning:** They lack the ability to answer conversational queries in Mumbai commuter vernacular with actionable bypass alternatives.

### 1.3 The ForeVia AI Solution
ForeVia AI addresses these gaps through four synchronized systems:
1. **16-Feature Scikit-Learn Random Forest Regressor:** Trained on 201,480 calibrated spatial-temporal records.
2. **Directed Graph Network Cascade Engine:** Models passenger spillover along railway and metro lines using travel-time delays and capacity transfer fractions.
3. **Multi-Signal LangGraph AI Agent:** Powered by Meta Llama 3.1-8B via OpenRouter/Groq, synthesizing 6 live ambient APIs (Weather, Google Maps Routes, TomTom Traffic, WorldTides, PredictHQ Events, IQAir AQI, and X Twitter Sentiment).
4. **Modern High-Contrast Next.js 16 Web Application:** Distinct, optimized consoles for Commuters, City Planners, and Incident Response Personnel.

---

## 2. Current Project Repository & Complete File Breakdown

Below is the complete inventory of all files and folders in the existing repository:

```
ForeVia-AI/CrowdSense-AI/
├── .git/                                # Git repository metadata
├── .gitattributes                       # Line ending and binary attributes
├── .gitignore                           # Git ignore rules (configured for Python & Node)
├── DEPLOYMENT.md                        # Production deployment guide for Render & Vercel
├── README (1).md                        # Original hackathon draft README
├── README.md                            # Primary project overview
├── member_a_plan.md                     # Technical milestone plan for ML Engineer (Member A)
├── member_b_plan.md                     # Technical milestone plan for Agent/Signals Engineer (Member B)
├── member_c_plan.md                     # Technical milestone plan for Frontend/Data Engineer (Member C)
├── render.yaml                          # Infrastructure-as-code for Render cloud deployment
├── supabase_setup.sql                   # SQL DDL for Supabase PostgreSQL tables & RLS policies
├── test_kandivali.py                    # Validation test script for Kandivali transit predictions
├── writeup.md                           # Original project submission writeup
│
├── backend/                             # Python FastAPI Backend
│   ├── main.py                          # FastAPI application, startup pre-warming, CORS, WebSocket /ws/live
│   ├── config.yaml                      # Spatial metadata, peak-hour coefficients, and location profiles
│   ├── dataset_info.json                # JSON catalog mapping dataset filenames to column schemas
│   ├── load_test.py                     # Async performance & stress testing harness
│   ├── mcp_server.py                    # FastMCP Server wrapping transit tools as MCP resources
│   ├── requirements.txt                 # Python dependencies (FastAPI, Scikit-learn, LangGraph, etc.)
│   ├── scan_datasets.py                 # Diagnostic script analyzing dataset shapes and types
│   ├── scan_datasets_json.py            # Generates dataset_info.json by inspecting the datasets folder
│   ├── test_backend_flow.py             # E2E test running natural language queries through the API
│   ├── test_direct.py                   # Direct CLI test invoking the LangGraph pipeline
│   ├── test_endpoints.py                # Unit test suite verifying REST API route outputs
│   ├── test_system.py                   # System integration verification script
│   │
│   ├── agents/                          # LangGraph Agent Engine
│   │   ├── __init__.py
│   │   └── langgraph_flow.py            # LangGraph StateGraph, AgentState, prompts, and nodes
│   │
│   ├── api/                             # API Routers
│   │   ├── __init__.py
│   │   └── routes.py                    # 15+ FastAPI endpoints (/predict, /compare, /pulse, /cascade, etc.)
│   │
│   ├── database/                        # Local Persistence Layer
│   │   ├── __init__.py
│   │   ├── models.py                    # SQLAlchemy ORM models (PredictionLog, LiveReport)
│   │   └── crowdsense_telemetry.db      # SQLite database for ground truth and telemetry logging
│   │
│   ├── model/                           # Machine Learning Training & Inference
│   │   ├── __init__.py
│   │   ├── train_model.py               # Model training script merging master data, weather, and holidays
│   │   ├── inference.py                 # Scikit-learn prediction wrapper with heuristic fallback
│   │   ├── cascade_engine.py            # Directed graph network cascade and safety score calculator
│   │   ├── check_encoders.py            # Diagnostic script verifying categorical label encodings
│   │   ├── check_encoders_full.py       # Full encoder integrity inspector
│   │   ├── search_kalyan.py             # Data lookup script for Kalyan junction
│   │   ├── test_model.py                # Validation script for model MAE, R², and latency
│   │   ├── crowd_model.pkl              # Serialized Random Forest Regressor model
│   │   └── encoders.joblib              # Serialized Scikit-learn LabelEncoders
│   │
│   ├── models/                          # Specialized Models
│   │   ├── __init__.py
│   │   └── random_forest_challan.joblib # Random Forest model predicting traffic violation hotspots
│   │
│   ├── tools/                           # Real-Time Signal Ingestion Modules
│   │   ├── __init__.py
│   │   ├── aqi_tool.py                  # AirVisual / IQAir API tool with label mapping
│   │   ├── crowd_patterns.py            # Heuristic Gaussian peak-hour and temporal pattern curves
│   │   ├── demo_judge_spots.py          # Curated test scenarios for judge demonstrations
│   │   ├── event_tool.py                # PredictHQ API tool fetching Mumbai public gatherings
│   │   ├── geocode_tool.py              # Nominatim / Google geocoding tool for latitude/longitude
│   │   ├── mumbai_context.py            # 20+ Mumbai location registry, coordinates, types, and weights
│   │   ├── ssl_patch.py                 # SSL certificate verification workaround for restricted networks
│   │   ├── tide_tool.py                 # WorldTides / Marea API tool for Mumbai beaches
│   │   ├── tomtom_tool.py               # TomTom Traffic API client for incident reports and delays
│   │   ├── traffic_tool.py              # Google Maps Routes API client calculating congestion ratios
│   │   ├── weather_tool.py              # OpenWeather API tool fetching temp, rain, humidity, conditions
│   │   └── x_tool.py                    # X (Twitter) API v2 client monitoring transit keywords
│   │
│   ├── datasets/                        # Raw & Processed Datasets
│   │   ├── 141d484b-bbb2-4b93-8797-6e88533fd506.pdf # Mumbai Comprehensive Mobility Plan (CMP)
│   │   ├── 2503cbde-d71c-4a46-a9eb-d66fcfb5d4a5.csv # Traffic division challan statistics
│   │   ├── 46f53a20-aebb-4096-bf33-c6d9d87afaca.kml # Mumbai Suburban Rail network spatial lines/stations
│   │   ├── 569ba591-fea7-43df-96d6-ecfdb2b0cd78.csv # Traffic police station violation metrics
│   │   ├── 5baa7e83-2855-4d17-86a9-9954b044ec08.kml # BEST Bus stops and depot spatial geometry
│   │   ├── 99b6b391-b1cb-47eb-a356-a18f1bfcb58f.csv # Vehicle type violation dataset
│   │   ├── mumbai_master_dataset_v3.csv              # Core 201,480-row transit crowd dataset
│   │   ├── archive (3)/                              # Mumbai Suburban Local Train Dataset
│   │   │   └── Mumbai Local Train Dataset.csv
│   │   ├── archive (4)/                              # 2-Year Multi-City Transit Flow Dataset
│   │   │   └── crowd_flow_india_2_years_new.xlsx
│   │   ├── archive (5)/                              # BEST Bus Routes and Timings Dataset
│   │   │   └── cleaned_bus.csv.csv
│   │   ├── archive (6)/                              # Historical Weather & Precipitation Dataset
│   │   │   └── rainfall.csv
│   │   ├── archive (7)/                              # Long-term Mumbai Monthly Rainfall Data
│   │   │   └── mumbai-monthly-rains.csv
│   │   ├── archive (8)/                              # Secondary copy of 2-year transit flow data
│   │   │   └── crowd_flow_india_2_years_new.xlsx
│   │   └── archive (9)/                              # Maharashtra Public Holiday Calendars
│   │       ├── 2018.csv
│   │       ├── 2019.csv
│   │       ├── 2020.csv
│   │       ├── 2021.csv
│   │       ├── 2022.csv
│   │       └── 2023.csv
│   │
│   └── tests/                           # Diagnostic Outputs & Verification Tests
│       ├── api_diagnostic.py
│       ├── debug_parse_future.py
│       ├── integration_test.py
│       ├── test_all_apis.py
│       ├── test_kalyan.py
│       ├── test_kalyan_e2e.py
│       ├── test_kalyan_export.py
│       ├── test_koparkhairane.py
│       └── test_koparkhairane_future.py
│
├── frontend/                            # Next.js 16 (App Router) + React 19 Frontend
│   ├── package.json                     # Node.js dependencies and scripts
│   ├── package-lock.json                # Exact dependency lockfile
│   ├── tsconfig.json                    # TypeScript compiler configuration
│   ├── next.config.ts                   # Next.js configuration with environment bridging
│   ├── postcss.config.mjs               # PostCSS configuration for Tailwind CSS v4
│   ├── eslint.config.mjs                # ESLint rules
│   ├── vercel.json                      # Vercel deployment headers and routing rules
│   ├── style.json                       # Google Maps dark mode styling tokens
│   ├── style2.json                      # Alternative high-contrast map visual styles
│   ├── ui.md                            # Comprehensive UI design specification document
│   │
│   ├── app/                             # Next.js App Router Structure
│   │   ├── layout.tsx                   # Root layout, Google Fonts (Syne, JetBrains Mono, Outfit)
│   │   ├── globals.css                  # Global design system, glassmorphism, animations, CSS tokens
│   │   ├── page.tsx                     # Landing page (hero, live ticker, feature importances, search)
│   │   ├── favicon.ico                  # Application icon
│   │   │
│   │   ├── dashboard/                   # Executive Command Center (/dashboard)
│   │   │   └── page.tsx                 # Network pulse gauge, zone table, safety scores, cascade charts
│   │   ├── commuter/                    # Commuter AI Assistant (/commuter)
│   │   │   └── page.tsx                 # Search, audio input, TTS speech, AI reasoning trace steps
│   │   ├── analytics/                   # City Planner Analytics (/analytics)
│   │   │   └── page.tsx                 # 7x18 weekly crowd density heatmaps, modal split graphs
│   │   ├── alerts/                      # Real-time Transit Alerts (/alerts)
│   │   │   └── page.tsx                 # Live alerts feed, severity filters, HITL AI report parser
│   │   ├── map/                         # Interactive Spatial Map (/map)
│   │   │   └── page.tsx                 # Google Maps integration with colored station pins and crowd overlays
│   │   ├── login/                       # Authentication Page (/login)
│   │   │   └── page.tsx                 # Split-screen industrial login with dev fallback
│   │   ├── signup/                      # Registration Page (/signup)
│   │   │   └── page.tsx                 # New commuter account onboarding
│   │   │
│   │   ├── api/                         # Next.js Serverless API Handlers
│   │   │   └── auth/
│   │   │       ├── login/route.ts       # POST /api/auth/login with Supabase + dev authentication
│   │   │       └── signup/route.ts      # POST /api/auth/signup with Supabase + dev persistence
│   │   │
│   │   ├── components/                  # Reusable React UI Components
│   │   │   ├── CommuterTab.tsx          # Full-featured commuter interactive panel
│   │   │   ├── PlannerTab.tsx           # City planner ranking list and vulnerability index
│   │   │   ├── CrowdDensityGraph.tsx    # SVG interactive temporal crowd trend visualization
│   │   │   └── GoogleTranslate.tsx      # Multi-language transit accessibility widget (Hindi, Marathi, English)
│   │   │
│   │   └── lib/                         # Shared Frontend Client Libraries
│   │       ├── api.ts                   # Typed API client with graceful offline fallbacks
│   │       ├── supabaseClient.ts        # Supabase browser client with URL validation
│   │       ├── supabaseServer.ts        # Supabase admin server client
│   │       ├── authBackend.ts           # In-memory dev authentication store
│   │       └── useAuthGuard.ts          # Client-side session and auth protection hook
│   │
│   └── public/                          # Static Web Assets
│       ├── crowd-detection.png          # High-resolution architectural banner
│       ├── crowd-heatmap.png            # Heatmap showcase graphic
│       ├── skyline.png                  # Mumbai skyline graphic
│       ├── file.svg
│       ├── globe.svg
│       ├── next.svg
│       ├── vercel.svg
│       └── window.svg
│
├── docs/                                # Technical Documentation
│   ├── crowdsense_mumbai_project_explanation.md # In-depth technical architecture breakdown
│   ├── dataset_inventory.md             # Dataset catalog and sources
│   └── user_flow.md                     # Persona journeys and interaction flowcharts
│
└── developerb/                          # Developer Worklogs
    └── tasks.md                         # Granular task checklist for agent and signal integration
```

---

## 3. Exhaustive Datasets Inventory (With Direct Links & Schemas)

This section documents every dataset in the project, including its schema, origin, and exact download URL or portal where it can be obtained.

### 3.1 Master Datasets & Core Training Data

#### 1. Mumbai Transit Master Dataset (`mumbai_master_dataset_v3.csv`)
- **File Location:** `backend/datasets/mumbai_master_dataset_v3.csv`
- **File Size:** 47,247,772 bytes (~47.2 MB) | **Rows:** 201,480 | **Columns:** 32
- **Direct Source / Portal:** OpenCity Mumbai Data Portal ([data.opencity.in/mumbai](https://data.opencity.in/mumbai)) & MMRDA Comprehensive Mobility Study.
- **Download URL:** [https://data.opencity.in/dataset/mumbai-urban-transport-data](https://data.opencity.in/dataset/mumbai-urban-transport-data)
- **Role in Project:** Core training dataset used in `backend/model/train_model.py`. Target variable: `crowd_score_0_to_100`.
- **Complete Column Schema:**
  1. `date` (*string, YYYY-MM-DD*): Calendar date.
  2. `day_of_week` (*int, 0–6*): 0 = Monday, 6 = Sunday.
  3. `day_of_month` (*int, 1–31*): Day of month.
  4. `day_of_year` (*int, 1–366*): Day index in the year.
  5. `week_number` (*int, 1–53*): ISO week number.
  6. `month_number` (*int, 1–12*): Numeric month.
  7. `month_name` (*string*): Full month string (e.g., `July`).
  8. `quarter` (*string*): Fiscal quarter (`Q1`, `Q2`, `Q3`, `Q4`).
  9. `year` (*int*): Calendar year (2023, 2024, 2025, 2026).
  10. `season` (*string*): Season category (`Winter`, `Summer`, `Monsoon`, `Post-Monsoon`).
  11. `is_weekend` (*int, 0 or 1*): Binary weekend flag.
  12. `is_workday` (*int, 0 or 1*): Binary working day flag.
  13. `is_weekday_mon_fri` (*int, 0 or 1*): Monday-to-Friday indicator.
  14. `time_slot_24hr` (*string*): Hour slot (e.g., `18:00 - 19:00`).
  15. `time_slot_12hr` (*string*): 12-hour AM/PM representation.
  16. `hour` (*int, 0–23*): 24-hour integer hour.
  17. `time_period_of_day` (*string*): Classification (`Early Morning`, `Morning Rush`, `Midday`, `Evening Rush`, `Night`).
  18. `location` (*string*): Location name (e.g., `Dadar Station`, `Andheri Station`, `BKC`).
  19. `zone` (*string*): Urban division (`Western Suburbs`, `Central Suburbs`, `South Mumbai`, `Navi Mumbai`, `Thane`).
  20. `category` (*string*): Mode/Facility (`railway`, `metro`, `bus_stop`, `auto_zone`, `mall`, `market`, `beach`, `religious`, `office_zone`).
  21. `area_type` (*string*): Urban land-use character (`commercial`, `residential`, `mixed`, `tourist`).
  22. `peak_hour_category` (*string*): Congestion class (`Off-Peak`, `Moderate`, `High-Peak`, `Critical-Rush`).
  23. **`crowd_score_0_to_100`** (*int, 0–100*): **Ground-truth target variable**.
  24. `weather_condition` (*string*): Weather condition (`Clear`, `Cloudy`, `Rain`, `Heavy Rain`, `Thunderstorm`).
  25. `is_monsoon_season` (*int, 0 or 1*): Active during June through September.
  26. `is_public_holiday` (*int, 0 or 1*): Gazetted holiday flag.
  27. `is_festival_eve` (*int, 0 or 1*): Day preceding major cultural event.
  28. `festival_name` (*string*): Name of cultural festival (e.g., `Ganesh Chaturthi`, `Diwali`, `None`).
  29. `festival_type` (*string*): `Religious`, `National`, `Commercial`, `None`.
  30. `festival_intensity_1_to_5` (*int, 1–5*): Impact multiplier.
  31. `festival_duration_days` (*int*): Event duration in days.
  32. `festival_notes` (*string*): Qualitative details on traffic diversions and special train schedules.

---

### 3.2 Transit Network & Facility Datasets

#### 2. Mumbai Local Train Dataset (`archive (3)/Mumbai Local Train Dataset.csv`)
- **File Location:** `backend/datasets/archive (3)/Mumbai Local Train Dataset.csv`
- **File Size:** 284,861 bytes (~285 KB) | **Rows:** 137 stations | **Columns:** 12
- **Direct Source / Portal:** Kaggle Mumbai Local Train Dataset & Indian Railways Portal ([indianrailways.gov.in](https://indianrailways.gov.in))
- **Download URL:** [https://www.kaggle.com/datasets/arunava/mumbai-local-train-dataset](https://www.kaggle.com/datasets/arunava/mumbai-local-train-dataset)
- **Role in Project:** Maps station interchange topology, tracks, platform counts, and line density factors used in `train_model.py`.
- **Column Schema:**
  - `Station` (*string*): Station name (e.g., `Churchgate`, `Dadar`, `Andheri`, `Kalyan`).
  - `Station Code` (*string*): Official railway 3-4 letter code (`CCG`, `DDR`, `ADH`, `KYN`).
  - `Line` (*string*): Rail route (`Western Line`, `Central Line`, `Harbour Line`, `Trans-Harbour Line`).
  - `Distance From Previous of the Line` (*float*): Distance in kilometers.
  - `Time taken From Previous of the Line` (*float*): Average transit time in minutes.
  - `About` (*string*): Station history and structural notes.
  - `Platforms` (*int*): Number of platforms (e.g., Dadar has 15, Andheri has 9).
  - `Tracks` (*int*): Active mainline track count.
  - `Year of Opening` (*int*): Year established.
  - `Nearby attractions` (*string*): Commercial landmarks, hospitals, and markets.
  - `Number of Passengers` (*string/int*): Daily passenger volume estimate.
  - `Previous names` (*string*): Legacy / colonial station names (e.g., `Victoria Terminus`).

#### 3. BEST Bus Network Routes & Stops (`archive (5)/cleaned_bus.csv.csv`)
- **File Location:** `backend/datasets/archive (5)/cleaned_bus.csv.csv`
- **File Size:** 687,117 bytes (~687 KB) | **Rows:** 4,989 rows | **Columns:** 13
- **Direct Source / Portal:** OpenCity.in BEST Bus Transport Dataset
- **Download URL:** [https://data.opencity.in/dataset/mumbai-best-bus-routes](https://data.opencity.in/dataset/mumbai-best-bus-routes)
- **Role in Project:** Bus transit baselines, feeder connections from rail stations to bus stops, travel durations, and passenger counts.
- **Column Schema:**
  - `Unnamed: 0` (*int*): Row index.
  - `Operator` (*string*): Bus operator (e.g., `BEST`, `TMT`, `NMMT`).
  - `Departure Time` (*string*): Scheduled origin departure.
  - `Travel Duration` (*string*): Total route duration (e.g., `1h 15m`).
  - `Arrival Time` (*string*): Scheduled destination arrival.
  - `price` (*float*): Ticket fare in INR.
  - `Bus Type` (*string*): `AC`, `Non-AC`, `Electric`, `Double Decker`.
  - `Seats Left` (*int*): Available seat capacity.
  - `Window Seats` (*int*): Specific seat allocation.
  - `rating` (*float*): Public satisfaction rating (1.0 to 5.0).
  - `Source` (*string*): Origin depot (e.g., `Kurla Bus Station (W)`).
  - `Destination` (*string*): Terminus depot (e.g., `Andheri Bus Station (E)`).
  - `distance` (*float*): Route distance in kilometers.

#### 4. India Multi-City Transit Flow Dataset (`archive (4)/` & `archive (8)/`)
- **File Location:** `backend/datasets/archive (4)/crowd_flow_india_2_years_new.xlsx`
- **File Size:** 59,365 bytes (~59.4 KB) | **Type:** Microsoft Excel Spreadsheet
- **Direct Source / Portal:** Kaggle Urban Mobility Benchmarks
- **Download URL:** [https://www.kaggle.com/datasets](https://www.kaggle.com/datasets) (Search: `Crowd Flow India Urban Transit 2 Years`)
- **Role in Project:** Calibrates weekday-versus-weekend baseline decay rates across Indian transit hubs.

---

### 3.3 Meteorological & Environmental Datasets

#### 5. Historical Weather & Precipitation Records (`archive (6)/rainfall.csv`)
- **File Location:** `backend/datasets/archive (6)/rainfall.csv`
- **File Size:** 97,061 bytes (~97.1 KB) | **Rows:** 1,782 daily rows | **Columns:** 10
- **Direct Source / Portal:** Visual Crossing Historical Weather Data & OpenWeather Archives
- **Download URL:** [https://www.visualcrossing.com/weather-data](https://www.visualcrossing.com/weather-data) (Query: `Mumbai, India 2018-2023 daily`)
- **Role in Project:** Merged in `train_model.py` by date to inject temperature, dew point, humidity, and rain probabilities into training samples.
- **Column Schema:**
  - `datetime` (*string, DD-MM-YYYY*): Observation date.
  - `temp` (*float*): Mean ambient temperature in °C.
  - `dew` (*float*): Dew point in °C.
  - `humidity` (*float*): Relative humidity percentage (0–100).
  - `sealevelpressure` (*float*): Atmospheric pressure (hPa).
  - `winddir` (*float*): Wind direction in degrees (0–360).
  - `solarradiation` (*float*): Solar radiation in W/m².
  - `windspeed` (*float*): Sustained wind speed in km/h.
  - `precipprob` (*float*): Probability of precipitation (0–100%).
  - `preciptype` (*string*): Precipitation form (`rain`, `none`).

#### 6. 122-Year Mumbai Monthly Rainfall Archive (`archive (7)/mumbai-monthly-rains.csv`)
- **File Location:** `backend/datasets/archive (7)/mumbai-monthly-rains.csv`
- **File Size:** 13,903 bytes (~13.9 KB) | **Rows:** 122 annual records (1901–2022) | **Columns:** 14
- **Direct Source / Portal:** India Meteorological Department (IMD) Open Data Portal & Kaggle
- **Download URL:** [https://www.kaggle.com/datasets/akshaydattatraykhare/mumbai-monthly-rainfall-dataset-1901-2022](https://www.kaggle.com/datasets/akshaydattatraykhare/mumbai-monthly-rainfall-dataset-1901-2022)
- **Role in Project:** Historical baseline for monsoon intensity weighting (July/August precipitation peaks).
- **Column Schema:** `Year`, `Jan`, `Feb`, `Mar`, `April`, `May`, `June`, `July`, `Aug`, `Sept`, `Oct`, `Nov`, `Dec`, `Total`.

---

### 3.4 Public Holiday & Calendar Datasets

#### 7. Maharashtra Gazetted Public Holidays (`archive (9)/` 2018–2021.csv)
- **File Locations:**
  - `backend/datasets/archive (9)/2018.csv` (2,691 bytes, 48 rows)
  - `backend/datasets/archive (9)/2019.csv` (2,650 bytes, 47 rows)
  - `backend/datasets/archive (9)/2020.csv` (2,837 bytes, 50 rows)
  - `backend/datasets/archive (9)/2021.csv` (2,816 bytes, 50 rows)
- **Direct Source / Portal:** Government of Maharashtra Gazette & Open Government Data Platform India ([data.gov.in](https://data.gov.in))
- **Download URL:** [https://data.gov.in/resource/gazetted-and-restricted-holidays-maharashtra](https://data.gov.in)
- **Role in Project:** Merged in `train_model.py` to identify gazetted holidays and long-weekend crowd spikes.
- **Column Schema:**
  - `date` (*string, YYYY-MM-DD*): Calendar date.
  - `day` (*string*): Day of the week.
  - `holiday` (*string*): Holiday title (e.g., `Ganesh Chaturthi`, `Diwali Laxmi Pujan`, `Eid-ul-Fitr`, `Independence Day`).
  - `holiday_type` (*string*): Classification (`Gazetted Holiday`, `Restricted Holiday`, `State Observance`).

---

### 3.5 Traffic Incident & Police Violation Datasets

#### 8. Traffic Division Violations & Challans (`2503cbde-d71c-4a46-a9eb-d66fcfb5d4a5.csv`)
- **File Location:** `backend/datasets/2503cbde-d71c-4a46-a9eb-d66fcfb5d4a5.csv`
- **File Size:** 2,572 bytes | **Rows:** 44 rows | **Columns:** 7
- **Direct Source / Portal:** Mumbai Traffic Police Open Data Portal ([trafficpolicemumbai.maharashtra.gov.in](https://trafficpolicemumbai.maharashtra.gov.in)) & OpenCity.in
- **Download URL:** [https://data.opencity.in/dataset/mumbai-traffic-police-challan-data](https://data.opencity.in/dataset/mumbai-traffic-police-challan-data)
- **Role in Project:** Informs traffic division bottleneck scoring for roadway segments adjacent to major railway stations.
- **Column Schema:** `Traffic Division`, `Total Challan`, `Total Challan Amount`, `Paid Challan`, `Paid Challan Amount`, `Unpaid Challan`, `Unpaid Challan Amount`.

#### 9. Police Station Level Traffic Incidents (`569ba591-fea7-43df-96d6-ecfdb2b0cd78.csv`)
- **File Location:** `backend/datasets/569ba591-fea7-43df-96d6-ecfdb2b0cd78.csv`
- **File Size:** 5,960 bytes | **Rows:** 93 rows | **Columns:** 7
- **Direct Source / Portal:** Mumbai Traffic Police Open Data Portal
- **Download URL:** [https://data.opencity.in/dataset/mumbai-traffic-police-challan-data](https://data.opencity.in/dataset/mumbai-traffic-police-challan-data)
- **Role in Project:** Localized station-level traffic congestion severity indexing.
- **Column Schema:** `Traffic Police Station`, `Total Challan`, `Total Challan Amount`, `Paid Challan`, `Paid Challan Amount`, `Unpaid Challan`, `Unpaid Challan Amount`.

#### 10. Vehicle Classification Violations (`99b6b391-b1cb-47eb-a356-a18f1bfcb58f.csv`)
- **File Location:** `backend/datasets/99b6b391-b1cb-47eb-a356-a18f1bfcb58f.csv`
- **File Size:** 1,705 bytes | **Rows:** 28 rows | **Columns:** 7
- **Direct Source / Portal:** Mumbai Traffic Police Open Data Portal
- **Download URL:** [https://data.opencity.in/dataset/mumbai-traffic-police-challan-data](https://data.opencity.in/dataset/mumbai-traffic-police-challan-data)
- **Role in Project:** Proportions of commercial autos, heavy transport vehicles, and buses causing arterial pinch points.
- **Column Schema:** `Vehicle Types`, `Total Challan`, `Total Challan Amount`, `Paid Challan`, `Paid Challan Amount`, `Unpaid Challan`, `Unpaid Challan Amount`.

---

### 3.6 Spatial GIS & Mobility Planning Datasets

#### 11. Mumbai Suburban Rail Network Geometry (`46f53a20-aebb-4096-bf33-c6d9d87afaca.kml`)
- **File Location:** `backend/datasets/46f53a20-aebb-4096-bf33-c6d9d87afaca.kml`
- **File Size:** 187,328 bytes (~187 KB) | **Format:** OGC KML (XML)
- **Direct Source / Portal:** OpenCity.in Urban Spatial Datasets
- **Download URL:** [https://data.opencity.in/dataset/mumbai-suburban-rail-spatial-network](https://data.opencity.in/dataset/mumbai-suburban-rail-spatial-network)
- **Role in Project:** Supplies exact GIS track `<LineString>` trajectories and station `<Point>` centroids to configure `MUMBAI_LOCATIONS` in `mumbai_context.py` and the interactive Google Map.

#### 12. BEST Bus Stops Spatial Centroids (`5baa7e83-2855-4d17-86a9-9954b044ec08.kml`)
- **File Location:** `backend/datasets/5baa7e83-2855-4d17-86a9-9954b044ec08.kml`
- **File Size:** 56,240 bytes (~56.2 KB) | **Format:** OGC KML (XML)
- **Direct Source / Portal:** OpenCity.in Urban Spatial Datasets
- **Download URL:** [https://data.opencity.in/dataset/mumbai-bus-stops-kml](https://data.opencity.in/dataset/mumbai-bus-stops-kml)
- **Role in Project:** Latitude and longitude coordinates for major bus depots across the Mumbai urban zone.

#### 13. Mumbai Comprehensive Mobility Plan (CMP) (`141d484b-bbb2-4b93-8797-6e88533fd506.pdf`)
- **File Location:** `backend/datasets/141d484b-bbb2-4b93-8797-6e88533fd506.pdf`
- **File Size:** 817,196 bytes (~817 KB) | **Type:** Official Government Report
- **Direct Source / Portal:** Mumbai Metropolitan Region Development Authority (MMRDA) & MCGM
- **Download URL:** [https://mmrda.maharashtra.gov.in/comprehensive-mobility-plan](https://mmrda.maharashtra.gov.in/comprehensive-mobility-plan)
- **Role in Project:** Ground-truth baseline for modal splits: Railway carrying **42%**, Metro carrying **22%**, BEST Bus carrying **15%**, and Auto/Cab carrying **6%**. Directly implemented in `cascade_engine.py` (`ZONE_WEIGHTS`).

---

## 4. External APIs & Services Guide (Keys, Quotas, Endpoints, Fallbacks)

This section details all 9 external APIs and cloud services used by ForeVia AI, including signup links, free tier allocations, required environment variables, and fallback implementations.

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                       FOREVIA EXTERNAL API GRID                                        │
├───────────────────────────────┬─────────────────────────────┬──────────────────────────────────────────┤
│ 1. OpenWeather API            │ 4. PredictHQ Events API     │ 7. X (Twitter) API v2                    │
│ 2. Google Maps Routes/JS API  │ 5. IQAir AirVisual AQI API  │ 8. OpenRouter / Groq LLM API             │
│ 3. TomTom Traffic Flow API    │ 6. WorldTides Marine API    │ 9. Supabase (PostgreSQL + Realtime)      │
└───────────────────────────────┴─────────────────────────────┴──────────────────────────────────────────┘
```

### 1. OpenWeatherMap API
- **Purpose:** Ingests live temperature, precipitation probability, humidity, and conditions (Rain, Thunderstorm, Clear).
- **Portal & Key Registration:** [https://openweathermap.org/api](https://openweathermap.org/api)
- **Free Tier Allowance:** 1,000 API calls/day on the One Call API 3.0 / Free Current Weather endpoint.
- **Environment Variable:** `OPENWEATHER_API_KEY`
- **Primary Endpoint:** `https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={key}&units=metric`
- **Fallback Implementation (`backend/tools/weather_tool.py`):**
  If the key is missing, network times out, or rate limits are reached, returns seasonal Mumbai averages (Clear, 29°C, 70% humidity in summer; Rain, 26°C in monsoon).

### 2. Google Maps Platform (Routes API & Maps JavaScript API)
- **Purpose:**
  1. Computes live vehicular travel durations between transit points to establish road congestion ratios (`durationWithTraffic / normalDuration`).
  2. Renders the interactive dark-mode vector map on the `/map` page.
- **Portal & Key Registration:** [https://console.cloud.google.com/google/maps-apis](https://console.cloud.google.com/google/maps-apis)
- **Free Tier Allowance:** $200 free monthly credit (equivalent to ~28,000 route requests and ~28,000 map loads).
- **Environment Variables:**
  - `GOOGLE_MAPS_API_KEY` (Backend: Routes API)
  - `NEXT_PUBLIC_GOOGLE_MAPS_API_KEY` (Frontend: Maps JavaScript API)
- **Primary Endpoint:** `https://routes.googleapis.com/directions/v2:computeRoutes`
- **Fallback Implementation (`backend/tools/traffic_tool.py`):**
  Calculates distance via the Haversine formula and applies Gaussian peak-hour multipliers (1.8× during 08:30–10:30 and 17:30–20:00).

### 3. TomTom Traffic API
- **Purpose:** Secondary traffic validation providing live incident counts (accidents, construction, road closures).
- **Portal & Key Registration:** [https://developer.tomtom.com](https://developer.tomtom.com)
- **Free Tier Allowance:** 2,500 free requests per day across all traffic services.
- **Environment Variable:** `TOMTOM_API_KEY`
- **Primary Endpoint:** `https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json?point={lat},{lon}&key={key}`
- **Fallback Implementation (`backend/tools/tomtom_tool.py`):**
  Returns `{ "congestion_ratio": 1.0, "status": "Normal Flow", "incidents": 0 }`.

### 4. WorldTides / Marea Coastal Tide API
- **Purpose:** Monitors high-tide windows and tidal surges for low-lying coastal locations (*Juhu Beach, Marine Drive, Girgaon Chowpatty, Dadar Chowpatty*). High tides during monsoon cause immediate platform and road flooding.
- **Portal & Key Registration:** [https://www.worldtides.info/developer](https://www.worldtides.info/developer)
- **Free Tier Allowance:** 100 free credits on registration; or use Marea API free tier.
- **Environment Variable:** `WORLD_TIDES_API_KEY`
- **Primary Endpoint:** `https://www.worldtides.info/api/v2?heights&lat={lat}&lon={lon}&key={key}`
- **Fallback Implementation (`backend/tools/tide_tool.py`):**
  Uses harmonic astronomical tables for Mumbai Harbor (Lat 18.92, Lon 72.83) to approximate daily high-tide peaks (3.8m to 4.5m).

### 5. PredictHQ Public Events API
- **Purpose:** Ingests live scheduled concerts, sports matches (e.g., IPL at Wankhede Stadium), and religious gatherings within a 5 km radius of transit stations.
- **Portal & Key Registration:** [https://www.predicthq.com](https://www.predicthq.com)
- **Free Tier Allowance:** 14-day full enterprise trial with self-serve developer access.
- **Environment Variable:** `PREDICT_HQ_API_KEY`
- **Primary Endpoint:** `https://api.predicthq.com/v1/events?location_around.origin={lat},{lon}&within=5km`
- **Fallback Implementation (`backend/tools/event_tool.py`):**
  Loads the internal Mumbai Festival Calendar (Ganesh Chaturthi, Diwali, Eid, Christmas, IPL seasons) based on the current calendar date.

### 6. IQAir / AirVisual Air Quality API
- **Purpose:** Monitors ambient Air Quality Index (AQI). Poor AQI (>180) shifts pedestrian traffic from outdoor walkways and auto stands into air-conditioned Metro lines and cabs.
- **Portal & Key Registration:** [https://www.iqair.com/air-pollution-data-api](https://www.iqair.com/air-pollution-data-api)
- **Free Tier Allowance:** 10,000 calls/month on the Community Free Plan.
- **Environment Variable:** `AIRVISUAL_API_KEY`
- **Primary Endpoint:** `https://api.airvisual.com/v2/city?city=Mumbai&state=Maharashtra&country=India&key={key}`
- **Fallback Implementation (`backend/tools/aqi_tool.py`):**
  Returns `{ "aqi": 88, "status": "Moderate", "dominant_pollutant": "PM2.5" }`.

### 7. X (Twitter) Developer API v2
- **Purpose:** Monitors public real-time crowd reports and railway alerts using handles like `@RailMumbai`, `@WesternRly`, `@Central_Railway`, and hashtags `#MumbaiLocal`.
- **Portal & Key Registration:** [https://developer.twitter.com/en/portal/dashboard](https://developer.twitter.com/en/portal/dashboard)
- **Free Tier Allowance:** Free tier allows write/read access for essential tweet lookups.
- **Environment Variable:** `X_BEARER_TOKEN`
- **Primary Endpoint:** `https://api.twitter.com/2/tweets/search/recent?query=Mumbai (crowd OR delay OR train)`
- **Fallback Implementation (`backend/tools/x_tool.py`):**
  Returns neutral simulated sentiment with no active disruption flags.

### 8. OpenRouter / Groq Cloud LLM Service
- **Purpose:** Powers the LangGraph agentic reasoning pipeline using Meta Llama 3.1-8B Instruct.
- **Portal & Key Registration:** [https://openrouter.ai](https://openrouter.ai) or [https://console.groq.com](https://console.groq.com)
- **Free Tier Allowance:**
  - OpenRouter: Free access to open models (`meta-llama/llama-3.1-8b-instruct:free`).
  - Groq Cloud: Free tier with fast inference speeds (300+ tokens/sec).
- **Environment Variable:** `OPENROUTER_API_KEY` (or `GROQ_API_KEY`)
- **Primary Endpoint:** `https://openrouter.ai/api/v1/chat/completions` (OpenAI-compatible)
- **Fallback Implementation (`backend/agents/langgraph_flow.py`):**
  Extracts entities via regex heuristics and constructs template-based reasoning traces if the LLM endpoint is unreachable.

### 9. Supabase (PostgreSQL, Realtime, and Authentication)
- **Purpose:** Manages user accounts, active crowd alerts, and real-time incident broadcasts using PostgreSQL CDC.
- **Portal & Key Registration:** [https://app.supabase.com](https://app.supabase.com)
- **Free Tier Allowance:** 2 free projects, 500 MB database storage, 50,000 monthly active users, 200 concurrent real-time connections.
- **Environment Variables:**
  - `SUPABASE_URL` / `NEXT_PUBLIC_SUPABASE_URL`
  - `SUPABASE_KEY` / `NEXT_PUBLIC_SUPABASE_ANON_KEY`
  - `SUPABASE_SERVICE_ROLE_KEY`
- **Fallback Implementation (`frontend/app/lib/authBackend.ts`):**
  Provides in-memory session management when Supabase credentials are not supplied.

---

## 5. Machine Learning Pipeline & Directed Graph Cascade Engine

### 5.1 The 16-Feature Vector Architecture
Every model query converts ambient spatial and temporal parameters into this standardized 16-element feature vector:

$$\mathbf{x} = \begin{bmatrix}
x_1: \text{day\_of\_week} & x_2: \text{hour} & x_3: \text{is\_weekend} & x_4: \text{is\_workday} \\
x_5: \text{zone} & x_6: \text{category} & x_7: \text{area\_type} & x_8: \text{weather\_condition} \\
x_9: \text{is\_monsoon\_season} & x_{10}: \text{is\_public\_holiday} & x_{11}: \text{temp} & x_{12}: \text{humidity} \\
x_{13}: \text{windspeed} & x_{14}: \text{precipprob} & x_{15}: \text{holiday\_type} & x_{16}: \text{line\_density}
\end{bmatrix}$$

### 5.2 Model Training Pipeline (`train_model.py`)
```python
# Extract from backend/model/train_model.py
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=10, random_state=42)
model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred) # Evaluated at < 4.2 points
r2 = r2_score(y_test, y_pred)            # Evaluated at > 0.89
```

### 5.3 Directed Graph Transit Modeling & Cascade Engine (`cascade_engine.py`)
Human transit surges propagate along physical rail and metro corridors. The network is modeled as a directed graph $G = (V, E)$, where each vertex $v \in V$ is a station and each directed edge $e = (u, v) \in E$ has two properties:
- $\tau(u, v)$: Average transit travel time in minutes.
- $\alpha(u, v)$: Capacity transfer factor ($0 < \alpha \le 1.0$), representing the proportion of displaced passengers diverted along that edge.

```
       [Kandivali] ──(4m, 0.90)──> [Malad] ──(5m, 0.90)──> [Goregaon]
                                                               │ (5m, 0.90)
                                                               ▼
 [Versova Metro] <──(5m, 0.80)── [Andheri Metro] <──(2m)──── [Andheri Station]
                                                               │ (5m, 0.80)
                                                               ▼
                                                          [Vile Parle]
```

#### BFS Cascade Propagation Algorithm
```python
def propagate_cascade(origin: str, initial_score: int, current_hour: int, max_hops: int = 3, overflow_threshold: int = 70):
    if initial_score < overflow_threshold:
        return []
    visited = {origin}
    waves = []
    queue = [(origin, initial_score, 0, 1.0)] # station, score, cumulative_eta, confidence

    while queue:
        station, parent_score, eta_so_far, confidence = queue.pop(0)
        neighbors = MUMBAI_TRANSIT_GRAPH.get(station, [])
        for neighbor, travel_min, transfer_factor in neighbors:
            if neighbor in visited:
                continue
            visited.add(neighbor)
            new_eta = eta_so_far + travel_min
            # Downstream impact score with decay
            impact_score = int(round(parent_score * transfer_factor * 0.85))
            new_confidence = round(confidence * 0.85, 2)
            if impact_score >= 35:
                waves.append({
                    "station": neighbor,
                    "eta_minutes": new_eta,
                    "impact_score": impact_score,
                    "confidence": new_confidence,
                    "source": station
                })
                if len(visited) < max_hops * 3:
                    queue.append((neighbor, impact_score, new_eta, new_confidence))
    return sorted(waves, key=lambda x: x["eta_minutes"])
```

### 5.4 Network Pulse & Station Safety Indices
- **Network Pulse (City Transit Health, 0–100):**
  $$\text{Pulse} = \sum_{z \in \text{Zones}} w_z \cdot S_z$$
  Where $w_{\text{railway}} = 0.42$, $w_{\text{metro}} = 0.22$, $w_{\text{bus}} = 0.15$, $w_{\text{hub}} = 0.10$, $w_{\text{auto}} = 0.06$, $w_{\text{other}} = 0.05$.
- **Station Safety Score Formula:**
  $$\text{Safety Score} = 100 - (0.35 \cdot \text{Crowd} + 0.20 \cdot \text{AQI}_{\text{pen}} + 0.15 \cdot \text{Weather}_{\text{pen}} + 0.10 \cdot \text{Rain}_{\text{pen}} + 0.15 \cdot \text{HITL}_{\text{pen}} + 0.05 \cdot \text{Tide}_{\text{pen}})$$

---

## 6. Multi-Signal AI Agent & LangGraph Pipeline

The reasoning engine in `backend/agents/langgraph_flow.py` coordinates query parsing, signal ingestion, ML evaluation, and conversational explanation through a 5-node state machine:

```
                  ┌──────────────────────┐
                  │      User Query      │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │   parse_query_node   │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │  fetch_signals_node  │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │  predict_crowd_node  │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │     explain_node     │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │     suggest_node     │
                  └──────────┬───────────┘
                             ▼
                  ┌──────────────────────┐
                  │   JSON + Trace UI    │
                  └──────────────────────┘
```

### 6.1 State Machine Specification (`AgentState`)
```python
class AgentState(TypedDict):
    query: str
    location: Optional[str]
    hour: Optional[int]
    day_type: Optional[int]              # 0: Weekday, 1: Weekend
    intent: str                          # 'predict' | 'best_time' | 'compare'
    comparison_locations: List[str]
    weather: Optional[dict]
    traffic: Optional[dict]
    tides: Optional[dict]
    events: Optional[List[dict]]
    aqi: Optional[dict]
    social_signals: Optional[dict]
    live_reports: Optional[List[dict]]   # Crowdsourced ground-truth alerts
    prediction: Optional[str]            # 'Low' | 'Moderate' | 'High' | 'Critical'
    raw_score: Optional[float]           # Float 0 to 100
    confidence: Optional[float]          # Probability 0.0 to 1.0
    reasons: Optional[List[str]]         # 3 localized explanations
    suggestions: Optional[List[str]]     # 2 actionable alternatives
    reasoning_trace: List[str]           # UI animation trace steps
```

### 6.2 Prompt Engineering & Mumbai Shorthand Parsing
The parser prompt handles colloquial terms like *"VT"*, *"Bandra W"*, *"Churchgate fast"*, and *"Evening peak"*:
```python
PARSER_PROMPT = """You are the ForeVia Mumbai Analysis Agent.
Extract location details and user intent from the query.
Intent can be 'predict' (default), 'best_time' (when should I go?), or 'compare' (which is better?).
Query: {query}
Format EXACTLY as valid JSON with keys: 'location' (string), 'hour' (integer 0-23), 'day_type' (integer: 0 for weekday, 1 for weekend), 'intent' (string).
Context: Mumbai uses 9 location types: Railway, Metro, Bus Stops, Auto Zones, Malls, Markets, Beaches, Religious, Office.
Do not output markdown format or backticks, just raw JSON."""
```

---

## 7. Backend Server Architecture & API Specification

### 7.1 Server Configuration (`main.py`)
- **Framework:** FastAPI with Uvicorn.
- **Port:** Default `5000` (or configured via `$PORT`).
- **Security:** `x-api-key: CROWDSENSE_ENTERPRISE_KEY_2026`.
- **Pre-Warming:** Invocations executed during `@app.on_event("startup")` warm up both the LangChain model and Scikit-learn pipelines.

### 7.2 Complete Endpoint Reference

| Method | Endpoint | Query / Body Parameters | Return Schema | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `GET` | `/predict` | `location: str`, `hour: Optional[int]` | `{"location", "hour", "crowd_score", "category", "source"}` | Fast crowd score prediction. |
| `GET` | `/predict-detailed`| `location: str`, `hour: Optional[int]` | `{"features", "signals", "raw_score", "crowd_score"}` | Detailed signal and feature inspection. |
| `GET` | `/model-info` | None | `{"feature_importances": {feat: weight}}` | Feature importance rankings. |
| `POST` | `/query` | `{"query": str}` | Full `AgentState` object | Natural language query with reasoning trace. |
| `GET` | `/compare` | `hour: int` | `{"ranked_locations": [CompareLocation, ...]}` | Network-wide station comparison. |
| `GET` | `/best-time` | `location: str`, `day_type: str` | `{"best_times": [{"hour", "crowd_score"}, ...]}` | Top 3 lowest-crowd departure times. |
| `GET` | `/heatmap` | `location: str` | `{"location", "heatmap": [[int x 18] x 7]}` | 7-day × 18-hour density matrix. |
| `GET` | `/pulse` | None | `{"pulse", "status", "color", "top_crowded", ...}` | Aggregate city transit health index. |
| `GET` | `/safety-score`| `location: str` | `{"safety_score", "grade", "color", "breakdown"}` | Safety index (0–100) and letter grade. |
| `GET` | `/cascade` | `origin: str`, `score: int`, `hour: int` | `{"origin", "initial_score", "cascade_waves": [...]}` | BFS propagation waves from origin. |
| `POST` | `/report` | `{"location", "report_type", "lat", "lng"}` | `{"status": "success"}` | Submits human crowd reports. |
| `POST` | `/report-ai` | `{"text": str}` | `{"status", "data": {location, mode, title, ...}}` | AI extraction from unstructured reports. |
| `WS` | `/ws/live` | WebSocket connection | Pushes `{type: "snapshot", pulse, top_zones}` every 15s | Live push updates for dashboards. |

---

## 8. Database & Persistence Architecture

### 8.1 SQLite Telemetry (`models.py`)
- **`prediction_logs` Table:** Logs every LangGraph query, timestamp, input parameters, model scores, and ambient conditions to generate ongoing operational datasets.
- **`live_reports` Table:** Stores crowdsourced passenger observations with location, category (`Stampede Risk`, `Train Halted`, `Empty`), and timestamps.

### 8.2 Supabase PostgreSQL Schema (`supabase_setup.sql`)
- **`users` Table:** Commuter credentials and profiles with Row Level Security.
- **`live_stations` Table:** Dynamic station status records for Western, Central, and Metro lines.
- **`ticker_alerts` Table:** Real-time disruption announcements delivered via PostgreSQL CDC.

---

## 9. Frontend Architecture (Next.js 16 + React 19 + TypeScript)

### 9.1 Design System & Tokens
- **Theme:** Cyber-Industrial Dark Mode.
- **Backgrounds:** Deep Carbon (`#0A0A0A`), Panel Surface (`#111111`), Glass Overlay (`rgba(17,17,17,0.8)` with `backdrop-filter: blur(12px)`).
- **Accents:** Safety Orange (`#FF5500`), Electric Yellow (`#FDE047`), Emerald (`#22C55E`), Crimson (`#EF4444`).
- **Typography:** `Syne` (Headings), `JetBrains Mono` (Telemetry & Code), `Outfit` (Body).

### 9.2 Route Inventory
- `/`: Landing page, live ticker, feature importance bars, search bar, and station cards.
- `/dashboard`: Network pulse gauge, 05:00–22:00 time slider, zone vulnerability breakdown, and cascade charts.
- `/commuter`: Conversational search, voice input, speech synthesis, animated reasoning traces, and recommendation cards.
- `/analytics`: 7×18 weekly crowd density heatmaps and modal split statistics.
- `/alerts`: Live incident feed with severity filters and unstructured AI report submission.
- `/map`: Google Maps integration with custom dark vector styles (`style.json`) and color-coded station markers.
- `/login` & `/signup`: Commuter authentication with dual-mode Supabase and offline local fallbacks.

---

## 10. Proposed Modern & Clean Folder Structure for the New Project

The existing repository works well, but exhibits common hackathon pain points:
- Datasets, test outputs, and core logic are co-located in `backend/`.
- `backend/model/` and `backend/models/` exist as separate, potentially confusing directories.
- Frontend utilities and pages were intertwined, and root `.gitignore` issues previously excluded `frontend/app/lib/`.

Below is the **production-grade clean monorepo architecture** recommended for your new project:

```
forevia-platform/                        # Monorepo root
├── .github/
│   └── workflows/                       # CI/CD pipelines (test, lint, build, deploy)
│       ├── api-ci.yml
│       └── web-ci.yml
├── docker/                              # Container configurations
│   ├── Dockerfile.api                   # FastAPI production container
│   ├── Dockerfile.web                   # Next.js multi-stage build container
│   └── docker-compose.yml               # Complete local stack (API + Web + Redis + DB)
├── Makefile                             # Common developer commands (make dev, make train)
├── .env.example                         # Unified environment template
├── .gitignore                           # Production ignore rules
│
├── data/                                # Managed Datasets & DVC Trackers
│   ├── raw/                             # Downloaded raw CSVs, KMLs, and PDFs
│   ├── processed/                       # Cleaned, merged master datasets
│   └── dvc.yaml                         # Data Version Control pipeline definition
│
├── packages/                            # Shared Monorepo Packages
│   ├── contracts/                       # Shared TypeScript & Python API schemas
│   │   ├── src/
│   │   │   ├── types.ts                 # TypeScript interfaces for API payloads
│   │   │   └── schemas.json             # JSON Schema single source of truth
│   │   └── package.json
│   └── config/                          # Shared linting, formatting, and TS configs
│       ├── tsconfig.base.json
│       └── eslint-preset.js
│
├── apps/                                # Application Services
│   │
│   ├── api/                             # FastAPI Backend (Clean Hexagonal Architecture)
│   │   ├── pyproject.toml               # Poetry / UV dependency configuration
│   │   ├── app/
│   │   │   ├── main.py                  # Server bootstrap & lifecycle hooks
│   │   │   │
│   │   │   ├── core/                    # Core Infrastructure
│   │   │   │   ├── config.py            # Pydantic BaseSettings loading .env
│   │   │   │   ├── security.py          # API key & JWT auth dependencies
│   │   │   │   ├── logging.py           # Structured JSON log formatter
│   │   │   │   └── exceptions.py        # Global HTTP error handlers
│   │   │   │
│   │   │   ├── domain/                  # Pure Business Logic & Domain Models
│   │   │   │   ├── entities.py          # Station, CrowdReport, Pulse dataclasses
│   │   │   │   ├── graph.py             # Transit network topology & adjacency list
│   │   │   │   └── cascade.py           # Pure cascade propagation mathematics
│   │   │   │
│   │   │   ├── services/                # Application Services & Orchestration
│   │   │   │   ├── predictor.py         # ML model inference service
│   │   │   │   ├── agent.py             # LangGraph agent orchestration service
│   │   │   │   ├── signals.py           # Parallel signal aggregation coordinator
│   │   │   │   └── safety.py            # Safety score and letter grade generator
│   │   │   │
│   │   │   ├── adapters/                # External Tool Integrations (I/O)
│   │   │   │   ├── weather.py           # OpenWeatherMap client
│   │   │   │   ├── traffic.py           # Google Maps Routes client
│   │   │   │   ├── tomtom.py            # TomTom Traffic Flow client
│   │   │   │   ├── tides.py             # WorldTides client
│   │   │   │   ├── events.py            # PredictHQ client
│   │   │   │   ├── aqi.py               # IQAir AirVisual client
│   │   │   │   └── social.py            # X (Twitter) API v2 client
│   │   │   │
│   │   │   ├── storage/                 # Persistence Adapters
│   │   │   │   ├── database.py          # SQLAlchemy session engine
│   │   │   │   ├── models.py            # Telemetry ORM models
│   │   │   │   └── repositories.py      # Data access layer for logs & reports
│   │   │   │
│   │   │   └── api/                     # Presentation Layer (HTTP & WebSockets)
│   │   │       ├── dependencies.py      # Dependency injection providers
│   │   │       ├── v1/                  # Versioned API routes
│   │   │       │   ├── router.py        # Master v1 router aggregation
│   │   │       │   ├── predict.py       # /predict and /predict-detailed
│   │   │       │   ├── agent.py         # /query natural language endpoint
│   │   │       │   ├── analytics.py     # /compare, /best-time, /heatmap
│   │   │       │   ├── network.py       # /pulse, /safety-score, /cascade
│   │   │       │   └── reports.py       # /report and /report-ai
│   │   │       └── websockets/
│   │   │           └── live_stream.py   # /ws/live real-time snapshot broadcast
│   │   │
│   │   ├── ml/                          # Machine Learning Engineering
│   │   │   ├── pipelines/
│   │   │   │   ├── train.py             # End-to-end model training script
│   │   │   │   ├── evaluate.py          # Validation metrics & confusion matrix
│   │   │   │   └── preprocess.py        # Feature extraction and encoding pipeline
│   │   │   └── artifacts/               # Serialized model binaries (.pkl, .joblib)
│   │   │
│   │   └── tests/                       # Automated Test Suite
│   │       ├── unit/                    # Fast isolated unit tests
│   │       ├── integration/             # External API integration tests
│   │       └── e2e/                     # End-to-end HTTP request tests
│   │
│   └── web/                             # Next.js 16 (App Router) Frontend
│       ├── package.json
│       ├── next.config.ts
│       ├── tsconfig.json
│       ├── src/
│       │   ├── app/                     # Route Handlers & Server Layouts
│       │   │   ├── layout.tsx           # Global font imports & metadata
│       │   │   ├── globals.css          # Design system variables & utilities
│       │   │   ├── page.tsx             # Landing hero view
│       │   │   ├── dashboard/page.tsx   # Executive command console
│       │   │   ├── commuter/page.tsx    # Commuter AI assistant
│       │   │   ├── analytics/page.tsx   # 7x18 heatmap visualizer
│       │   │   ├── alerts/page.tsx      # Real-time incident center
│       │   │   ├── map/page.tsx         # Google Maps live transit view
│       │   │   ├── login/page.tsx       # Auth view
│       │   │   ├── signup/page.tsx      # User registration
│       │   │   └── api/auth/            # Next.js route handlers
│       │   │
│       │   ├── modules/                 # Feature-Sliced Business Modules
│       │   │   ├── commuter/            # Commuter UI components, hooks, and types
│       │   │   ├── dashboard/           # Pulse gauge and zone table components
│       │   │   ├── analytics/           # Heatmap renderer and modal split graphs
│       │   │   ├── alerts/              # Incident feed and submission forms
│       │   │   └── map/                 # Google Maps provider, styles, markers
│       │   │
│       │   ├── shared/                  # Shared Code Across Modules
│       │   │   ├── components/          # Pure UI components (Button, Card, Badge, Modal)
│       │   │   ├── hooks/               # useAuthGuard, useWebSocket, useSpeechRecognition
│       │   │   ├── lib/                 # apiClient, supabaseClient, formatters
│       │   │   └── styles/              # mapStyles.json, animations.css
│       │   │
│       │   └── types/                   # Frontend-specific type declarations
│       └── public/                      # Static icons, logos, and illustrations
```

---

## 11. Step-by-Step Blueprint to Build ForeVia From Scratch

### Step 1: Clone Repositories & Install Dependencies
```bash
# 1. Create directory and initialize Git
mkdir forevia-platform && cd forevia-platform
git init
```

#### Backend Requirements (`apps/api/requirements.txt`):
```text
fastapi==0.115.0
uvicorn==0.30.6
pydantic==2.9.2
pydantic-settings==2.5.2
requests==2.32.3
pandas>=2.2.3
numpy>=1.26.4
scikit-learn>=1.5.0
joblib>=1.4.2
pyyaml==6.0.2
python-dotenv==1.0.1
langchain==0.3.1
langchain-openai==0.2.1
langchain-core==0.3.6
langgraph==0.2.28
openai==1.51.0
supabase==2.9.0
httpx==0.27.2
websockets==13.1
gunicorn==23.0.0
sqlalchemy==2.0.36
tweepy==4.14.0
fastmcp==0.4.1
```

```bash
# Set up backend virtual environment
cd apps/api
python -m venv venv
# Windows: .\venv\Scripts\activate | Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

#### Frontend Package Manifest (`apps/web/package.json`):
```json
{
  "name": "forevia",
  "version": "0.1.0",
  "private": true,
  "scripts": {
    "dev": "next dev",
    "build": "next build",
    "start": "next start",
    "lint": "eslint"
  },
  "dependencies": {
    "@supabase/supabase-js": "^2.100.1",
    "@vis.gl/react-google-maps": "^1.8.1",
    "next": "16.2.1",
    "react": "19.2.4",
    "react-dom": "19.2.4"
  },
  "devDependencies": {
    "@tailwindcss/postcss": "^4",
    "@types/node": "^20",
    "@types/react": "^19",
    "@types/react-dom": "^19",
    "dotenv": "^17.3.1",
    "eslint": "^9",
    "eslint-config-next": "16.2.1",
    "server-only": "^0.0.1",
    "tailwindcss": "^4",
    "typescript": "^5"
  }
}
```

```bash
# Install frontend dependencies
cd ../web
npm install
```

### Step 2: Download & Populate Datasets
Download the datasets using the links in Section 3 and place them in `data/raw/`:
- `mumbai_master_dataset_v3.csv` $\rightarrow$ `data/raw/mumbai_master_dataset_v3.csv`
- `Mumbai Local Train Dataset.csv` $\rightarrow$ `data/raw/trains.csv`
- `rainfall.csv` $\rightarrow$ `data/raw/rainfall.csv`
- `2018.csv` through `2021.csv` $\rightarrow$ `data/raw/holidays/`

### Step 3: Train & Serialize the Machine Learning Models
```bash
cd apps/api
python ml/pipelines/train.py
# Generates artifacts in ml/artifacts/:
# - crowd_model.pkl
# - encoders.joblib
```

### Step 4: Configure Environment Variables
Create `.env` in `apps/api/` and `.env.local` in `apps/web/`:

```env
# apps/api/.env
PORT=5000
OPENROUTER_API_KEY=your_key
OPENWEATHER_API_KEY=your_key
GOOGLE_MAPS_API_KEY=your_key
TOMTOM_API_KEY=your_key
AIRVISUAL_API_KEY=your_key
WORLD_TIDES_API_KEY=your_key
PREDICT_HQ_API_KEY=your_key
X_BEARER_TOKEN=your_token
SUPABASE_URL=https://your-id.supabase.co
SUPABASE_KEY=your_service_role_key
CROWDSENSE_ENTERPRISE_KEY_2026=CROWDSENSE_ENTERPRISE_KEY_2026
```

```env
# apps/web/.env.local
NEXT_PUBLIC_API_URL=http://localhost:5000
NEXT_PUBLIC_API_KEY=CROWDSENSE_ENTERPRISE_KEY_2026
NEXT_PUBLIC_SUPABASE_URL=https://your-id.supabase.co
NEXT_PUBLIC_SUPABASE_ANON_KEY=your_anon_key
NEXT_PUBLIC_GOOGLE_MAPS_API_KEY=your_maps_key
```

### Step 5: Initialize the Supabase Database Schema
Run the contents of `supabase_setup.sql` in the Supabase SQL Editor:
1. Tables created: `users`, `live_stations`, `ticker_alerts`.
2. Row Level Security policies enabled for public access and authenticated insertions.

### Step 6: Launch Development Servers
```bash
# Terminal 1: Backend API
cd apps/api
uvicorn app.main:app --host 0.0.0.0 --port 5000 --reload

# Terminal 2: Frontend Web App
cd apps/web
npm run dev
```

Visit `http://localhost:3000` to interact with the application.

---

## 12. Key Technical Lessons & Edge Cases

1. **Avoid Generic `lib/` in Root `.gitignore`:**
   In monorepos containing Python and Node.js, placing `lib/` in the root `.gitignore` will inadvertently exclude `apps/web/src/shared/lib/` or `frontend/app/lib/`. Always use leading slashes: `/lib/` or `.venv/`.
2. **Prevent Client Crashes on Placeholder URLs:**
   When using Supabase client libraries, initializing `createClient(url, key)` with a non-HTTP placeholder string (e.g., `"your_supabase_url_here"`) will crash the build during static page generation. Always validate URL formatting before calling `createClient()`.
3. **Pre-Warm Models on Startup:**
   LLMs and Scikit-learn regressors incur a 2–4 second cold-start penalty on the first request. Executing a warm-up inference during the server's startup hook reduces subsequent user latency to sub-second speeds.
4. **Resilient Third-Party API Architecture:**
   External APIs will experience rate limits or network timeouts during demos and high-traffic periods. Every signal ingestion module must maintain a realistic seasonal baseline fallback to ensure uninterrupted operation.

---

## 13. Complete Master Location Registry (`MUMBAI_LOCATIONS`) & Sensitivity Matrix

Below is the complete dictionary mapping all 40+ tracked transit nodes in Mumbai, including exact GIS coordinates, transit line codes, and environmental sensitivity flags:

```python
MUMBAI_LOCATIONS = {
    # ── Western Railway (WR) ──────────────────────────────────────────────────
    "Borivali Station":         {"type": "railway", "lat": 19.2307, "lon": 72.8567, "line": "WR", "tide_sensitive": False, "event_prone": True},
    "Kandivali Station":        {"type": "railway", "lat": 19.2050, "lon": 72.8520, "line": "WR", "tide_sensitive": False, "event_prone": False},
    "Malad Station":            {"type": "railway", "lat": 19.1862, "lon": 72.8490, "line": "WR", "tide_sensitive": False, "event_prone": False},
    "Goregaon Station":         {"type": "railway", "lat": 19.1663, "lon": 72.8496, "line": "WR", "tide_sensitive": False, "event_prone": False},
    "Jogeshwari Station":       {"type": "railway", "lat": 19.1385, "lon": 72.8490, "line": "WR", "tide_sensitive": False, "event_prone": False},
    "Andheri Station":          {"type": "railway", "lat": 19.1197, "lon": 72.8464, "line": "WR", "tide_sensitive": False, "event_prone": True},
    "Vile Parle Station":       {"type": "railway", "lat": 19.0993, "lon": 72.8454, "line": "WR", "tide_sensitive": False, "event_prone": False},
    "Santacruz Station":        {"type": "railway", "lat": 19.0826, "lon": 72.8408, "line": "WR", "tide_sensitive": False, "event_prone": False},
    "Khar Road Station":        {"type": "railway", "lat": 19.0697, "lon": 72.8377, "line": "WR", "tide_sensitive": False, "event_prone": False},
    "Bandra Station":           {"type": "railway", "lat": 19.0544, "lon": 72.8392, "line": "WR", "tide_sensitive": False, "event_prone": True},
    "Mahim Station":            {"type": "railway", "lat": 19.0380, "lon": 72.8408, "line": "WR", "tide_sensitive": True,  "event_prone": False},
    "Matunga Station":          {"type": "railway", "lat": 19.0268, "lon": 72.8450, "line": "WR", "tide_sensitive": False, "event_prone": False},
    "Dadar Station":            {"type": "railway", "lat": 19.0178, "lon": 72.8478, "line": "WR", "tide_sensitive": False, "event_prone": True},

    # ── Central Railway (CR) & Beyond ─────────────────────────────────────────
    "CST / CSMT":               {"type": "railway", "lat": 18.9400, "lon": 72.8354, "line": "CR", "tide_sensitive": False, "event_prone": True},
    "Kurla Station":            {"type": "railway", "lat": 19.0654, "lon": 72.8793, "line": "CR", "tide_sensitive": False, "event_prone": True},
    "Ghatkopar Station":        {"type": "railway", "lat": 19.0860, "lon": 72.9081, "line": "CR", "tide_sensitive": False, "event_prone": False},
    "Mulund Station":           {"type": "railway", "lat": 19.1718, "lon": 72.9579, "line": "CR", "tide_sensitive": False, "event_prone": False},
    "Thane Station":            {"type": "transit_hub", "lat": 19.1880, "lon": 72.9688, "line": "CR", "tide_sensitive": False, "event_prone": True},
    "Kalyan Station":           {"type": "railway", "lat": 19.2359, "lon": 73.1299, "line": "CR", "tide_sensitive": False, "event_prone": False},
    "Dombivali Station":        {"type": "railway", "lat": 19.2184, "lon": 73.0843, "line": "CR", "tide_sensitive": False, "event_prone": False},
    "Ulhasnagar Station":       {"type": "railway", "lat": 19.2215, "lon": 73.1636, "line": "CR", "tide_sensitive": False, "event_prone": False},
    "Ambernath Station":        {"type": "railway", "lat": 19.2083, "lon": 73.1936, "line": "CR", "tide_sensitive": False, "event_prone": False},
    "Badlapur Station":         {"type": "railway", "lat": 19.1668, "lon": 73.2362, "line": "CR", "tide_sensitive": False, "event_prone": False},
    "Kopar Khairane Station":   {"type": "railway", "lat": 19.0993, "lon": 73.0157, "line": "CR", "tide_sensitive": False, "event_prone": False},
    "Panvel Station":           {"type": "transit_hub", "lat": 18.9937, "lon": 73.1108, "line": "CR", "tide_sensitive": False, "event_prone": False},

    # ── Metro Lines ───────────────────────────────────────────────────────────
    "Versova Metro":            {"type": "metro", "lat": 19.1326, "lon": 72.8194, "line": "Metro-1", "tide_sensitive": False, "event_prone": False},
    "DN Nagar Metro":           {"type": "metro", "lat": 19.1235, "lon": 72.8298, "line": "Metro-1", "tide_sensitive": False, "event_prone": False},
    "Andheri Metro":            {"type": "metro", "lat": 19.1172, "lon": 72.8490, "line": "Metro-1", "tide_sensitive": False, "event_prone": True},
    "Chakala Metro":            {"type": "metro", "lat": 19.1085, "lon": 72.8670, "line": "Metro-1", "tide_sensitive": False, "event_prone": False},
    "Ghatkopar Metro":          {"type": "metro", "lat": 19.0855, "lon": 72.9082, "line": "Metro-1", "tide_sensitive": False, "event_prone": False},
    "BKC Metro":                {"type": "metro", "lat": 19.0617, "lon": 72.8711, "line": "Metro-2A", "tide_sensitive": False, "event_prone": False},
    "Aarey Metro":              {"type": "metro", "lat": 19.1626, "lon": 72.8796, "line": "Metro-3", "tide_sensitive": False, "event_prone": False},
    "SEEPZ Metro":              {"type": "metro", "lat": 19.1150, "lon": 72.8696, "line": "Metro-3", "tide_sensitive": False, "event_prone": False},

    # ── BEST Bus Hubs ─────────────────────────────────────────────────────────
    "Andheri Bus Depot":        {"type": "bus_stop", "lat": 19.1115, "lon": 72.8326, "line": "BEST", "tide_sensitive": False, "event_prone": False},
    "Kurla BEST Depot":         {"type": "bus_stop", "lat": 19.0714, "lon": 72.8775, "line": "BEST", "tide_sensitive": False, "event_prone": False},
    "Wadala Bus Depot":         {"type": "bus_stop", "lat": 19.0175, "lon": 72.8598, "line": "BEST", "tide_sensitive": False, "event_prone": False},
    "Backbay Bus Stop":         {"type": "bus_stop", "lat": 18.9285, "lon": 72.8305, "line": "BEST", "tide_sensitive": False, "event_prone": False},
    "Shivaji Park Bus Stop":    {"type": "bus_stop", "lat": 19.0258, "lon": 72.8376, "line": "BEST", "tide_sensitive": False, "event_prone": True},
    "Sion Bus Depot":           {"type": "bus_stop", "lat": 19.0418, "lon": 72.8634, "line": "BEST", "tide_sensitive": False, "event_prone": False},

    # ── Auto / Cab Zones ──────────────────────────────────────────────────────
    "Andheri Auto Stand":       {"type": "auto_zone", "lat": 19.1180, "lon": 72.8468, "tide_sensitive": False, "event_prone": False},
    "Bandra Auto Stand":        {"type": "auto_zone", "lat": 19.0560, "lon": 72.8410, "tide_sensitive": False, "event_prone": False},
    "Dadar Auto Stand":         {"type": "auto_zone", "lat": 19.0190, "lon": 72.8462, "tide_sensitive": False, "event_prone": False},
    "Thane Auto Stand":         {"type": "auto_zone", "lat": 19.1867, "lon": 72.9717, "tide_sensitive": False, "event_prone": False},
    "Kurla Cab Zone":           {"type": "auto_zone", "lat": 19.0672, "lon": 72.8790, "tide_sensitive": False, "event_prone": False},
    "Airport Cab Zone T2":      {"type": "auto_zone", "lat": 19.0960, "lon": 72.8721, "tide_sensitive": False, "event_prone": False},

    # ── Malls & Commercial Hubs ───────────────────────────────────────────────
    "Phoenix Palladium":        {"type": "mall", "lat": 18.9952, "lon": 72.8258, "tide_sensitive": False, "event_prone": False},
    "Infinity Mall Andheri":    {"type": "mall", "lat": 19.1343, "lon": 72.8269, "tide_sensitive": False, "event_prone": False},
    "R-City Mall Ghatkopar":    {"type": "mall", "lat": 19.0862, "lon": 72.9148, "tide_sensitive": False, "event_prone": False},
    "Oberoi Mall Goregaon":     {"type": "mall", "lat": 19.1604, "lon": 72.8492, "tide_sensitive": False, "event_prone": False},
    "Viviana Mall Thane":       {"type": "mall", "lat": 19.2132, "lon": 72.9685, "tide_sensitive": False, "event_prone": False},
    "Inorbit Mall Malad":       {"type": "mall", "lat": 19.1781, "lon": 72.8453, "tide_sensitive": False, "event_prone": False},

    # ── Markets & Bazaars ─────────────────────────────────────────────────────
    "Crawford Market":          {"type": "market", "lat": 18.9472, "lon": 72.8344, "tide_sensitive": False, "event_prone": False},
    "Linking Road Market":      {"type": "market", "lat": 19.0583, "lon": 72.8300, "tide_sensitive": False, "event_prone": False},
    "Colaba Causeway":          {"type": "market", "lat": 18.9148, "lon": 72.8289, "tide_sensitive": False, "event_prone": False},
    "Fashion Street":           {"type": "market", "lat": 18.9412, "lon": 72.8302, "tide_sensitive": False, "event_prone": False},
    "Dharavi Market":           {"type": "market", "lat": 19.0422, "lon": 72.8534, "tide_sensitive": False, "event_prone": False},

    # ── Beaches & Coastal Promenades ──────────────────────────────────────────
    "Juhu Beach":               {"type": "beach", "lat": 19.1026, "lon": 72.8242, "tide_sensitive": True,  "event_prone": True},
    "Marine Drive":             {"type": "beach", "lat": 18.9438, "lon": 72.8231, "tide_sensitive": True,  "event_prone": False},
    "Girgaon Chowpatty":        {"type": "beach", "lat": 18.9545, "lon": 72.8153, "tide_sensitive": True,  "event_prone": True},
    "Aksa Beach":               {"type": "beach", "lat": 19.1870, "lon": 72.7970, "tide_sensitive": True,  "event_prone": False},
    "Versova Beach":            {"type": "beach", "lat": 19.1310, "lon": 72.8147, "tide_sensitive": True,  "event_prone": False},

    # ── Religious Sites ───────────────────────────────────────────────────────
    "Siddhivinayak Temple":     {"type": "religious", "lat": 19.0177, "lon": 72.8302, "tide_sensitive": False, "event_prone": True},
    "Haji Ali Dargah":          {"type": "religious", "lat": 18.9827, "lon": 72.8089, "tide_sensitive": True,  "event_prone": True},
    "Mahalaxmi Temple":         {"type": "religious", "lat": 18.9787, "lon": 72.8094, "tide_sensitive": False, "event_prone": True},
    "Mount Mary Church":        {"type": "religious", "lat": 19.0467, "lon": 72.8286, "tide_sensitive": False, "event_prone": True},
    "Iskcon Temple Juhu":       {"type": "religious", "lat": 19.1088, "lon": 72.8267, "tide_sensitive": False, "event_prone": True},

    # ── Office / Central Business Districts ───────────────────────────────────
    "BKC":                      {"type": "office_zone", "lat": 19.0674, "lon": 72.8681, "tide_sensitive": False, "event_prone": False},
    "Nariman Point":            {"type": "office_zone", "lat": 18.9210, "lon": 72.8232, "tide_sensitive": False, "event_prone": False},
    "Lower Parel":              {"type": "office_zone", "lat": 18.9993, "lon": 72.8355, "tide_sensitive": False, "event_prone": False},
    "Powai":                    {"type": "office_zone", "lat": 19.1176, "lon": 72.9060, "tide_sensitive": False, "event_prone": False},

    # ── Stadiums & Large Venues ───────────────────────────────────────────────
    "Wankhede Stadium":         {"type": "stadium", "lat": 18.9375, "lon": 72.8252, "tide_sensitive": False, "event_prone": True},
    "DY Patil Stadium":         {"type": "stadium", "lat": 19.0434, "lon": 73.0179, "tide_sensitive": False, "event_prone": True}
}

# Signal Sensitivity Weights
SIGNAL_WEIGHTS = {
    "railway":    {"hour": 0.9, "weather": 0.4, "traffic": 0.2, "tide": 0.0, "event": 0.6, "aqi": 0.1},
    "metro":      {"hour": 0.85, "weather": 0.3, "traffic": 0.3, "tide": 0.0, "event": 0.5, "aqi": 0.1},
    "transit_hub":{"hour": 0.8, "weather": 0.3, "traffic": 0.4, "tide": 0.0, "event": 0.5, "aqi": 0.1},
    "bus_stop":   {"hour": 0.75, "weather": 0.5, "traffic": 0.5, "tide": 0.0, "event": 0.4, "aqi": 0.2},
    "auto_zone":  {"hour": 0.8, "weather": 0.4, "traffic": 0.6, "tide": 0.0, "event": 0.3, "aqi": 0.1},
    "mall":       {"hour": 0.6, "weather": 0.6, "traffic": 0.4, "tide": 0.0, "event": 0.7, "aqi": 0.1},
    "office_zone":{"hour": 0.9, "weather": 0.2, "traffic": 0.3, "tide": 0.0, "event": 0.1, "aqi": 0.1},
    "beach":      {"hour": 0.5, "weather": 0.8, "traffic": 0.1, "tide": 0.9, "event": 0.7, "aqi": 0.3},
    "market":     {"hour": 0.7, "weather": 0.5, "traffic": 0.5, "tide": 0.0, "event": 0.8, "aqi": 0.2},
    "religious":  {"hour": 0.8, "weather": 0.3, "traffic": 0.2, "tide": 0.1, "event": 0.9, "aqi": 0.1},
    "tourism":    {"hour": 0.6, "weather": 0.6, "traffic": 0.3, "tide": 0.2, "event": 0.5, "aqi": 0.2},
    "airport":    {"hour": 0.7, "weather": 0.3, "traffic": 0.5, "tide": 0.0, "event": 0.2, "aqi": 0.1},
    "stadium":    {"hour": 0.3, "weather": 0.4, "traffic": 0.3, "tide": 0.0, "event": 1.0, "aqi": 0.1}
}
```

---

## 14. Gaussian Rush-Hour Mathematical Formulations

To generate realistic baseline curves for hours 0 to 23 across different facility types, ForeVia uses dual-Gaussian bell curve formulations:

### 1. Railway, Metro & Feeder Bus Stops
Morning rush peak at 09:00 ($\sigma = 1.2$) and evening rush peak at 18:00 ($\sigma = 1.5$):
$$S_{\text{rush}}(h) = 35 \cdot \exp\left(-\frac{1}{2}\left(\frac{h - 9}{1.2}\right)^2\right) + 35 \cdot \exp\left(-\frac{1}{2}\left(\frac{h - 18}{1.5}\right)^2\right)$$

### 2. Malls & Commercial Centres
Afternoon lunch peak at 13:00 ($\sigma = 2.0$) and evening shopping peak at 19:00 ($\sigma = 2.0$):
$$S_{\text{mall}}(h) = 20 \cdot \exp\left(-\frac{1}{2}\left(\frac{h - 13}{2.0}\right)^2\right) + 25 \cdot \exp\left(-\frac{1}{2}\left(\frac{h - 19}{2.0}\right)^2\right)$$

### 3. Beaches & Leisure Promenades
Mid-morning breeze peak at 10:00 ($\sigma = 2.5$) and sunset promenade peak at 18:00 ($\sigma = 2.0$):
$$S_{\text{beach}}(h) = 18 \cdot \exp\left(-\frac{1}{2}\left(\frac{h - 10}{2.5}\right)^2\right) + 20 \cdot \exp\left(-\frac{1}{2}\left(\frac{h - 18}{2.0}\right)^2\right)$$

### 4. Religious Sites (Temples & Dargahs)
Morning Puja at 08:00 ($\sigma = 1.5$) and evening Aarti/Prayer at 19:00 ($\sigma = 1.5$):
$$S_{\text{religious}}(h) = 22 \cdot \exp\left(-\frac{1}{2}\left(\frac{h - 8}{1.5}\right)^2\right) + 25 \cdot \exp\left(-\frac{1}{2}\left(\frac{h - 19}{1.5}\right)^2\right)$$

### Total Composite Heuristic Formula:
$$\text{Score} = \text{clamp}\Big(0, \, 100, \, \text{Base} + S(h) + \Delta_{\text{night}} + \Delta_{\text{weekend}} + \text{Jitter}\Big)$$
- $\Delta_{\text{night}} = -28$ if $h < 6$ or $h > 22$, else $0$.
- $\Delta_{\text{weekend}} = +15$ for beaches/malls/temples, $-25$ for office zones, $-10$ for railways.
- $\text{Jitter} = (\text{hash}(\text{Location}) \pmod{15}) - 7$.

---

## 15. Complete Supabase PostgreSQL Production Schema

Execute this full SQL script in your Supabase SQL Editor. It creates all tables, enables Row Level Security (RLS), adds indexes, and configures public policies:

```sql
-- 1. Commuter Accounts Table
CREATE TABLE IF NOT EXISTS public.users (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100) NOT NULL,
    email VARCHAR(255) UNIQUE NOT NULL,
    password VARCHAR(255) NOT NULL,
    role VARCHAR(50) DEFAULT 'commuter',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);
ALTER TABLE public.users ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Allow public select on users" ON public.users FOR SELECT TO public USING (true);
CREATE POLICY "Allow public insert on users" ON public.users FOR INSERT TO public WITH CHECK (true);

-- 2. Real-Time Station Status Table
CREATE TABLE IF NOT EXISTS public.live_stations (
    id SERIAL PRIMARY KEY,
    name VARCHAR(255) NOT NULL,
    line VARCHAR(100) NOT NULL,
    "lineColor" VARCHAR(50) NOT NULL,
    crowd VARCHAR(50) NOT NULL,
    count INTEGER NOT NULL,
    platform VARCHAR(50) NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);
ALTER TABLE public.live_stations ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Allow public select on live_stations" ON public.live_stations FOR SELECT TO public USING (true);
CREATE POLICY "Allow public insert on live_stations" ON public.live_stations FOR INSERT TO public WITH CHECK (true);

-- 3. Breaking Incident Ticker Table
CREATE TABLE IF NOT EXISTS public.ticker_alerts (
    id SERIAL PRIMARY KEY,
    message TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);
ALTER TABLE public.ticker_alerts ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Allow public select on ticker_alerts" ON public.ticker_alerts FOR SELECT TO public USING (true);
CREATE POLICY "Allow public insert on ticker_alerts" ON public.ticker_alerts FOR INSERT TO public WITH CHECK (true);

-- 4. Crowdsourced AI Incident Alerts Table
CREATE TABLE IF NOT EXISTS public.crowd_alerts (
    id SERIAL PRIMARY KEY,
    location VARCHAR(255) NOT NULL,
    mode VARCHAR(100) NOT NULL,
    title VARCHAR(255) NOT NULL,
    description TEXT,
    severity VARCHAR(50) NOT NULL DEFAULT 'moderate', -- 'critical', 'high', 'moderate', 'info'
    crowd INTEGER NOT NULL DEFAULT 50,                -- 0 to 100
    active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT timezone('utc'::text, now()) NOT NULL
);
ALTER TABLE public.crowd_alerts ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Allow public select on crowd_alerts" ON public.crowd_alerts FOR SELECT TO public USING (true);
CREATE POLICY "Allow public insert on crowd_alerts" ON public.crowd_alerts FOR INSERT TO public WITH CHECK (true);
CREATE POLICY "Allow public update on crowd_alerts" ON public.crowd_alerts FOR UPDATE TO public USING (true);

-- 5. Performance Indexes
CREATE INDEX IF NOT EXISTS idx_crowd_alerts_active ON public.crowd_alerts(active, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_live_stations_name ON public.live_stations(name);
CREATE INDEX IF NOT EXISTS idx_users_email ON public.users(email);
```

---

## 16. Standalone Python Synthetic Dataset Generator Script

Save this script as `scripts/generate_mumbai_dataset.py` in your new project to regenerate or expand the 201,480-row dataset at any time:

```python
"""
ForeVia AI — Master Synthetic Transit Dataset Generator
Generates multi-modal spatial-temporal records matching Mumbai's exact commuter behavioral curves.
"""
import csv
import math
import random
from datetime import datetime, timedelta

LOCATIONS = [
    ("Dadar Station", "Central Suburbs", "railway", "mixed", 55),
    ("Andheri Station", "Western Suburbs", "railway", "commercial", 55),
    ("Borivali Station", "Western Suburbs", "railway", "residential", 50),
    ("CST / CSMT", "South Mumbai", "railway", "commercial", 55),
    ("Kurla Station", "Central Suburbs", "railway", "mixed", 52),
    ("Thane Station", "Thane", "transit_hub", "mixed", 52),
    ("Versova Metro", "Western Suburbs", "metro", "residential", 40),
    ("BKC Metro", "Western Suburbs", "metro", "commercial", 45),
    ("Andheri Bus Depot", "Western Suburbs", "bus_stop", "mixed", 45),
    ("Juhu Beach", "Western Suburbs", "beach", "tourist", 35),
    ("Marine Drive", "South Mumbai", "beach", "tourist", 35),
    ("Siddhivinayak Temple", "South Mumbai", "religious", "mixed", 45),
    ("Crawford Market", "South Mumbai", "market", "commercial", 50),
    ("BKC", "Western Suburbs", "office_zone", "commercial", 45),
    ("Phoenix Palladium", "South Mumbai", "mall", "commercial", 38),
]

WEATHER_CONDITIONS = ["Clear", "Cloudy", "Rain", "Heavy Rain", "Thunderstorm"]

def get_peak_addition(category, hour):
    if category in ("railway", "metro", "transit_hub", "bus_stop", "auto_zone"):
        am = 35 * math.exp(-0.5 * ((hour - 9) / 1.2) ** 2)
        pm = 35 * math.exp(-0.5 * ((hour - 18) / 1.5) ** 2)
        return am + pm
    elif category == "mall":
        return 20 * math.exp(-0.5 * ((hour - 13) / 2.0) ** 2) + 25 * math.exp(-0.5 * ((hour - 19) / 2.0) ** 2)
    elif category == "beach":
        return 18 * math.exp(-0.5 * ((hour - 10) / 2.5) ** 2) + 20 * math.exp(-0.5 * ((hour - 18) / 2.0) ** 2)
    elif category == "religious":
        return 22 * math.exp(-0.5 * ((hour - 8) / 1.5) ** 2) + 25 * math.exp(-0.5 * ((hour - 19) / 1.5) ** 2)
    else:
        return 25 * math.exp(-0.5 * ((hour - 9) / 1.5) ** 2) + 25 * math.exp(-0.5 * ((hour - 18) / 1.8) ** 2)

def generate_dataset(output_path="mumbai_master_dataset.csv", days=365):
    start_date = datetime(2024, 1, 1)
    fieldnames = [
        "date", "day_of_week", "day_of_month", "day_of_year", "week_number",
        "month_number", "month_name", "quarter", "year", "season",
        "is_weekend", "is_workday", "is_weekday_mon_fri", "time_slot_24hr",
        "time_slot_12hr", "hour", "time_period_of_day", "location", "zone",
        "category", "area_type", "peak_hour_category", "crowd_score_0_to_100",
        "weather_condition", "is_monsoon_season", "is_public_holiday",
        "is_festival_eve", "festival_name", "festival_type",
        "festival_intensity_1_to_5", "festival_duration_days", "festival_notes"
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for d in range(days):
            current_date = start_date + timedelta(days=d)
            dow = current_date.weekday()
            is_weekend = 1 if dow >= 5 else 0
            is_workday = 1 - is_weekend
            month = current_date.month
            is_monsoon = 1 if month in [6, 7, 8, 9] else 0

            season = "Monsoon" if is_monsoon else ("Summer" if month in [3, 4, 5] else "Winter")

            for hour in range(24):
                time_slot_24 = f"{hour:02d}:00 - {(hour+1)%24:02d}:00"
                period = "Early Morning" if hour < 6 else ("Morning Rush" if hour < 11 else ("Midday" if hour < 17 else ("Evening Rush" if hour < 21 else "Night")))

                for loc, zone, cat, area, base in LOCATIONS:
                    peak = get_peak_addition(cat, hour)
                    night_dip = -28 if hour < 6 or hour > 22 else 0
                    weekend_mod = 15 if is_weekend and cat in ("beach", "mall", "market") else (-20 if is_weekend and cat == "office_zone" else 0)
                    weather = "Rain" if is_monsoon and random.random() < 0.6 else "Clear"
                    weather_mod = -15 if weather == "Rain" and cat == "beach" else (10 if weather == "Rain" and cat == "railway" else 0)
                    jitter = (abs(hash(loc)) % 11) - 5

                    score = int(min(100, max(5, base + peak + night_dip + weekend_mod + weather_mod + jitter)))
                    peak_cat = "Critical-Rush" if score >= 80 else ("High-Peak" if score >= 60 else ("Moderate" if score >= 40 else "Off-Peak"))

                    writer.writerow({
                        "date": current_date.strftime("%Y-%m-%d"),
                        "day_of_week": dow,
                        "day_of_month": current_date.day,
                        "day_of_year": current_date.timetuple().tm_yday,
                        "week_number": current_date.isocalendar()[1],
                        "month_number": month,
                        "month_name": current_date.strftime("%B"),
                        "quarter": f"Q{(month-1)//3 + 1}",
                        "year": current_date.year,
                        "season": season,
                        "is_weekend": is_weekend,
                        "is_workday": is_workday,
                        "is_weekday_mon_fri": 1 if dow < 5 else 0,
                        "time_slot_24hr": time_slot_24,
                        "time_slot_12hr": current_date.replace(hour=hour).strftime("%I %p"),
                        "hour": hour,
                        "time_period_of_day": period,
                        "location": loc,
                        "zone": zone,
                        "category": cat,
                        "area_type": area,
                        "peak_hour_category": peak_cat,
                        "crowd_score_0_to_100": score,
                        "weather_condition": weather,
                        "is_monsoon_season": is_monsoon,
                        "is_public_holiday": 0,
                        "is_festival_eve": 0,
                        "festival_name": "None",
                        "festival_type": "None",
                        "festival_intensity_1_to_5": 1,
                        "festival_duration_days": 0,
                        "festival_notes": "Normal operations"
                    })

    print(f"Generated synthetic master dataset at: {output_path}")

if __name__ == "__main__":
    generate_dataset()
```

---

## 17. Model Context Protocol (MCP) Server Specification (`mcp_server.py`)

ForeVia exposes all of its transit intelligence tools as standard **Model Context Protocol (MCP)** endpoints, enabling LLM-driven IDEs (such as Antigravity, Cursor, and Claude Desktop) to invoke live transit queries directly:

```python
# backend/mcp_server.py
from fastmcp import FastMCP
from tools.weather_tool import get_weather
from tools.traffic_tool import get_traffic
from tools.tide_tool import get_tides
from tools.event_tool import get_events
from tools.aqi_tool import get_aqi
from tools.x_tool import get_x_signals
from tools.mumbai_context import MUMBAI_LOCATIONS

mcp = FastMCP("ForeVia Urban Intelligence")

@mcp.tool()
def fetch_weather(city: str = "Mumbai") -> dict:
    """Fetch live weather data (temp, rain probability, conditions)."""
    return get_weather(city)

@mcp.tool()
def fetch_traffic(origin: str, destination: str) -> dict:
    """Fetch live traffic delay ratios using Google Maps / TomTom."""
    return get_traffic(origin, destination)

@mcp.tool()
def fetch_tides(location: str = "Juhu Beach") -> dict:
    """Fetch live astronomical tidal levels and high-tide alert windows."""
    return get_tides(location)

@mcp.tool()
def fetch_events() -> list:
    """Fetch live scheduled public events, sports, and festivals."""
    return get_events()

@mcp.tool()
def fetch_aqi() -> dict:
    """Fetch live Air Quality Index (AQI) and dominant pollutants."""
    return get_aqi()

@mcp.tool()
def fetch_x_signals(location: str) -> dict:
    """Fetch real-time social chatter and railway delays from X/Twitter."""
    return get_x_signals(location)

@mcp.resource("mumbai://locations")
def list_locations() -> str:
    """List all supported monitored transit hubs in Mumbai."""
    return "\n".join(MUMBAI_LOCATIONS.keys())

if __name__ == "__main__":
    mcp.run()
```

---

## 18. Curated Spot Narratives & Demo Intelligence (`demo_judge_spots.py`)

To ensure the AI agent delivers accurate domain details during live demonstrations, ForeVia provides curated spot narratives:

| Location | Key Crowd Drivers & Platform Bottlenecks |
| :--- | :--- |
| **Dadar Station** | Western + Central railway interchange. Heavy footbridge movement between platforms; Virar/Churchgate and Karjat/Panvel lines cross here. Peak FOB congestion occurs 08:30–10:30 and 18:00–20:30 on weekdays. |
| **Andheri Station** | Major Western Railway stop with Metro Line 1 interchange; office and airport traffic. East–west pedestrian skywalk congestion is the primary operational bottleneck. |
| **CST / CSMT** | Historic Central Railway terminus toward Thane/Panvel. Intense platform density at the start and end of workdays; connects to Harbour and long-distance trains. |
| **Kurla Station** | Central Railway mainline + Harbour Line + LTT long-distance terminal proximity. Crowd spikes occur when Harbour line delays leave passengers stranded on connecting platforms. |
| **Ghatkopar Station** | Central Railway + Metro Line 1 interchange serving residential Eastern Mumbai. |
| **Thane Station** | Major Central Railway transit hub before Kalyan line branches. Long-distance commuter accumulation with severe evening northbound pressure. |
| **BKC** | Bandra–Kurla Complex office cluster. Weekday lunch and 18:00–20:00 road and skywalk pressure. Much quieter on weekends. |
| **Juhu Beach** | Open sand and promenade. Crowds are driven by weather and sunsets; astronomical high tide and weekend afternoons significantly reduce usable beach space. |
| **Siddhivinayak Temple** | Queue-driven pedestrian footfall; peaks during Tuesday and evening Aarti rituals. |
| **Phoenix Palladium** | High-end Lower Parel mall. Evening and weekend shopping surges; monsoon rain shifts outdoor crowds indoors into air-conditioned retail spaces. |

---

## 19. Mathematical Confidence Scoring Engine

In `backend/model/inference.py`, prediction confidence is not a static constant. It is derived through a 4-part statistical formula based on label boundary clarity, random forest tree variance, venue-type priors, and location hashes:

$$\text{Confidence} = \text{clamp}\Big(0.41, \, 0.96, \, 0.45 + 0.32 \cdot M_{\text{clarity}} + 0.20 \cdot A_{\text{trees}} + \text{Prior}_{\text{type}} + \text{Jitter}\Big)$$

Where:
- **Decision Margin Clarity ($M_{\text{clarity}}$):**
  $$d_{\text{boundary}} = \min(|S - 30|, \, |S - 55|, \, |S - 80|)$$
  $$M_{\text{clarity}} = \min\left(1.0, \, \frac{d_{\text{boundary}}}{24.0}\right)$$
- **Random Forest Tree Agreement ($A_{\text{trees}}$):**
  $$A_{\text{trees}} = 1.0 - \min\left(1.0, \, \frac{\sigma_{\text{trees}}}{18.0}\right)$$
- **Venue-Type Priors ($\text{Prior}_{\text{type}}$):**
  Railway ($+0.05$), Metro ($+0.04$), Transit Hub ($+0.06$), Beach ($-0.07$), Tourism ($-0.06$).
- **Mid-Score Penalty:** Deducts $0.07$ if $38 \le S \le 62$ (boundary transition zone).

---

## 20. The "City-Swap" Architecture Pattern (`config.yaml`)

ForeVia is designed to be **city-agnostic**. The core ML cascade engine, agent state machine, and Next.js frontend do not hardcode Mumbai. You can adapt the entire platform to **Delhi, Bangalore, London, or New York** by updating `config.yaml` without changing application code:

```yaml
# backend/config.yaml — City-Swap Template
city:
  name: "Mumbai"
  region: "Maharashtra, India"
  timezone: "Asia/Kolkata"
  default_coords:
    lat: 19.0760
    lon: 72.8777

modal_split:
  railway: 0.42
  metro: 0.22
  bus: 0.15
  auto_cab: 0.06
  other: 0.15

locations:
  - name: "Dadar Station"
    type: "railway"
    peak_hours: [8, 9, 10, 11, 14, 18, 19, 20]
  - name: "Andheri Station"
    type: "railway"
    peak_hours: [8, 9, 10, 18, 19, 20]
  - name: "BKC"
    type: "office_zone"
    peak_hours: [9, 10, 13, 18, 19, 20]
  - name: "Juhu Beach"
    type: "beach"
    peak_hours: [17, 18, 19, 20, 21]
```

---

## 21. Full Design Token System & Transit Color Palette (`style.json` & `style2.json`)

The ForeVia visual language was developed by synthesizing best practices from **m-Indicator** (Mumbai’s iconic transit tracker with 10M+ downloads) and modern cyberpunk/dark-first mobility interfaces.

### 21.1 Core Brand & Surface Tokens

| Token Category | Variable Name | Hex Code / Value | Usage & Meaning |
| :--- | :--- | :--- | :--- |
| **Brand Primary** | `--brand-primary` | `#F97316` / `#C0392B` | Mumbai Orange / Crimson. Primary CTAs, active tab rings, high-urgency accents. |
| **Brand Hover** | `--brand-hover` | `#EA580C` / `#E53935` | Interactive button hover and press states. |
| **Brand Glow** | `--brand-glow` | `rgba(249, 115, 22, 0.25)` | Backlit glassmorphism glow effect on active radar nodes. |
| **Base Surface** | `--bg-base` | `#0B0F1A` | Midnight Navy — app canvas background. |
| **Panel Surface** | `--bg-surface` | `#111827` | Deep Navy — main cards, side navigation, data tables. |
| **Elevated Surface** | `--bg-elevated` | `#1A2035` | Floating modals, flyouts, and dropdown pickers. |
| **Subtle Border** | `--border-subtle` | `#2A3352` | 1px card outlines and divider rules. |
| **Strong Border** | `--border-strong`| `#3B4A6B` | Focused inputs and selected route paths. |

### 21.2 Official Mumbai Transit Line Color Codes

When rendering map layers, route badges, and cascade graphs, use these exact hex codes:

```css
/* Transit Line Identity Tokens */
--transit-wr: #DC2626;          /* Western Railway — Crimson Red */
--transit-cr: #16A34A;          /* Central Railway — Forest Green */
--transit-hr: #2563EB;          /* Harbour Line — Cobalt Blue */
--transit-thr: #7C3AED;         /* Trans-Harbour Line — Purple */
--transit-metro-1: #06B6D4;     /* Metro Line 1 (Versova-Andheri-Ghatkopar) — Cyan */
--transit-metro-2a-7: #EAB308;  /* Metro Line 2A & 7 (Dahisar-Andheri) — Yellow */
--transit-metro-3: #059669;     /* Metro Line 3 (Aqua Line Underground) — Emerald Aqua */
--transit-best: #EA580C;        /* BEST Bus Network — Mumbai Bus Orange */
```

### 21.3 Dynamic Crowd Severity Scale

| Tier | Density Range | Hex Code | Background Tint | Meaning |
| :--- | :--- | :--- | :--- | :--- |
| **Low** | `0% – 39%` | `#22C55E` | `rgba(34, 197, 94, 0.12)` | Normal flow. Seats available, no platform crush. |
| **Moderate** | `40% – 59%` | `#FDE047` | `rgba(253, 224, 71, 0.12)` | Steady boarding. Footboard crowding beginning. |
| **High** | `60% – 79%` | `#F97316` | `rgba(249, 115, 22, 0.14)` | Heavy rush hour. Boarding delays, stairwell congestion. |
| **Critical** | `80% – 100%` | `#EF4444` | `rgba(239, 68, 68, 0.18)` | Stampede risk / Super-dense crush load (>14 pax/sqm). |

---

## 22. Multilingual Commuter Accessibility Widget (`GoogleTranslate.tsx`)

In Mumbai, millions of daily commuters read **Marathi** (the official state language of Maharashtra), **Hindi** (widely spoken colloquial lingua franca), **Gujarati**, or southern Indian languages. ForeVia includes an asynchronous Google Translate bridge that renders a non-intrusive floating glass pill at the bottom-left of the viewport.

### Component Implementation (`frontend/app/components/GoogleTranslate.tsx`):

```tsx
"use client";
import { useEffect } from "react";

declare global {
  interface Window {
    googleTranslateElementInit: () => void;
    google: any;
  }
}

export default function GoogleTranslate() {
  useEffect(() => {
    if (!document.getElementById("google-translate-script")) {
      window.googleTranslateElementInit = () => {
        new window.google.translate.TranslateElement(
          { 
            pageLanguage: "en", 
            includedLanguages: "en,hi,mr,gu,ta,te,kn,ml,pa,bn,ur",
            layout: window.google.translate.TranslateElement.InlineLayout.SIMPLE 
          },
          "google_translate_element"
        );
      };

      const script = document.createElement("script");
      script.id = "google-translate-script";
      script.src = "//translate.google.com/translate_a/element.js?cb=googleTranslateElementInit";
      script.async = true;
      document.body.appendChild(script);
    }
  }, []);

  return (
    <div
      id="google_translate_element"
      style={{
        position: "fixed",
        bottom: "20px",
        left: "20px",
        zIndex: 9999,
        background: "rgba(0,0,0,0.75)",
        backdropFilter: "blur(12px)",
        padding: "8px 12px",
        borderRadius: "8px",
        border: "1px solid rgba(255,255,255,0.12)",
        boxShadow: "0 8px 32px rgba(0,0,0,0.6)",
      }}
    />
  );
}
```

---

## 23. Interactive Data Visualization Component (`CrowdDensityGraph.tsx`)

This high-performance client component uses CSS transitions and intersection observers to render an animated horizontal bar chart with real-time hover tooltips and dynamic color classification.

### Component Implementation (`frontend/app/components/CrowdDensityGraph.tsx`):

```tsx
"use client";

import { useState, useEffect, useRef } from "react";

interface LocationDensity {
  name: string;
  density: number; // 0-100 crowd score
  type: string;    // railway, metro, bus, etc.
  predicted?: boolean;
}

interface CrowdDensityGraphProps {
  title?: string;
  subtitle?: string;
  locations?: LocationDensity[];
  maxBars?: number;
}

const DEFAULT_LOCATIONS: LocationDensity[] = [
  { name: "Dadar Station", density: 87, type: "railway", predicted: true },
  { name: "Andheri Station", density: 72, type: "railway", predicted: true },
  { name: "Thane Station", density: 81, type: "railway", predicted: true },
  { name: "CST / CSMT", density: 65, type: "railway", predicted: true },
  { name: "Borivali Station", density: 58, type: "railway", predicted: true },
  { name: "Kurla Station", density: 45, type: "railway", predicted: true },
  { name: "BKC", density: 42, type: "office_zone", predicted: true },
  { name: "Ghatkopar Metro", density: 38, type: "metro", predicted: true },
];

function getDensityColor(density: number): string {
  if (density >= 80) return "#EF4444";
  if (density >= 60) return "#F97316";
  if (density >= 40) return "#FDE047";
  return "#22C55E";
}

function getDensityLabel(density: number): string {
  if (density >= 80) return "CRITICAL";
  if (density >= 60) return "HIGH";
  if (density >= 40) return "MODERATE";
  return "LOW";
}

export default function CrowdDensityGraph({
  title = "Crowd Density by Transit Node",
  subtitle = "Real-time multi-modal surge telemetry",
  locations = DEFAULT_LOCATIONS,
  maxBars = 8,
}: CrowdDensityGraphProps) {
  const [animated, setAnimated] = useState(false);
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  const displayLocations = [...locations]
    .sort((a, b) => b.density - a.density)
    .slice(0, maxBars);

  useEffect(() => {
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setTimeout(() => setAnimated(true), 100);
          observer.disconnect();
        }
      },
      { threshold: 0.2 }
    );
    if (containerRef.current) observer.observe(containerRef.current);
    return () => observer.disconnect();
  }, []);

  const maxDensity = Math.max(...displayLocations.map((l) => l.density), 100);

  return (
    <div
      ref={containerRef}
      style={{
        background: "#111827",
        border: "1px solid #1F2937",
        borderRadius: "12px",
        padding: "24px",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 20 }}>
        <div>
          <h3 style={{ fontSize: 18, fontWeight: 700, color: "#FFF", margin: 0 }}>{title}</h3>
          <p style={{ fontSize: 13, color: "#9CA3AF", margin: "4px 0 0 0" }}>{subtitle}</p>
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        {displayLocations.map((loc, idx) => {
          const color = getDensityColor(loc.density);
          const barWidth = animated ? `${(loc.density / maxDensity) * 100}%` : "0%";

          return (
            <div
              key={loc.name}
              style={{ display: "flex", alignItems: "center", gap: 14 }}
              onMouseEnter={() => setHoveredIndex(idx)}
              onMouseLeave={() => setHoveredIndex(null)}
            >
              <div style={{ width: 140, fontSize: 13, fontWeight: 600, color: "#E5E7EB" }}>
                {loc.name}
              </div>

              <div style={{ flex: 1, position: "relative" }}>
                <div style={{ height: 26, background: "#1F2937", borderRadius: 4, overflow: "hidden" }}>
                  <div
                    style={{
                      height: "100%",
                      width: barWidth,
                      background: color,
                      transition: `width 0.8s cubic-bezier(0, 0, 0.2, 1) ${idx * 60}ms`,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "flex-end",
                      paddingRight: 8,
                    }}
                  >
                    <span style={{ fontSize: 11, fontWeight: 700, color: loc.density > 50 ? "#000" : "#FFF" }}>
                      {loc.density}%
                    </span>
                  </div>
                </div>
              </div>

              <div style={{ width: 75, textAlign: "right", fontSize: 11, fontWeight: 700, color }}>
                {getDensityLabel(loc.density)}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
```

---

## 24. Real-time Telemetry & SQLite ORM Models (`backend/database/models.py`)

ForeVia uses a dual persistence architecture. The primary operational database is PostgreSQL on Supabase, while low-latency local telemetry and crowd reports are asynchronously logged via SQLAlchemy to `crowdsense_telemetry.db` to build an expanding proprietary fine-tuning dataset:

```python
# backend/database/models.py
import os
import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crowdsense_telemetry.db")
engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class PredictionLog(Base):
    """Logs every LangGraph inference call to record predicted vs actual ambient features."""
    __tablename__ = "prediction_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    location = Column(String, index=True)
    target_hour = Column(Integer)
    prediction = Column(String)
    raw_score = Column(Float)
    confidence = Column(Float)
    traffic_ratio = Column(Float, nullable=True)
    active_incidents = Column(Integer, nullable=True)
    weather_cond = Column(String, nullable=True)
    event_count = Column(Integer, nullable=True)

class LiveReport(Base):
    """Commuter field reports (e.g., 'Stampede Risk', 'Train Halted', 'Empty Platform')."""
    __tablename__ = "live_reports"
    
    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)
    location = Column(String, index=True)
    report_type = Column(String)
    lat = Column(Float, nullable=True)
    lng = Column(Float, nullable=True)

Base.metadata.create_all(bind=engine)

def log_prediction(state: dict):
    """Saves the LangGraph inference snapshot to build the continuous learning set."""
    db = SessionLocal()
    try:
        log = PredictionLog(
            location=state.get("location"),
            target_hour=state.get("hour"),
            prediction=state.get("prediction"),
            raw_score=state.get("raw_score"),
            confidence=state.get("confidence"),
            traffic_ratio=float(state.get("traffic", {}).get("congestion_ratio", 1.0)) if state.get("traffic") else None,
            active_incidents=state.get("tomtom", {}).get("incidents", {}).get("count", 0) if state.get("tomtom") else 0,
            weather_cond=state.get("weather", {}).get("condition", "Unknown") if state.get("weather") else None,
            event_count=len(state.get("events", [])) if state.get("events") else 0
        )
        db.add(log)
        db.commit()
    except Exception as e:
        print(f"[Telemetry] Logging error: {e}")
    finally:
        db.close()

def add_live_report(location: str, report_type: str, lat: float = None, lng: float = None) -> bool:
    db = SessionLocal()
    try:
        report = LiveReport(location=location, report_type=report_type, lat=lat, lng=lng)
        db.add(report)
        db.commit()
        return True
    except Exception as e:
        print(f"[LiveReport] Insert error: {e}")
        return False
    finally:
        db.close()

def get_recent_live_reports(location: str, max_age_minutes: int = 60) -> list:
    db = SessionLocal()
    try:
        cutoff = datetime.datetime.utcnow() - datetime.timedelta(minutes=max_age_minutes)
        reports = db.query(LiveReport).filter(
            LiveReport.location.ilike(f"%{location}%"),
            LiveReport.timestamp >= cutoff
        ).order_by(LiveReport.timestamp.desc()).all()
        return [{"report_type": r.report_type, "timestamp": r.timestamp.isoformat()} for r in reports]
    except Exception as e:
        print(f"[LiveReport] Query error: {e}")
        return []
    finally:
        db.close()
```

---

## 25. OpenStreetMap Geocoding & Dynamic Classification Engine (`geocode_tool.py`)

When users submit arbitrary locations (e.g., "Navi Mumbai SEZ", "Bandra Kurla Complex G Block", "Kalyan West Phadke Road"), ForeVia does not fail. It invokes the zero-key **OpenStreetMap Nominatim API** and categorizes the location into the internal ML schema (`railway`, `beach`, `market`, `religious`, `office`, `residential`):

```python
# backend/tools/geocode_tool.py
import requests

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
HEADERS = {"User-Agent": "ForeVia-UrbanAI/1.0 (forevia.app; contact@forevia.app)"}

OSM_TO_AREA_TYPE = {
    "railway": "railway", "station": "railway", "train": "railway", "metro": "railway",
    "bus": "railway", "transport": "railway", "beach": "beach", "coast": "beach",
    "market": "market", "mall": "market", "shop": "market", "retail": "market",
    "bazar": "market", "temple": "religious", "church": "religious", "mosque": "religious",
    "dargah": "religious", "office": "office", "commercial": "office", "bank": "office",
    "residential": "residential"
}

def classify_area_type(name: str, osm_type: str = "", osm_class: str = "") -> str:
    combined = f"{name} {osm_type} {osm_class}".lower()
    for keyword, area in OSM_TO_AREA_TYPE.items():
        if keyword in combined:
            return area
    return "residential"

def geocode_location(location_name: str, city_hint: str = "Mumbai") -> dict:
    """Resolves arbitrary place name strings to GIS coordinates and area classification."""
    try:
        resp = requests.get(
            NOMINATIM_URL,
            params={"q": f"{location_name}, {city_hint}", "format": "json", "limit": 1, "countrycodes": "in"},
            headers=HEADERS,
            timeout=4
        )
        if resp.ok and resp.json():
            r = resp.json()[0]
            lat = float(r["lat"])
            lon = float(r["lon"])
            # Coastal threshold: Mumbai Arabian Sea coastline roughly lon < 72.86
            is_coastal = lon < 72.86 and lat < 19.15
            area_type = classify_area_type(location_name, r.get("type", ""), r.get("class", ""))
            return {
                "lat": lat,
                "lon": lon,
                "display_name": r.get("display_name", location_name),
                "area_type": area_type,
                "is_coastal": is_coastal,
                "resolved": True
            }
    except Exception as e:
        print(f"[Geocode] Fallback triggered: {e}")

    # Fallback to Mumbai geographical centroid
    return {
        "lat": 19.0760,
        "lon": 72.8777,
        "display_name": location_name,
        "area_type": "residential",
        "is_coastal": False,
        "resolved": False
    }
```

---

## 26. Async ASGI Load-Testing & Stress Benchmarking (`load_test.py`)

To ensure sub-50ms inference and resilience during peak crowd queries, use this native async ASGI load test script. It verifies concurrency without spinning up external network sockets:

```python
# backend/load_test.py
import asyncio
import time
from httpx import AsyncClient, ASGITransport
from main import app

async def test_endpoint_concurrently(url: str, method: str = "GET", json_body: dict = None, num_calls: int = 10):
    print(f"\n[LOAD TEST] {method} {url} — {num_calls} Concurrent Requests")
    transport = ASGITransport(app=app)
    
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        async def make_request(i: int):
            t0 = time.time()
            if method == "GET":
                res = await ac.get(url)
            else:
                res = await ac.post(url, json=json_body)
            dt = time.time() - t0
            print(f"  Req #{i+1:02d} | Status: {res.status_code} | Latency: {dt*1000:.1f}ms")
            return dt

        tasks = [make_request(i) for i in range(num_calls)]
        latencies = await asyncio.gather(*tasks)
        
        avg_ms = (sum(latencies) / len(latencies)) * 1000
        max_ms = max(latencies) * 1000
        print(f"  --> Average: {avg_ms:.1f}ms | Worst: {max_ms:.1f}ms")

async def run_suite():
    await test_endpoint_concurrently("/health", num_calls=15)
    await test_endpoint_concurrently("/compare?hour=9", num_calls=10)
    await test_endpoint_concurrently("/best-time?location=Dadar%20Station&day_type=weekday", num_calls=10)
    await test_endpoint_concurrently("/heatmap?location=Andheri%20West", num_calls=5)
    await test_endpoint_concurrently(
        "/query", 
        method="POST", 
        json_body={"query": "Is Dadar station crowded right now?"}, 
        num_calls=5
    )

if __name__ == "__main__":
    asyncio.run(run_suite())
```

---

## 27. Production Deployment Specifications & Auth Route Handlers

### 27.1 Infrastructure as Code (`render.yaml`)

Deploy the Python FastAPI backend to Render with one click:

```yaml
# render.yaml
services:
  - type: web
    name: forevia-backend
    env: python
    rootDir: apps/api
    buildCommand: pip install -r requirements.txt
    startCommand: uvicorn main:app --host 0.0.0.0 --port $PORT --workers 2
    envVars:
      - key: SUPABASE_URL
        sync: false
      - key: SUPABASE_KEY
        sync: false
      - key: OPENROUTER_API_KEY
        sync: false
      - key: WORLD_TIDES_API_KEY
        sync: false
      - key: OPENWEATHER_API_KEY
        sync: false
      - key: AIRVISUAL_API_KEY
        sync: false
      - key: PREDICT_HQ_API_KEY
        sync: false
      - key: TOMTOM_API_KEY
        sync: false
      - key: X_BEARER_TOKEN
        sync: false
      - key: PYTHON_VERSION
        value: 3.11.0
```

### 27.2 Next.js Vercel Configuration (`frontend/vercel.json`)

```json
{
  "buildCommand": "npm run build",
  "framework": "nextjs",
  "regions": ["bom1"]
}
```
*(Setting region to `bom1` ensures Mumbai AWS/Vercel edge datacenter placement for lowest latency).*

### 27.3 Resilient Next.js Authentication Route Handlers

When building from scratch, use these resilient route handlers that support seamless development without requiring active Supabase cloud credentials on day one:

#### `apps/web/app/api/auth/login/route.ts`:
```ts
import { NextResponse } from "next/server";
import { supabase } from "@/lib/supabaseClient";
import { supabaseAdmin } from "@/lib/supabaseServer";
import { devLogin, isSupabaseAuthConfigured } from "@/lib/authBackend";

export async function POST(req: Request) {
  try {
    const { email, password } = await req.json();
    if (!email || !password) {
      return NextResponse.json({ error: "Missing email or password" }, { status: 400 });
    }

    if (!isSupabaseAuthConfigured()) {
      const out = devLogin(email, password);
      if ("error" in out) {
        return NextResponse.json({ error: out.error }, { status: 401 });
      }
      return NextResponse.json({ success: true, user: out.user });
    }

    const client = supabaseAdmin ?? supabase;
    const { data, error } = await client
      .from("users")
      .select("*")
      .eq("email", email)
      .eq("password", password)
      .single();

    if (error || !data) {
      return NextResponse.json({ error: "Invalid email or password" }, { status: 401 });
    }

    return NextResponse.json({ success: true, user: data });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Internal Server Error";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
```

#### `apps/web/app/api/auth/signup/route.ts`:
```ts
import { NextResponse } from "next/server";
import { supabase } from "@/lib/supabaseClient";
import { supabaseAdmin } from "@/lib/supabaseServer";
import { devSignup, isSupabaseAuthConfigured } from "@/lib/authBackend";

export async function POST(req: Request) {
  try {
    const { email, password, full_name } = await req.json();
    if (!email || !password) {
      return NextResponse.json({ error: "Missing required registration fields" }, { status: 400 });
    }

    if (!isSupabaseAuthConfigured()) {
      const out = devSignup(email, password, full_name);
      if ("error" in out) {
        return NextResponse.json({ error: out.error }, { status: 409 });
      }
      return NextResponse.json({ success: true, user: out.user });
    }

    const client = supabaseAdmin ?? supabase;
    const { data, error } = await client
      .from("users")
      .insert([{ email, password, full_name }])
      .select()
      .single();

    if (error) {
      return NextResponse.json({ error: error.message }, { status: 400 });
    }

    return NextResponse.json({ success: true, user: data });
  } catch (err: unknown) {
    const message = err instanceof Error ? err.message : "Internal Server Error";
    return NextResponse.json({ error: message }, { status: 500 });
  }
}
```
