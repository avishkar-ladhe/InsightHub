<div align="center">

# 🧹 InsightHub

**AI-powered data preparation, cleaning, and ML recommendation platform**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.133-009688?style=flat-square&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-14-000000?style=flat-square&logo=next.js&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-5-3178C6?style=flat-square&logo=typescript&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-cloud-3ECF8E?style=flat-square&logo=supabase&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)

</div>

---

## What This Is

InsightHub is a full-stack web platform that takes raw, messy datasets and runs them through an automated intelligence pipeline:

1. **Ingest** — CSV, Excel, JSON, semi-structured, or bulk unstructured (ZIP)
2. **Profile** — shape, missing values, dtype detection, distribution stats
3. **Clean** — smart imputation, Indian identifier validation (Aadhaar/PAN/Phone), outlier detection
4. **Recommend** — suggests the optimal preprocessing strategy per column (imputation method, encoding type, scaling)
5. **Transform** — applies chosen pipeline with per-column granular control
6. **AutoML** — recommends and runs a trial RandomForest (classification or regression) with accuracy, F1, RMSE, R²
7. **Report** — downloadable processed CSV + optional HTML profiling report

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | FastAPI (Python 3.11) · Uvicorn · Pydantic |
| **ML / Data** | scikit-learn · Pandas · NumPy · SciPy · Isolation Forest · MICE (IterativeImputer) |
| **Validation** | Aadhaar (Verhoeff checksum) · PAN · Indian phone · Email · Pincode |
| **Frontend** | Next.js 14 (App Router) · TypeScript · TailwindCSS · shadcn/ui · Recharts |
| **Cloud DB** | Supabase (PostgreSQL) |
| **Reporting** | fpdf2 · Plotly · ydata-profiling (optional) |

---

## Core Features

### Data Ingestion
- ✅ **Structured** — CSV, Excel (.xlsx), JSON
- ✅ **Semi-structured** — JSON with nested fields
- ✅ **Unstructured** — bulk ZIP archives (OCR via pytesseract + OpenCV)

### Preprocessing Engine
- ✅ **Smart imputation** — median, mean, KNN, MICE (IterativeImputer), regression, Random Forest
- ✅ **Outlier handling** — Z-score, IQR, Winsorize, Isolation Forest (multivariate)
- ✅ **Encoding** — binary, one-hot, ordinal, frequency
- ✅ **Scaling** — StandardScaler, MinMaxScaler, RobustScaler (auto-selected by skew/range)
- ✅ **Per-column control** — different strategy per column, not just global settings
- ✅ **Feature selection** — variance threshold-based column pruning
- ✅ **PCA** — optional dimensionality reduction

### Indian Data Validation
- ✅ Aadhaar (Verhoeff checksum algorithm)
- ✅ PAN card format (regex + structural validation)
- ✅ Indian phone numbers (6-9 prefix + 10 digits)
- ✅ Email, PIN code, State/City format
- ✅ Age–DOB cross-validation
- ✅ Gender–Title consistency check

### Analysis & AutoML
- ✅ Shapiro-Wilk normality test, skew, kurtosis per column
- ✅ Histogram distributions + IQR outlier detection
- ✅ AutoML endpoint — RandomForest classifier or regressor, feature importances
- ✅ HTML profiling report (ydata-profiling)

---

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+

### Backend

```bash
cd InsightHub-main/backend

# Copy environment config
cp .env.example .env
# Edit .env with your Supabase credentials

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Run the API
uvicorn main:app --reload --port 8000
```

API docs: `http://localhost:8000/docs`

### Frontend

```bash
cd InsightHub-main/frontend
npm install
npm run dev
```

App: `http://localhost:3000`

---

## API Endpoints

| Method | Route | Description |
|---|---|---|
| `GET` | `/` | Health check |
| `POST` | `/analyze/structured` | Profile + recommend preprocessing for a file |
| `POST` | `/structured/custom` | Run full pipeline with custom per-column settings |
| `POST` | `/ingest` | Ingest structured / semi / unstructured data |
| `POST` | `/api/upload` | Upload dataset to in-memory store |
| `GET` | `/api/columns` | Get column metadata for uploaded dataset |
| `GET` | `/api/query` | Filter dataset with operators (==, !=, >, <, >=, <=) |
| `GET` | `/api/distributions` | Histograms + percentiles + outliers per column |
| `GET` | `/api/stats` | Statistical tests (normality, skew, kurtosis) |
| `POST` | `/api/automl` | AutoML trial (RandomForest classification or regression) |
| `GET` | `/api/preprocessed-datasets` | List all saved processed files |
| `GET` | `/api/reports1` | List downloadable report files |
| `GET` | `/api/report` | Download a report file |

Full interactive docs available at `/docs` when the server is running.

---

## Project Structure

```
InsightHub-main/
├── backend/
│   ├── main.py                          # FastAPI app, all route definitions
│   ├── requirements.txt
│   ├── .env.example
│   │
│   ├── ingestion/
│   │   ├── structured_ingest.py         # Structured data pipeline entry point
│   │   ├── semistructured_ingest.py     # JSON nested field handling
│   │   └── unstructured_ingest.py       # ZIP + OCR bulk ingestion
│   │
│   ├── analysis/
│   │   └── structured_analysis.py       # Recommendation engine (imputation/encoding/scaling)
│   │
│   ├── preprocessing/
│   │   └── structured_validation.py     # Full ML preprocessing library (2000+ lines)
│   │                                    # imputation · outlier · encoding · scaling · validation
│   ├── structured/
│   │   ├── preprocessing_engine.py      # Orchestrates the full pipeline
│   │   ├── metadata_builder.py          # Builds transformation logs
│   │   ├── pipeline.py                  # Pipeline coordinator
│   │   └── file_handler.py              # File I/O utilities
│   │
│   └── utils/
│       └── supabase_client.py           # Supabase connection
│
└── frontend/
    ├── app/                             # Next.js App Router pages
    ├── components/                      # shadcn/ui + custom components
    ├── hooks/                           # Custom React hooks
    └── lib/                             # API clients, utilities
```

---

## Author

**Avishkar Ladhe** — Computer Engineering, VIIT Pune  
[LinkedIn](https://linkedin.com/in/avishkar-ladhe) · [GitHub](https://github.com/avishkar-ladhe) · [Email](mailto:avishkarladhe0@gmail.com)

Open to remote SDE and AI/ML roles.
