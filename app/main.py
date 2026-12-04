from contextlib import asynccontextmanager
from html import escape
import json
import math
import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from fastapi import Depends, FastAPI, Form, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from app.auth import hash_password, verify_password
from app.database import (
    create_user,
    delete_prediction,
    delete_user,
    get_prediction,
    get_prediction_stats,
    get_user_by_id,
    get_user_by_username,
    init_database,
    list_model_logs,
    list_predictions,
    list_users,
    save_model_log,
    save_prediction,
    update_user,
)

# =========================================================
# 1. PATHS & SETTINGS
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "breast_cancer_svm.joblib"
METADATA_PATH = ARTIFACT_DIR / "metadata.json"

TEMPLATE_DIR = BASE_DIR / "app" / "templates"
TEMPLATE_PATH = TEMPLATE_DIR / "index.html"
LOGIN_TEMPLATE_PATH = TEMPLATE_DIR / "login.html"
REGISTER_TEMPLATE_PATH = TEMPLATE_DIR / "register.html"
STATIC_DIR = BASE_DIR / "app" / "static"

SECRET_KEY = os.getenv(
    "SESSION_SECRET_KEY",
    "dev-only-change-me-in-production",
)
HTTPS_ONLY = os.getenv("HTTPS_ONLY", "false").lower() == "true"


# =========================================================
# 2. LIFESPAN (STARTUP / SHUTDOWN)
# =========================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy mô hình: {MODEL_PATH}")
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy metadata: {METADATA_PATH}")

    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    init_database()

    metrics = metadata.get("metrics", {})
    save_model_log(
        model_name=metadata.get("model_name", "breast-cancer-svm-rbf"),
        model_version=str(metadata.get("model_version", "1.0.0")),
        accuracy=metrics.get("accuracy", metadata.get("accuracy")),
        precision_score=metrics.get("precision", metadata.get("precision")),
        recall_score=metrics.get("recall", metadata.get("recall")),
        f1_score=metrics.get("f1", metadata.get("f1")),
        roc_auc=metrics.get("roc_auc", metadata.get("roc_auc")),
        notes=metadata.get("warning"),
    )

    app.state.model = model
    app.state.metadata = metadata
    app.state.feature_names = list(metadata["feature_names"])
    app.state.class_mapping = {str(k): v for k, v in metadata["class_mapping"].items()}

    yield


# =========================================================
# 3. FASTAPI APP & MIDDLEWARE
# =========================================================

app = FastAPI(
    title="Breast Cancer SVM API",
    description="SVM model for Breast Cancer Wisconsin dataset",
    version="1.1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def disable_static_cache(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    max_age=60 * 60 * 24 * 7,
    same_site="lax",
    https_only=HTTPS_ONLY,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# =========================================================
# 4. SCHEMAS
# =========================================================

class PredictionRequest(BaseModel):
    features: dict[str, float] = Field(..., description="Map tên đặc trưng sang giá trị số")


class PredictionResponse(BaseModel):
    predicted_class: int
    predicted_label: str
    probability_malignant: float
    probability_benign: float
    model_version: str
    warning: str


class AdminUserUpdateRequest(BaseModel):
    role: Optional[str] = None
    is_active: Optional[bool] = None


# =========================================================
# 5. DEPENDENCIES & HELPERS
# =========================================================

def get_current_user(request: Request) -> dict:
    user_id = request.session.get("user_id")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )

    user = get_user_by_id(int(user_id))
    if user is None or not user["is_active"]:
        request.session.clear()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account is unavailable.",
        )

    return user


def get_optional_user(request: Request) -> Optional[dict]:
    user_id = request.session.get("user_id")
    if user_id is None:
        return None
    user = get_user_by_id(int(user_id))
    if user is None or not user["is_active"]:
        request.session.clear()
        return None
    return user


def require_admin(current_user: dict = Depends(get_current_user)) -> dict:
    if current_user.get("role") != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator permission required.",
        )
    return current_user


def render_html(template_path: Path, replacements: dict[str, str], status_code: int = 200) -> HTMLResponse:
    if not template_path.exists():
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Template not found: {template_path}",
        )

    html = template_path.read_text(encoding="utf-8")
    for placeholder, value in replacements.items():
        html = html.replace(placeholder, escape(str(value)))

    return HTMLResponse(content=html, status_code=status_code)


def build_vector(features: dict[str, float], expected_features: list[str]) -> np.ndarray:
    feature_set = set(expected_features)
    provided_set = set(features.keys())

    missing = [f for f in expected_features if f not in provided_set]
    extra = sorted(provided_set - feature_set)

    if missing or extra:
        detail = {}
        if missing:
            detail["missing_features"] = missing
        if extra:
            detail["unknown_features"] = extra
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=detail,
        )

    values: list[float] = []
    for feature in expected_features:
        raw_val = features[feature]
        # bool là subclass của int trong Python nên cần loại trừ
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid numeric value for feature: {feature}",
            )
        num_val = float(raw_val)
        if not math.isfinite(num_val):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Value must be finite for feature: {feature}",
            )
        values.append(num_val)

    return np.asarray(values, dtype=np.float64).reshape(1, -1)


def extract_probabilities(estimator, X: np.ndarray) -> tuple[float, float]:
    probabilities = estimator.predict_proba(X)[0]
    classes = getattr(estimator, "classes_", None)
    if classes is None and hasattr(estimator, "named_steps"):
        final_step = list(estimator.named_steps.values())[-1]
        classes = getattr(final_step, "classes_", None)

    prob_malignant = 0.0
    prob_benign = 0.0

    if classes is not None:
        for class_val, prob in zip(classes, probabilities):
            if int(class_val) == 0:
                prob_malignant = float(prob)
            elif int(class_val) == 1:
                prob_benign = float(prob)
    elif len(probabilities) >= 2:
        prob_malignant = float(probabilities[0])
        prob_benign = float(probabilities[1])

    return prob_malignant, prob_benign


# =========================================================
# 6. PAGES (AUTH & HOME)
# =========================================================

@app.get("/", response_class=HTMLResponse)
def home(request: Request, current_user: Optional[dict] = Depends(get_optional_user)):
    if current_user is None:
        return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)

    return render_html(
        TEMPLATE_PATH,
        {"{{ username }}": current_user.get("username") or "User"},
    )


@app.get("/register", response_class=HTMLResponse)
def register_page():
    return render_html(REGISTER_TEMPLATE_PATH, {"{{ error }}": ""})


@app.post("/register", response_class=HTMLResponse)
def register(
    username: str = Form(...),
    email: str = Form(...),
    password: str = Form(...),
    confirm_password: str = Form(...),
):
    username = username.strip()
    email = email.strip().lower()

    if len(username) < 3:
        return render_html(
            REGISTER_TEMPLATE_PATH,
            {"{{ error }}": "Username must contain at least 3 characters."},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    if "@" not in email or "." not in email.split("@")[-1]:
        return render_html(
            REGISTER_TEMPLATE_PATH,
            {"{{ error }}": "Please enter a valid email address."},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    if len(password) < 6:
        return render_html(
            REGISTER_TEMPLATE_PATH,
            {"{{ error }}": "Password must contain at least 6 characters."},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    if password != confirm_password:
        return render_html(
            REGISTER_TEMPLATE_PATH,
            {"{{ error }}": "Passwords do not match."},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    if get_user_by_username(username):
        return render_html(
            REGISTER_TEMPLATE_PATH,
            {"{{ error }}": "Username or email already exists."},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    password_hash = hash_password(password)
    user_id = create_user(
        username=username,
        email=email,
        password_hash=password_hash,
    )

    if user_id is None:
        return render_html(
            REGISTER_TEMPLATE_PATH,
            {"{{ error }}": "Username or email already exists."},
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    return RedirectResponse(
        url="/login?registered=1",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, current_user: Optional[dict] = Depends(get_optional_user)):
    if current_user is not None:
        return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)

    notice = (
        "Account created successfully. Please login."
        if request.query_params.get("registered") == "1"
        else ""
    )
    return render_html(LOGIN_TEMPLATE_PATH, {"{{ error }}": notice})


@app.post("/login", response_class=HTMLResponse)
def login(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
):
    username = username.strip()
    user = get_user_by_username(username)

    if not user or not verify_password(password, user["password_hash"]):
        return render_html(
            LOGIN_TEMPLATE_PATH,
            {"{{ error }}": "Invalid username or password."},
            status_code=status.HTTP_401_UNAUTHORIZED,
        )

    if not user["is_active"]:
        return render_html(
            LOGIN_TEMPLATE_PATH,
            {"{{ error }}": "This account has been disabled."},
            status_code=status.HTTP_403_FORBIDDEN,
        )

    request.session.clear()
    request.session["user_id"] = user["id"]
    request.session["username"] = user["username"]
    request.session["email"] = user["email"]
    request.session["role"] = user["role"]

    return RedirectResponse(url="/", status_code=status.HTTP_303_SEE_OTHER)


@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)


# =========================================================
# 7. SYSTEM & PREDICTION ENDPOINTS
# =========================================================

@app.get("/health")
def health(request: Request):
    metadata = request.app.state.metadata
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "model", None) is not None,
        "model_version": str(metadata.get("model_version", "1.0.0")),
    }


@app.get("/metadata")
def get_metadata(request: Request):
    return request.app.state.metadata


@app.post("/predict", response_model=PredictionResponse)
def predict(
    request: Request,
    payload: PredictionRequest,
    current_user: dict = Depends(get_current_user),
):
    model = request.app.state.model
    metadata = request.app.state.metadata
    feature_names = request.app.state.feature_names
    class_mapping = request.app.state.class_mapping

    X = build_vector(payload.features, feature_names)
    predicted_class = int(model.predict(X)[0])
    prob_malignant, prob_benign = extract_probabilities(model, X)

    predicted_label = class_mapping.get(str(predicted_class), str(predicted_class))
    model_version = str(metadata.get("model_version", "1.0.0"))
    warning = metadata.get(
        "warning",
        "Educational use only; not a medical diagnosis.",
    )

    save_prediction(
        user_id=int(current_user["id"]),
        input_data=payload.features,
        predicted_class=predicted_class,
        predicted_label=predicted_label,
        probability_malignant=prob_malignant,
        probability_benign=prob_benign,
        model_version=model_version,
    )

    return PredictionResponse(
        predicted_class=predicted_class,
        predicted_label=predicted_label,
        probability_malignant=prob_malignant,
        probability_benign=prob_benign,
        model_version=model_version,
        warning=warning,
    )


# =========================================================
# 8. USER HISTORY & STATISTICS
# =========================================================

@app.get("/api/history")
def api_prediction_history(
    limit: int = 50,
    offset: int = 0,
    current_user: dict = Depends(get_current_user),
):
    if not (1 <= limit <= 200) or offset < 0:
        raise HTTPException(
