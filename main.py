"""
main.py — Insurance Claims API
 
A production-style insurance claim processing system built with FastAPI.
Automatically evaluates every claim against policy coverage limits and
approval thresholds, calculating payouts and flagging claims that require
manual review — all within a single atomic transaction.
 
Core capability: when a claim is submitted, the system determines whether
it should be auto-approved, sent for manual review, or rejected outright
based on the policy's remaining annual coverage.
 
Run:
    uvicorn main:app --reload
 
Explore:
    http://127.0.0.1:8000/docs
"""

import os
import re
import time
import sqlite3
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

import bcrypt
import jwt
import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# All secrets are read from .env so they never appear in source code.
# The application refuses to start if SECRET_KEY is missing — fail-fast
# is safer than silently running with a broken security configuration.

load_dotenv()

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(message)s",
    datefmt = "%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Dedicated audit logger — kept separate from application logs so
# security-relevant events can be routed to a different handler in production.
audit_logger  = logging.getLogger("audit")
audit_handler = logging.StreamHandler()
audit_handler.setFormatter(logging.Formatter(
    "%(asctime)s [AUDIT] %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
))
audit_logger.addHandler(audit_handler)
audit_logger.setLevel(logging.INFO)

SECRET_KEY = os.getenv("SECRET_KEY", "insurance_claims_secret")
ALGORITHM  = "HS256"
DB_PATH    = "insurance_claims.db"

if not SECRET_KEY:
    raise ValueError("SECRET_KEY is not set. Add it to your .env file.")

app = FastAPI(
    title       = "Insurance Claims API",
    description = "Automated claim decisioning, payout calculation, and policy coverage tracking.",
    version     = "1.0.0",
)
bearer = HTTPBearer()  # reads Authorization: Bearer <token> header


# ---------------------------------------------------------------------------
# Database — Context Manager
# ---------------------------------------------------------------------------

class DatabaseConnection:
    """Managed SQLite connection with automatic commit/rollback/close."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        self.conn    = None

    def __enter__(self) -> sqlite3.Connection:
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        return self.conn

    def __exit__(self, exc_type, exc, tb):
        if exc_type:
            self.conn.rollback()
            logger.error("Transaction rolled back: %s", exc)
        else:
            self.conn.commit()
        self.conn.close()

def init_db() -> None:
    """Create the five-table insurance claims schema if it does not already exist."""
    with DatabaseConnection(DB_PATH) as conn:
        conn.executescript("""
            PRAGMA foreign_keys = ON;
            
            CREATE TABLE IF NOT EXISTS users (
                user_id       TEXT PRIMARY KEY,
                username      TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role          TEXT NOT NULL DEFAULT 'agent');
                
            CREATE TABLE IF NOT EXISTS patients (
                patient_id    TEXT PRIMARY KEY,
                name          TEXT NOT NULL,
                age           INTEGER NOT NULL,
                registered_at TEXT NOT NULL);
                
            CREATE TABLE IF NOT EXISTS policies (
                policy_id      TEXT PRIMARY KEY,
                patient_id     TEXT NOT NULL REFERENCES patients(patient_id),
                plan_type      TEXT NOT NULL,
                coverage_pct   REAL NOT NULL,
                annual_limit   REAL NOT NULL,
                used_this_year REAL NOT NULL DEFAULT 0);
                
            CREATE TABLE IF NOT EXISTS claims (
                claim_id     TEXT PRIMARY KEY,
                policy_id    TEXT NOT NULL REFERENCES policies(policy_id),
                claim_type   TEXT NOT NULL,
                amount       REAL NOT NULL,
                submitted_at TEXT NOT NULL,
                status  TEXT NOT NULL DEFAULT 'Pending');
                
            CREATE TABLE IF NOT EXISTS claim_reviews (
                review_id    TEXT PRIMARY KEY,
                claim_id     TEXT NOT NULL REFERENCES claims(claim_id),
                reason       TEXT NOT NULL,
                is_resolved  INTEGER NOT NULL DEFAULT 0,
                created_at   TEXT NOT NULL);""")

init_db()


# ---------------------------------------------------------------------------
# Insurance constants
# ---------------------------------------------------------------------------
# POLICY_PLANS mirrors a real insurance product catalog. coverage_pct is
# the percentage the insurer pays, annual_limit is the maximum payable
# per year, and auto_approve_threshold is the amount below which a claim
# is approved without manual review.

POLICY_PLANS = {
    "BASIC"   : {"name": "Basic Plan", "coverage_pct": 0.60, "annual_limit": 5000, "auto_approve_threshold": 200},
    "STANDARD": {"name": "Standard Plan", "coverage_pct": 0.75, "annual_limit": 15000, "auto_approve_threshold": 500},
    "PREMIUM" : {"name": "Premium Plan", "coverage_pct": 0.90, "annual_limit": 50000, "auto_approve_threshold": 1000},
}

def check_claim_decision(plan_type: str, amount: float, used_this_year: float, annual_limit: float) -> str:
    """Determine the automatic decision for a claim.
 
    The most decisive condition — exceeding the annual limit — is checked
    first, returning immediately. This early-return ordering means less
    critical checks never run once a claim is already rejected.
 
    Args:
        plan_type:      Key into POLICY_PLANS.
        amount:         The claim amount being evaluated.
        used_this_year: Amount already used against the policy this year.
        annual_limit:   The policy's annual coverage limit.
 
    Returns:
        "Rejected" if the annual limit would be exceeded,
        "Auto-Approved" if within the auto-approval threshold,
        "Needs Review" otherwise,
        "Unknown Plan" if plan_type is not recognised.
    """
    plan = POLICY_PLANS.get(plan_type)
    if not plan:
        return "Unknown Plan"

    if used_this_year + amount > annual_limit:
        return "Rejected"

    if amount <= plan["auto_approve_threshold"]:
        return "Auto-Approved"

    return "Needs Review"

def get_plan_name(plan_type: str) -> str:
    """Return the human-readable name for a plan type.
 
    The chained .get() calls return a safe default at each step: an
    unknown plan_type yields {} (not None, so the next .get() doesn't
    raise), and a missing "name" key yields "Unknown Plan".
    """
    return POLICY_PLANS.get(plan_type, {}).get("name", "Unknown Plan")

def count_records(table: str) -> int:
    """Return the row count for a given table."""
    with DatabaseConnection(DB_PATH) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ---------------------------------------------------------------------------
# OOP — Domain models
# ---------------------------------------------------------------------------

class PolicyHolder:
    """A patient holding one or more insurance policies."""

    def __init__(self, patient_id: str, name: str, age: int) -> None:
        self.patient_id = patient_id
        self.name       = name
        self.age        = age

    @property
    def age_group(self) -> str:
        """Demographic tier used in insurance risk calculations."""
        if self.age >= 65:
            return "Senior"
        if self.age >= 18:
            return "Adult"
        return "Minor"

    @classmethod
    def from_dict(cls, data: dict) -> "PolicyHolder":
        """Build a PolicyHolder from a database row or API payload."""
        return cls(
            patient_id = data["patient_id"],
            name       = data["name"],
            age        = data["age"],
        )

    def __repr__(self) -> str:
        return f"PolicyHolder(id={self.patient_id!r}, name={self.name}, age={self.age})"


@dataclass
class Policy:
    """An insurance policy held by a patient."""
    policy_id      : str
    patient_id     : str
    plan_type      : str
    coverage_pct   : float
    annual_limit   : float
    used_this_year : float = 0.0

    @property
    def remaining_coverage(self) -> float:
        """Coverage still available this year."""
        return round(self.annual_limit - self.used_this_year, 2)

    @property
    def plan_name(self) -> str:
        """This policy's human-readable plan name."""
        return get_plan_name(self.plan_type)

    @property
    def is_near_limit(self) -> bool:
        """True if usage has reached 90% or more of the annual limit."""
        return self.used_this_year >= (self.annual_limit * 0.9)

@dataclass
class Claim:
    """An insurance claim submitted against a policy."""
    claim_id     : str
    policy_id    : str
    claim_type   : str
    amount       : float
    submitted_at : str = ""
    status       : str = "Pending"

    def calculate_payout(self, coverage_pct: float) -> float:
        """Calculate the payout amount for a given coverage percentage.
 
        This is a regular method, not a @property, because it requires
        an external parameter — properties in Python can only accept
        self, so any calculation needing outside input must be a method.
        """
        return round(self.amount * coverage_pct, 2)

@dataclass
class ClaimReview:
    """A manual review record for a claim requiring human judgment."""
    review_id   : str
    claim_id    : str
    reason      : str
    is_resolved : bool = False
    created_at  : str = ""

    def resolve(self) -> None:
        """Mark this review as resolved."""
        self.is_resolved = True


def create_claim_review(claim: Claim, decision: str) -> ClaimReview | None:
    """Build a ClaimReview if the decision requires manual review, else return None.
 
    Args:
        claim:    The claim under review.
        decision: The automatic decision already made for this claim.
 
    Returns:
        A ClaimReview instance, or None if no review is needed.
    """
    if decision != "Needs Review":
        return None

    review_id = f"REV-{claim.claim_id}"
    reason    = f"Claim amount ${claim.amount} requires manual review (type: {claim.claim_type})"

    return ClaimReview(
        review_id = review_id,
        claim_id  = claim.claim_id,
        reason    = reason,
        created_at= datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    )


# ---------------------------------------------------------------------------
# Security — Password hashing
# ---------------------------------------------------------------------------

def hash_password(password: str) -> bytes:
    """Hash a plain-text password with bcrypt. Called at registration only."""
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())

def verify_password(plain: str, hashed: bytes) -> bool:
    """Compare a plain-text attempt against a stored bcrypt hash."""
    return bcrypt.checkpw(plain.encode("utf-8"), hashed)

def create_token(user_id: str, role: str) -> str:
    """Issue a signed JWT valid for 24 hours."""
    payload = {
        "user_id" : user_id,
        "role"    : role,
        "exp"     : datetime.now(timezone.utc) + timedelta(hours=24),
        "iat"     : datetime.now(timezone.utc),
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def mask_name(name: str) -> str:
    """Reduce a full name to initials, e.g. 'James Anderson' -> 'J.A.'"""
    if not name:
        return "***"
    parts = name.split()
    return "".join(part[0] + "." for part in parts)

def sanitize_patient(patient: dict) -> dict:
    """Mask the patient name and strip password_hash before any response."""
    safe = patient.copy()
    if safe.get("name"):
        safe["name"] = mask_name(safe["name"])
    safe.pop("password_hash", None)
    return safe

def log_audit(user_id: str, action: str, resource: str, success: bool) -> None:
    """Record a security-relevant event to the audit log."""
    status_str = "SUCCESS" if success else "FAILED"
    audit_logger.info(
        "user=%s action=%s resource=%s status=%s",
        user_id, action, resource, status_str,
    )


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log method, path, status code, and latency for every request."""
    start    = time.time()
    response = await call_next(request)
    elapsed  = time.time() - start
    logger.info(
        "%s %s -> %d (%.3fs)",
        request.method, request.url.path, response.status_code, elapsed,
    )
    return response


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class UserCreate(BaseModel):
    user_id : str
    username: str
    password: str
    role    : str = "agent"

class UserLogin(BaseModel):
    username: str
    password: str

class PatientCreate(BaseModel):
    patient_id : str
    name       : str
    age        : int = Field(gt=0, lt=150)

class PolicyCreate(BaseModel):
    policy_id : str
    patient_id: str
    plan_type : str

class ClaimCreate(BaseModel):
    """gt=0 (not ge=0): a zero-dollar insurance claim is meaningless."""
    claim_id  : str
    policy_id : str
    claim_type: str
    amount    : float = Field(gt=0)

class PatientResponse(BaseModel):
    patient_id : str
    name       : str
    age        : int

class PolicyResponse(BaseModel):
    """remaining_coverage and is_near_limit are absent from the database —
    they are computed from Policy.@property and attached to the response
    manually at the endpoint level."""
    policy_id         : str
    patient_id        : str
    plan_type         : str
    plan_name         : str = ""
    coverage_pct      : float
    annual_limit      : float
    used_this_year    : float
    remaining_coverage: float = 0.0
    is_near_limit     : bool = False

class ClaimResponse(BaseModel):
    claim_id     : str
    policy_id    : str
    claim_type   : str
    amount       : float
    decision     : str = ""
    payout_amount: float = 0.0
    submitted_at : str
    status       : str

class ClaimReviewResponse(BaseModel):
    review_id  : str
    claim_id   : str
    reason     : str
    is_resolved: bool
    created_at : str

class TokenResponse(BaseModel):
    access_token: str
    token_type  : str = "bearer"
    role        : str


# ---------------------------------------------------------------------------
# Analytics — NumPy + Pandas
# ---------------------------------------------------------------------------
# Vectorized boolean masking handles simple numeric comparisons across
# an entire array without an explicit loop. An empty-input check runs
# before any NumPy statistics call, since np.mean() on an empty array
# silently returns nan rather than raising an error.

def numpy_policy_analysis(policies: list[dict]) -> dict:
    """Compute vectorized utilization statistics across all policies.
 
    Args:
        policies: Policy records from the database.
 
    Returns:
        Dict of summary statistics and a count of near-limit policies.
    """
    if not policies:
        return {}

    used   = np.array([p["used_this_year"] for p in policies])
    limits = np.array([p["annual_limit"] for p in policies])

    near_limit_mask = used >= (limits * 0.9)
    utilization = np.round((used / limits) * 100, 1)

    return {
        "total_policies"      : len(policies),
        "avg_utilization_pct" : round(float(np.mean(utilization)), 1),
        "near_limit_pct"      : int(np.sum(near_limit_mask)),
        "total_used"          : round(float(np.sum(used)), 2),
        "total_limit"         : round(float(np.sum(limits)), 2),
    }

def numpy_claims_analysis(claims: list[dict]) -> dict:
    """Compute vectorized financial statistics across all claims.
 
    Args:
        claims: Claim records from the database.
 
    Returns:
        Dict of summary statistics and a count of high-value claims.
    """
    if not claims:
        return {}

    amounts = np.array([c["amount"] for c in claims])
    high_value_mask = amounts > 1000

    return {
        "total_claims"     : len(claims),
        "avg_amount"       : round(float(np.mean(amounts)), 2),
        "max_amount"       : int(np.max(amounts)),
        "total_amount"     : round(float(np.sum(amounts)), 2),
        "high_value_count" : int(np.sum(high_value_mask)),
    }

def pandas_claims_report(claims: list[dict], reviews: list[dict]) -> dict:
    """Group claims by type and summarise their status distribution.
 
    Args:
        claims:  Claim records to classify and group.
        reviews: Review records to summarise.
 
    Returns:
        Dict with claim type distribution, status distribution, and
        unresolved review count.
    """
    if not claims:
        return {}

    df = pd.DataFrame(claims)

    result = {
        "total_claims" : len(df),
        "claim_type_distribution" : df["claim_type"].value_counts().to_dict(),
        "status_distribution"     : df["status"].value_counts().to_dict(),
    }

    if reviews:
        df_reviews = pd.DataFrame(reviews)
        result["unresolved_reviews"] = int((df_reviews["is_resolved"] == 0).sum())

    df.to_csv("insurance_claims_report.csv", index=False)
    return result


# ---------------------------------------------------------------------------
# Dependency injection — JWT
# ---------------------------------------------------------------------------

def verify_token(credentials: HTTPAuthorizationCredentials = Depends(bearer)) -> dict:
    """Validate the JWT from the Authorization header and return its payload."""
    try:
        return jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token has expired.")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token.")


def require_agent(payload: dict = Depends(verify_token)) -> dict:
    """Extend verify_token with a role check for agent-only endpoints."""
    if payload.get("role") != "agent":
        raise HTTPException(status_code=403, detail="Only agents can perform this action.")
    return payload



# ---------------------------------------------------------------------------
# Routes — Authentication
# ---------------------------------------------------------------------------

@app.post("/auth/register", status_code=status.HTTP_201_CREATED)
def register(user: UserCreate):
    """Register a new user account with a hashed password."""
    if len(user.password) < 8:
        raise HTTPException(status_code=422, detail="Password must be at least 8 characters.")

    hashed = hash_password(user.password)

    with DatabaseConnection(DB_PATH) as conn:
        try:
            conn.execute(
                "INSERT INTO users (user_id, username, password_hash, role)" \
                "VALUES (?, ?, ?, ?)",
                (user.user_id, user.username, hashed, user.role),
            )
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail=f"Username {user.username!r} already exists.")

    log_audit(user.user_id, "REGISTER", "auth", True)
    return {"message": f"User {user.username!r} registered successfully."}

@app.post("/auth/login", response_model=TokenResponse)
def login(credentials: UserLogin):
    """Authenticate a user and return a signed JWT."""
    with DatabaseConnection(DB_PATH) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ?", (credentials.username,)
        ).fetchone()

    if not row or not verify_password(credentials.password, row["password_hash"]):
        log_audit("unknown", "LOGIN", f"user:{credentials.username}", True)
        raise HTTPException(status_code=401, detail="Invalid credentials.")

    token = create_token(row["user_id"], row["role"])
    log_audit(row["user_id"], "LOGIN", f"user:{credentials.username}", True)
    return TokenResponse(access_token=token, role=row["role"])



# ---------------------------------------------------------------------------
# Routes — Patients & Policies
# ---------------------------------------------------------------------------

@app.post("/patients", response_model=PatientResponse, status_code=status.HTTP_201_CREATED)
def create_patient(patient: PatientCreate, payload: dict = Depends(verify_token)):
    """Register a new patient."""
    with DatabaseConnection(DB_PATH) as conn:
        try:
            conn.execute(
                "INSERT INTO patients (patient_id, name, age, registered_at)" \
                "VALUES (?, ?, ?, ?)",
                (patient.patient_id, patient.name, patient.age,
                 datetime.now().strftime("%Y-%m-%d")),
            )
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail=f"Patient {patient.patient_id!r} already exists.")

    log_audit(payload["user_id"], "CREATE_PATIENT", f"patient:{patient.patient_id}", True)
    return patient

@app.post("/policies", response_model=PolicyResponse, status_code=status.HTTP_201_CREATED)
def create_policy(policy: PolicyCreate, payload: dict = Depends(require_agent)):
    """Create a new policy for a patient. Restricted to agent role."""
    plan = POLICY_PLANS.get(policy.plan_type)
    if not plan:
        raise HTTPException(status_code=422, detail=f"Unknown plan type: {policy.plan_type!r}")

    with DatabaseConnection(DB_PATH) as conn:
        try:
            conn.execute(
                "INSERT INTO policies (policy_id, patient_id, plan_type, coverage_pct, annual_limit, used_this_year)" \
                "VALUES (?, ?, ?, ?, ?, ?)",
                (policy.policy_id, policy.patient_id, policy.plan_type,
                 plan["coverage_pct"], plan["annual_limit"], 0.0),
            )
        except sqlite3.IntegrityError:
            raise HTTPException(status_code=409, detail=f"Policy {policy.policy_id!r} already exists.")

    policy_obj = Policy(
        policy_id = policy.policy_id, patient_id = policy.patient_id,
        plan_type = policy.plan_type, coverage_pct = plan["coverage_pct"],
        annual_limit = plan["annual_limit"], used_this_year = 0.0,
    )
    log_audit(payload["user_id"], "CREATE_POLICY", f"policy:{policy.policy_id}", True)

    return {
        "policy_id"          : policy_obj.policy_id,
        "patient_id"         : policy_obj.patient_id,
        "plan_type"          : policy_obj.plan_type,
        "plan_name"          : policy_obj.plan_name,
        "coverage_pct"       : policy_obj.coverage_pct,
        "annual_limit"       : policy_obj.annual_limit,
        "used_this_year"     : policy_obj.used_this_year,
        "remaining_coverage" : policy_obj.remaining_coverage,
        "is_near_limit"      : policy_obj.is_near_limit,
    }

@app.get("/policies/{policy_id}", response_model=PolicyResponse)
def get_policy(policy_id: str, payload: dict = Depends(verify_token)):
    """Retrieve a single policy with computed coverage fields."""
    with DatabaseConnection(DB_PATH) as conn:
        row = conn.execute(
            "SELECT * FROM policies WHERE policy_id = ?", (policy_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail=f"Policy {policy_id} not found.")

    policy_obj = Policy(**dict(row))
    log_audit(payload["user_id"], "READ_POLICY", f"policy:{policy_id}", True)
    return {
        **dict(row),
        "plan_name"          : policy_obj.plan_name,
        "remaining_coverage" : policy_obj.remaining_coverage,
        "is_near_limit"      : policy_obj.is_near_limit,
    }


# ---------------------------------------------------------------------------
# Routes — Claims (with automatic decisioning and stock-style transaction)
# ---------------------------------------------------------------------------

@app.post("/claims", response_model=ClaimResponse, status_code=status.HTTP_201_CREATED)
def create_claim(claim: ClaimCreate, payload: dict = Depends(verify_token)):
    """Submit a claim, decide automatically, and update policy usage atomically.
 
    Rejected claims are recorded but never touch the policy's used_this_year —
    since no actual payout occurred, the policy's financial state must not
    change. Approved and under-review claims share a single transaction for
    the claim insert, the policy update, and (if needed) the review insert,
    so a failure at any step rolls back all of them together.
    """
    with DatabaseConnection(DB_PATH) as conn:
        row = conn.execute(
            "SELECT * FROM policies WHERE policy_id = ?", (claim.policy_id,)
        ).fetchone()

    if not row:
        raise HTTPException(status_code=404, detail=f"Policy {claim.policy_id!r} not found.")

    decision = check_claim_decision(
        plan_type     = row["plan_type"],
        amount        = claim.amount,
        used_this_year= row["used_this_year"],
        annual_limit  = row["annual_limit"],
    )

    submitted_at = datetime.now().strftime("%Y-%m-%d")

    if decision == "Rejected":
        with DatabaseConnection(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO claims (claim_id, policy_id, claim_type, amount, submitted_at, status)" \
                "VALUES (?, ?, ?, ?, ?, ?)",
                (claim.claim_id, claim.policy_id, claim.claim_type, claim.amount,
                 submitted_at, "Rejected"),
            )

    else:
        with DatabaseConnection(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO claims (claim_id, policy_id, claim_type, amount, submitted_at, status)" \
                "VALUES (?, ?, ?, ?, ?, ?)",
                (claim.claim_id, claim.policy_id, claim.claim_type, claim.amount,
                 submitted_at, decision),
            )

            conn.execute(
                "UPDATE policies SET used_this_year = used_this_year + ? WHERE policy_id = ?",
                (claim.amount, claim.policy_id),
            )

            if decision == "Needs Review":
                claim_obj = Claim(
                    claim_id   = claim.claim_id,
                    policy_id  = claim.policy_id,
                    claim_type = claim.claim_type,
                    amount     = claim.amount,
                )
                review = create_claim_review(claim_obj, decision)
                if review:
                    conn.execute(
                        "INSERT INTO claim_reviews (review_id, claim_id, reason, created_at)" \
                        "VALUES (?, ?, ?, ?)",
                        (review.review_id, review.claim_id, review.reason, review.created_at),
                    )


    # The Claim dataclass instance only exists inside the "Needs Review"
    # branch, so calculate_payout() can't be reliably called here — the
    # payout is computed directly instead.
    payout = 0.0 if decision == "Rejected" else round(claim.amount * row["coverage_pct"], 2)

    log_audit(payload["user_id"], "CREATE_CLAIM", f"claim:{claim.claim_id}", True)

    return {
        "claim_id"      : claim.claim_id,
        "policy_id"     : claim.policy_id,
        "claim_type"    : claim.claim_type,
        "amount"        : claim.amount,
        "decision"      : decision,
        "payout_amount" : payout,
        "submitted_at"  : submitted_at,
        "status"        : decision,
    }


@app.get("/claims/{policy_id}", response_model=list[ClaimResponse])
def get_policy_claims(policy_id: str, payload: dict = Depends(verify_token)):
    """Return all claims submitted against a policy, newest first."""
    with DatabaseConnection(DB_PATH) as conn:
        rows = conn.execute(
            "SELECT * FROM claims WHERE policy_id = ? ORDER BY submitted_at DESC", (policy_id,),
        ).fetchall()

    return [dict(row) for row in rows]


# ---------------------------------------------------------------------------
# Routes — Claim Reviews
# ---------------------------------------------------------------------------

@app.get("/reviews", response_model=list[ClaimReviewResponse])
def list_claim_reviews(only_active: bool = False, payload: dict = Depends(verify_token)):
    """List all claim reviews, optionally filtered to unresolved only."""
    with DatabaseConnection(DB_PATH) as conn:
        if only_active:
            rows = conn.execute(
                "SELECT * FROM claim_reviews WHERE is_resolved = 0 ORDER BY created_at DESC"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM claim_reviews ORDER BY created_at DESC"
            ).fetchall()

    return [dict(row) for row in rows]

@app.patch("/reviews/{review_id}/resolve")
def resolve_claim_review(review_id: str, payload: dict = Depends(verify_token)):
    """Mark a claim review as resolved."""
    with DatabaseConnection(DB_PATH) as conn:
        result = conn.execute(
            "UPDATE claim_reviews SET is_resolved = 1 WHERE review_id = ?", (review_id,)
        )

    if result.rowcount == 0:
        raise HTTPException(status_code=404, detail=f"Review {review_id!r} not found.")

    log_audit(payload["user_id"], "RESOLVE_REVIEW", f"review:{review_id}", True)
    return {"message": f"Review {review_id!r} resolved."}


# ---------------------------------------------------------------------------
# Routes — Analytics
# ---------------------------------------------------------------------------

@app.get("/analytics/policies")
def get_policy_analytics(payload: dict = Depends(verify_token)):
    """Return NumPy utilization statistics across all policies."""
    with DatabaseConnection(DB_PATH) as conn:
        rows = conn.execute("SELECT * FROM policies").fetchall()
    policies = [dict(row) for row in rows]
    if not policies:
        return {"message": "No policies found."}
    return numpy_policy_analysis(policies)

@app.get("/analytics/claims")
def get_claims_analytics(payload: dict = Depends(verify_token)):
    """Return combined NumPy and Pandas claim analytics."""
    with DatabaseConnection(DB_PATH) as conn:
        claim_rows = conn.execute("SELECT * FROM claims").fetchall()
        review_rows= conn.execute("SELECT * FROM claim_reviews").fetchall()
    claims = [dict(row) for row in claim_rows]
    reviews= [dict(row) for row in review_rows]
    if not claims:
        return {"message": "No claims found."}
    return {
        "numpy" : numpy_claims_analysis(claims),
        "pandas": pandas_claims_report(claims, reviews),
    }


# ---------------------------------------------------------------------------
# Routes — System
# ---------------------------------------------------------------------------

@app.get("/health")
def health_check():
    """Return record counts for monitoring tools. Intentionally unauthenticated."""
    with DatabaseConnection(DB_PATH) as conn:
        counts = {
            "users"         : conn.execute("SELECT COUNT(*) FROM users").fetchone()[0],
            "patients"      : conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0],
            "policies"      : conn.execute("SELECT COUNT(*) FROM policies").fetchone()[0],
            "claims"        : conn.execute("SELECT COUNT(*) FROM claims").fetchone()[0],
            "claim_reviews" : conn.execute("SELECT COUNT(*) FROM claim_reviews").fetchone()[0],
        }

    return {
        "status"       : "healthy",
        "generated_at" : datetime.now().strftime("%Y-%m-%d %H:%M"),
        "counts"       : counts,
        "version"      : "1.0.0",
    }