# Insurance Claims API

> A production-style automated insurance claim decisioning system built with FastAPI.
> Evaluates every claim against policy coverage limits and approval thresholds - calculating payouts and flagging claims for manual review, all within a single atomic transaction.

---

## Overview

This API simulates the backend of an insurance claims processing system. When a claim is submitted, the system:

1. Looks up the associated policy's remaining annual coverage
2. **Automatically decides**: Auto-Approved, Needs Review, or Rejected
3. Updates the policy's used coverage - but only for claims that actually result in a payout
4. Creates a manual review record when a claim falls into a gray area

The core design principle: **a rejected claim never affects the policy's financial state.** Since no payout occurs, `used_this_year` is left untouched - the database always reflects what actually happened financially, never what was merely attempted.

---

## Claim Decisioning Architecture

```
POST /claims
       |
       v
Look up policy (used_this_year, annual_limit, coverage_pct)
       |
       v
check_claim_decision() - early return on the most critical condition first
       |
       +--> Exceeds annual limit?          --> Rejected
       +--> Within auto-approve threshold? --> Auto-Approved
       +--> Otherwise                      --> Needs Review
       |
       v
   Rejected?
       |                                    |
      YES                                   NO
       |                                    |
       v                                    v
  INSERT claim only               Single transaction:
  (policy untouched -               INSERT claim
   Financial State                  UPDATE policy.used_this_year
   Consistency)                     INSERT review (if Needs Review)
       |                                    |
       v                                    v
              Commit or Rollback together
```

---

## Policy Plans

| Plan | Coverage | Annual Limit | Auto-Approve Threshold |
|------|----------|---------------|--------------------------|
| BASIC | 60% | $5,000 | $200 |
| STANDARD | 75% | $15,000 | $500 |
| PREMIUM | 90% | $50,000 | $1,000 |

A claim below the auto-approve threshold is approved immediately. A claim above it - but still within the annual limit - goes to manual review. Any claim that would push usage past the annual limit is rejected outright.

---

## API Reference

### Authentication

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | /auth/register | - | Create a new user account |
| POST | /auth/login | - | Authenticate and receive a JWT |

### Patients & Policies

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | /patients | Bearer | Register a new patient |
| POST | /policies | Agent | Create a new policy |
| GET | /policies/{id} | Bearer | Retrieve a policy with computed coverage fields |

### Claims

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | /claims | Bearer | Submit a claim - auto-decides, updates policy, may create review |
| GET | /claims/{policy_id} | Bearer | All claims for a policy |

### Reviews & Analytics

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| GET | /reviews | Bearer | List claim reviews, optional only_active filter |
| PATCH | /reviews/{id}/resolve | Bearer | Mark a review as resolved |
| GET | /analytics/policies | Bearer | NumPy utilization statistics |
| GET | /analytics/claims | Bearer | Combined NumPy + Pandas claim analytics |
| GET | /health | - | Record counts for monitoring tools |

---

## Request / Response Examples

**Submit a claim that gets auto-approved**
```json
POST /claims
{
  "claim_id": "CLM010",
  "policy_id": "POL001",
  "claim_type": "Dental",
  "amount": 150
}

// Response
{
  "claim_id": "CLM010",
  "decision": "Auto-Approved",
  "payout_amount": 112.50,
  "status": "Auto-Approved"
}
```

**Submit a claim that exceeds the annual limit**
```json
POST /claims
{
  "claim_id": "CLM011",
  "policy_id": "POL001",
  "claim_type": "Medical",
  "amount": 5000
}

// Response
{
  "claim_id": "CLM011",
  "decision": "Rejected",
  "payout_amount": 0.0,
  "status": "Rejected"
}
// Note: the policy's used_this_year is unchanged - no payout occurred.
```

---

## Design Decisions

**Financial state consistency.** `used_this_year` only updates when a claim actually results in coverage being used. A rejected claim represents zero financial impact, so the policy record is never touched - preventing the database from ever showing usage that didn't really happen.

**Shared connection for atomic writes.** For approved and under-review claims, the claim INSERT, the policy UPDATE, and the optional review INSERT all execute against the same `sqlite3.Connection`. If any step fails, `DatabaseConnection.__exit__` rolls back all of them - a claim can never exist without its corresponding policy update.

**Regular method over property for payout calculation.** `Claim.calculate_payout()` takes `coverage_pct` as a parameter rather than being a `@property`, because properties in Python can only access `self` - any value that must come from outside the object requires a normal method instead.

**Early return for decision priority.** `check_claim_decision()` checks the annual-limit condition first and returns immediately if it's violated, ensuring the most financially significant rule is never skipped in favor of a lesser check.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Framework | FastAPI |
| Validation | Pydantic v2 |
| Server | Uvicorn |
| Auth | PyJWT (HS256) |
| Hashing | bcrypt |
| Database | SQLite (sqlite3) |
| Analytics | NumPy + Pandas |
| Secrets | python-dotenv |

---

## Getting Started

```bash
git clone https://github.com/volkancelebidev/insurance-claims-api.git
cd insurance-claims-api
pip install fastapi uvicorn pydantic bcrypt PyJWT python-dotenv numpy pandas
```

Create `.env` in the project root:

```env
SECRET_KEY=your-secret-key-here
```

```bash
uvicorn main:app --reload
```

| URL | Description |
|-----|-------------|
| http://127.0.0.1:8000/docs | Swagger UI |
| http://127.0.0.1:8000/health | Health check |

---

## Project Structure

```
insurance-claims-api/
|-- main.py       # Complete API - models, security, decisioning, analytics
|-- .env          # Secret keys (not committed)
`-- .gitignore
```

---

## Compliance Notes

| Regulation | Controls Applied |
|------------|-------------------|
| GDPR (EU) | Patient names masked in all responses; audit log per access |
| KVKK (Turkey) | Same controls as GDPR |
| HIPAA (US) | Audit trail for every access, bcrypt password storage |

---

## What I Learned

- Keeping a policy's financial state consistent by only updating it when a claim actually results in a payout, not merely when one is attempted
- Coordinating a three-step write (claim, policy update, optional review) inside a single atomic transaction using a shared database connection
- Recognising when a calculation needs a regular method instead of a @property, based on whether it requires parameters beyond self
- Structuring decision logic with early returns so the most financially critical rule is always evaluated first
- Attaching computed, non-persisted fields (like remaining coverage) to API responses manually at the endpoint layer
