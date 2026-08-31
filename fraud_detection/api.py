"""Authenticated FastAPI service for synchronous payment scoring."""
from __future__ import annotations

from collections import OrderedDict
from contextlib import asynccontextmanager
import hashlib
import json
import os
from pathlib import Path
import secrets
import threading
import time
import uuid
from typing import Any, Literal

from fastapi import (BackgroundTasks, Depends, FastAPI, Header, HTTPException,
                     Request, WebSocket, WebSocketDisconnect)
from pydantic import ValidationError
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.run_registry import RUNS_DIR, get_official_run, promote_run

from fraud_detection.feature_context import parse_artifact
from fraud_detection.monitoring import AsyncAuditLogger, ServingMonitor
from fraud_detection.behavioral_state import BehavioralStateError


class TransactionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    txn_id: str = Field(min_length=1)
    amount: float = Field(ge=0)
    payment_rail: str
    channel: str
    auth_method: str
    currency: str = "USD"
    receiver_mcc: str = "MISSING"
    timestamp: str
    sender_id: str = Field(min_length=1)
    sender_account: str = Field(min_length=1)
    receiver_id: str = Field(min_length=1)
    sender_device_fingerprint: str | None = None
    sender_ip: str | None = None
    vendor_change_age_hours: float = Field(default=8760.0, ge=0)
    vendor_change_verified: float = Field(default=1.0, ge=0, le=1)
    payroll_beneficiary_match: float = Field(default=1.0, ge=0, le=1)
    beneficiary_age_days: float = Field(default=365.0, ge=0)
    beneficiary_new_senders_24h: float = Field(default=0.0, ge=0)
    merchant_age_days: float = Field(default=730.0, ge=0)
    merchant_dispute_rate_90d: float = Field(default=0.005, ge=0, le=1)
    consortium_declines_10m: float = Field(default=0.0, ge=0)
    invoice_account_match: float = Field(default=1.0, ge=0, le=1)
    message_impersonation_score: float = Field(default=0.0, ge=0, le=1)
    receiver_chargeback_rate_90d: float = Field(default=0.005, ge=0, le=1)
    network_intelligence_risk: float = Field(default=0.02, ge=0, le=1)
    identity_verification_risk: float = Field(default=0.02, ge=0, le=1)
    workflow_change_risk: float = Field(default=0.02, ge=0, le=1)
    genai_artifact: dict[str, Any] | str | None = None
    defer_deep_inspection: bool = True


class AnalystFeedback(BaseModel):
    decision_id: str
    analyst_label: Literal["LEGITIMATE", "FRAUD"]


class RollbackRequest(BaseModel):
    run_id: str


class DecisionRegistry:
    def __init__(self, limit: int = 100_000):
        self.limit = limit
        self.lock = threading.Lock()
        self.values: OrderedDict[str, str] = OrderedDict()

    def put(self, decision_id: str, action: str) -> None:
        with self.lock:
            self.values[decision_id] = action
            self.values.move_to_end(decision_id)
            while len(self.values) > self.limit:
                self.values.popitem(last=False)

    def get(self, decision_id: str) -> str | None:
        with self.lock:
            return self.values.get(decision_id)


def _require_secret(provided: str | None, environment_name: str) -> None:
    expected = os.environ.get(environment_name)
    if not expected:
        raise HTTPException(status_code=503, detail=f"{environment_name} is not configured")
    if not provided or not secrets.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="invalid API credential")


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    _require_secret(x_api_key, "FRAUD_API_KEY")


async def require_admin_key(x_admin_key: str | None = Header(default=None)) -> None:
    _require_secret(x_admin_key, "FRAUD_ADMIN_KEY")


@asynccontextmanager
async def lifespan(app: FastAPI):
    run = get_official_run(verify_hashes=True)
    if run is None:
        raise RuntimeError("No complete, hash-verified official fraud model run")
    os.environ["FRAUD_MODEL_DIR"] = str(run / "models")
    from fraud_detection.inference import FraudDetector
    app.state.detector = FraudDetector(model_version=run.name)
    app.state.monitor = ServingMonitor()
    app.state.decisions = DecisionRegistry()
    audit_path = Path(os.environ.get(
        "FRAUD_AUDIT_LOG", str(RUNS_DIR / "audit" / "service_decisions.jsonl")
    ))
    app.state.audit = AsyncAuditLogger(audit_path)
    # Warm every model before the service is declared ready.
    app.state.detector.score_transaction({
        "txn_id": "service-warmup", "sender_id": "service-warmup",
        "sender_account": "service-warmup", "receiver_id": "service-warmup",
        "amount": 1.0, "payment_rail": "CARD_CNP", "channel": "ONLINE",
        "auth_method": "MFA", "currency": "USD", "receiver_mcc": "5411",
        "timestamp": "2026-01-01T00:00:00", "genai_artifact": {},
    }, update_behavioral_state=False)
    yield
    app.state.audit.close()


app = FastAPI(
    title="AI Defense Lab Payment Scoring API", version="1.0.0",
    docs_url=None, redoc_url=None, lifespan=lifespan,
)


def _input_hash(transaction: dict) -> str:
    payload = json.dumps(transaction, sort_keys=True, default=str, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


async def _deep_inspection(app_state, transaction: dict, decision_id: str) -> None:
    started = time.perf_counter_ns()
    result = app_state.detector.score_transaction(
        transaction, include_deep=True, update_behavioral_state=False
    )
    latency_ms = (time.perf_counter_ns() - started) / 1_000_000
    app_state.audit.write({
        "event": "DEEP_INSPECTION_RESULT", "decision_id": decision_id,
        "model_version": result["model_version"], "action": result["action"],
        "ensemble_score": result["ensemble_score"], "latency_ms": latency_ms,
        "decision_reasons": result["decision_reasons"],
    })


@app.get("/health")
async def health(request: Request) -> dict:
    detector = getattr(request.app.state, "detector", None)
    return {
        "status": "ready" if detector else "starting",
        "model_version": getattr(detector, "model_version", None),
    }


@app.post("/v1/score", dependencies=[Depends(require_api_key)])
async def score(transaction: TransactionRequest, background: BackgroundTasks, request: Request) -> dict:
    payload = transaction.model_dump(exclude={"defer_deep_inspection"})
    artifact = parse_artifact(payload.get("genai_artifact"))
    modality = str(artifact.get("modality", ""))
    defer_deep = transaction.defer_deep_inspection and modality in {
        "document", "email", "sms", "voice_transcript", "prompt_injection",
        "investment_chat", "chat",
    }
    started = time.perf_counter_ns()
    # CPU-bound inference stays inside one worker; deploy multiple Uvicorn workers
    # for parallelism so each worker owns and warms its model objects once.
    try:
        result = request.app.state.detector.score_transaction(
            payload, include_deep=not defer_deep
        )
    except BehavioralStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if defer_deep:
        result["action"] = "REVIEW"
        result["is_fraud_predicted"] = 1
        result["deep_inspection_status"] = "PENDING"
    else:
        result["deep_inspection_status"] = "NOT_REQUIRED"
    latency_ms = (time.perf_counter_ns() - started) / 1_000_000
    decision_id = str(uuid.uuid4())
    result.update({"decision_id": decision_id, "latency_ms": latency_ms})
    request.app.state.monitor.observe(latency_ms, result["ensemble_score"], result["action"])
    request.app.state.decisions.put(decision_id, result["action"])
    request.app.state.audit.write({
        "event": "PAYMENT_DECISION", "decision_id": decision_id,
        "model_version": result["model_version"], "input_sha256": _input_hash(payload),
        "action": result["action"], "ensemble_score": result["ensemble_score"],
        "latency_ms": latency_ms, "decision_reasons": result["decision_reasons"],
        "deep_inspection_status": result["deep_inspection_status"],
    })
    if defer_deep:
        background.add_task(_deep_inspection, request.app.state, payload, decision_id)
    return result


@app.get("/v1/metrics", dependencies=[Depends(require_api_key)])
async def metrics(request: Request) -> dict:
    return request.app.state.monitor.snapshot()


@app.post("/v1/feedback", dependencies=[Depends(require_api_key)])
async def feedback(value: AnalystFeedback, request: Request) -> dict:
    action = request.app.state.decisions.get(value.decision_id)
    if action is None:
        raise HTTPException(status_code=404, detail="decision_id is unknown or expired")
    request.app.state.monitor.record_feedback(action, value.analyst_label)
    request.app.state.audit.write({
        "event": "ANALYST_FEEDBACK", "decision_id": value.decision_id,
        "predicted_action": action, "analyst_label": value.analyst_label,
    })
    return {"recorded": True}


@app.post("/v1/admin/rollback", dependencies=[Depends(require_admin_key)])
async def rollback(value: RollbackRequest) -> dict:
    run = promote_run(value.run_id)
    return {
        "promoted_run": run.name,
        "restart_required": True,
        "detail": "Promotion is atomic; restart workers to load the rollback model once at startup.",
    }


@app.websocket("/v1/stream")
async def stream(websocket: WebSocket) -> None:
    """Authenticated streaming integration with immediate and deep-review events."""
    try:
        _require_secret(websocket.headers.get("x-api-key"), "FRAUD_API_KEY")
    except HTTPException:
        await websocket.close(code=4401, reason="invalid API credential")
        return
    await websocket.accept()
    try:
        while True:
            raw = await websocket.receive_json()
            try:
                transaction = TransactionRequest.model_validate(raw)
            except ValidationError as exc:
                await websocket.send_json({"event": "VALIDATION_ERROR", "errors": exc.errors()})
                continue
            payload = transaction.model_dump(exclude={"defer_deep_inspection"})
            artifact = parse_artifact(payload.get("genai_artifact"))
            needs_deep = str(artifact.get("modality", "")) in {
                "document", "email", "sms", "voice_transcript", "prompt_injection",
                "investment_chat", "chat",
            }
            started = time.perf_counter_ns()
            try:
                result = websocket.app.state.detector.score_transaction(
                    payload, include_deep=not needs_deep
                )
            except BehavioralStateError as exc:
                await websocket.send_json({"event": "STATE_CONFLICT", "detail": str(exc)})
                continue
            if needs_deep:
                result.update({"action": "REVIEW", "is_fraud_predicted": 1,
                               "deep_inspection_status": "PENDING"})
            else:
                result["deep_inspection_status"] = "NOT_REQUIRED"
            latency_ms = (time.perf_counter_ns() - started) / 1_000_000
            decision_id = str(uuid.uuid4())
            result.update({"event": "PAYMENT_DECISION", "decision_id": decision_id,
                           "latency_ms": latency_ms})
            websocket.app.state.monitor.observe(
                latency_ms, result["ensemble_score"], result["action"]
            )
            websocket.app.state.decisions.put(decision_id, result["action"])
            websocket.app.state.audit.write({
                "event": "PAYMENT_DECISION", "decision_id": decision_id,
                "model_version": result["model_version"], "input_sha256": _input_hash(payload),
                "action": result["action"], "ensemble_score": result["ensemble_score"],
                "latency_ms": latency_ms, "decision_reasons": result["decision_reasons"],
                "transport": "websocket",
            })
            await websocket.send_json(result)
            if needs_deep:
                deep_result = websocket.app.state.detector.score_transaction(
                    payload, include_deep=True, update_behavioral_state=False
                )
                await websocket.send_json({
                    "event": "DEEP_INSPECTION_RESULT", "decision_id": decision_id,
                    **deep_result, "deep_inspection_status": "COMPLETE",
                })
    except WebSocketDisconnect:
        return
