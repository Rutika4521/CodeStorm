"""Executable mechanics for all 40 researched GenAI payment-fraud vectors."""

from __future__ import annotations

from dataclasses import dataclass, replace
import datetime
import math
import random
from fraud_sim.config import new_uuid

import numpy as np
from fraud_sim.generators.base import Transaction


@dataclass(frozen=True)
class AmountModel:
    distribution: str
    mean: float
    sigma: float
    minimum: float
    maximum: float
    rounding: float = 0.01


@dataclass(frozen=True)
class TimingModel:
    pattern: str
    min_gap_seconds: int
    max_gap_seconds: int
    preferred_hours: tuple[int, ...]


@dataclass(frozen=True)
class EntityGraph:
    topology: str
    actor_count: int
    receiver_reuse: bool


@dataclass(frozen=True)
class ArtifactSpec:
    modality: str
    technique: str


@dataclass(frozen=True)
class EvasionParameters:
    amount_jitter: float
    device_rotation: int
    ip_rotation: int
    threshold_avoidance: float | None
    identity_rotation: bool


@dataclass(frozen=True)
class VectorSpec:
    vector_id: str
    family: str
    base_agent: str
    preconditions: tuple[str, ...]
    rail: str
    channel: str
    attack_stages: tuple[str, ...]
    campaign_size: tuple[int, int]
    amount_model: AmountModel
    timing_model: TimingModel
    entity_graph: EntityGraph
    artifact: ArtifactSpec
    evasion: EvasionParameters
    expected_detection_signals: tuple[str, ...]
    auth_method: str
    status_pattern: tuple[str, ...]

    def mechanics_signature(self) -> tuple:
        """Signature excludes labels: uniqueness must come from mechanics."""
        return (
            self.rail, self.channel, self.attack_stages, self.campaign_size,
            self.amount_model, self.timing_model, self.entity_graph,
            self.artifact, self.evasion, self.auth_method, self.status_pattern,
        )


def _spec(vector_id, family, agent, preconditions, rail, channel, stages, size,
          amount, timing, graph, artifact, evasion, signals, auth="PASSWORD",
          statuses=("APPROVED",)) -> VectorSpec:
    return VectorSpec(
        vector_id, family, agent, tuple(preconditions), rail, channel,
        tuple(stages), tuple(size), AmountModel(*amount),
        TimingModel(timing[0], timing[1], timing[2], tuple(timing[3])),
        EntityGraph(*graph), ArtifactSpec(*artifact), EvasionParameters(*evasion),
        tuple(signals), auth, tuple(statuses),
    )


# Every entry explicitly defines all mechanics. Similar agent families therefore
# share reusable domain logic without sharing the same executable behaviour.
_SPECS = [
    _spec("SYNTHETIC_ID_CREATION_SCALE", "identity", "synthetic_identity",
          ["stolen PII fragments", "automated account opening"], "ACH", "API",
          ["onboarding", "seasoning", "bust_out"], [8, 14],
          ["staircase", 900, .45, 20, 9000, 1], ["slow_drip", 21600, 172800, [9, 13, 16]],
          ["fan_out", 6, False], ["document", "LLM-composed identity packet"],
          [.08, 2, 2, 9500, True], ["new-account velocity", "shared PII", "credit ramp"]),
    _spec("DEEPFAKE_LIVENESS_BYPASS", "identity", "synthetic_identity",
          ["victim selfie", "liveness model access"], "CARD_CNP", "MOBILE",
          ["biometric_probe", "liveness_bypass", "purchase"], [3, 6],
          ["uniform", 650, .20, 80, 1400, 1], ["burst", 20, 240, [1, 2, 3]],
          ["one_to_one", 2, True], ["video", "face reenactment with challenge response"],
          [.03, 1, 1, 1450, False], ["biometric retries", "new device", "night activity"], "BIOMETRIC"),
    _spec("AI_FORGED_KYC_KYB", "identity", "synthetic_identity",
          ["document templates", "shell-company registry data"], "WIRE", "API",
          ["kyb_submission", "account_approval", "drawdown"], [4, 7],
          ["lognormal", 7200, .75, 500, 30000, 10], ["business_hours", 1800, 86400, [10, 11, 14]],
          ["fan_in", 5, True], ["document", "forged incorporation and beneficial-owner bundle"],
          [.12, 0, 1, 30000, True], ["document inconsistency", "beneficiary convergence", "young entity"], "MFA"),
    _spec("VOICE_BIOMETRIC_CLONING", "social_engineering", "deepfake_ceo",
          ["executive voice sample", "call-center target"], "WIRE", "PHONE",
          ["voice_enrollment", "call_spoof", "urgent_transfer"], [3, 4],
          ["fixed", 12500, .03, 9000, 16000, 100], ["business_hours", 300, 3600, [8, 9, 16]],
          ["one_to_one", 2, True], ["audio", "neural voice clone with IVR responses"],
          [.01, 0, 2, 16500, False], ["voiceprint drift", "caller-ID mismatch", "high-value transfer"], "VOICE"),
    _spec("LLM_SPEAR_PHISHING", "social_engineering", "bec_invoice",
          ["employee OSINT", "mailbox delivery"], "ACH", "ONLINE",
          ["recon", "personalized_lure", "credential_use", "payment"], [4, 8],
          ["lognormal", 3800, .65, 250, 18000, 10], ["business_hours", 900, 14400, [9, 11, 15]],
          ["fan_out", 4, False], ["text", "contextual spear-phishing email thread"],
          [.15, 2, 2, 19000, True], ["new payee", "mail-to-payment sequence", "device change"]),
    _spec("DEEPFAKE_CEO_VIDEO_CALL", "social_engineering", "deepfake_ceo",
          ["executive video corpus", "finance-team meeting access"], "WIRE", "ONLINE",
          ["meeting_join", "authority_impersonation", "dual_transfer"], [3, 4],
          ["split", 48000, .08, 12000, 30000, 100], ["urgent", 60, 600, [14, 15, 16]],
          ["fan_out", 3, False], ["video", "real-time executive face and voice synthesis"],
          [.02, 0, 1, 30000, False], ["approval bypass", "urgent new beneficiary", "video artifacts"], "MFA"),
    _spec("AI_VISHING_SCALE", "social_engineering", "app_scam",
          ["phone list", "voice bot"], "RTP", "PHONE",
          ["dial", "trust_script", "otp_capture", "push_payment"], [6, 12],
          ["uniform", 780, .30, 100, 1800, 1], ["burst", 45, 900, [10, 12, 18]],
          ["fan_in", 10, True], ["audio", "adaptive voice-bot scam script"],
          [.18, 4, 4, 1900, True], ["many senders one beneficiary", "OTP disclosure", "call burst"], "NONE"),
    _spec("MULTI_CHANNEL_SOCIAL_ENGINEERING", "social_engineering", "app_scam",
          ["victim contact graph", "cross-channel bot orchestration"], "RTP", "MOBILE",
          ["sms_hook", "chat_grooming", "voice_escalation", "payment"], [4, 7],
          ["staircase", 520, .35, 30, 2600, 1], ["escalating", 300, 21600, [8, 13, 20]],
          ["one_to_one", 3, True], ["multimodal", "coordinated SMS chat and voice persona"],
          [.22, 2, 3, 2800, False], ["channel switching", "beneficiary novelty", "amount escalation"], "PASSWORD"),
    _spec("AI_PIG_BUTCHERING_ROMANCE", "social_engineering", "pig_butchering",
          ["dating profile", "long-lived AI persona"], "CRYPTO", "MOBILE",
          ["contact", "grooming", "small_deposit", "escalation", "liquidity_event"], [7, 13],
          ["staircase", 2100, .55, 50, 45000, 10], ["slow_drip", 86400, 604800, [19, 21, 23]],
          ["one_to_one", 2, True], ["text", "persistent romance-investment persona"],
          [.20, 1, 2, 48000, False], ["weeks-long escalation", "crypto ramp", "repeated beneficiary"], "MFA"),
    _spec("FAKE_BANK_SUPPORT_CHATBOT", "social_engineering", "account_takeover",
          ["lookalike support page", "bank FAQ corpus"], "RTP", "ONLINE",
          ["support_intercept", "credential_prompt", "account_link", "transfer"], [4, 6],
          ["threshold", 1950, .12, 800, 1999, 1], ["urgent", 30, 480, [7, 12, 22]],
          ["one_to_one", 2, True], ["chat", "brand-mimicking support chatbot"],
          [.04, 1, 2, 2000, False], ["lookalike domain", "rapid account linking", "round-threshold payment"], "NONE"),
    _spec("AI_TECH_SUPPORT_REFUND_SCAM", "social_engineering", "app_scam",
          ["remote desktop lure", "refund script"], "P2P", "PHONE",
          ["support_call", "screen_share", "fake_refund", "repayment"], [4, 6],
          ["fixed", 299, .18, 120, 650, 1], ["urgent", 120, 1800, [11, 17, 19]],
          ["fan_in", 4, True], ["audio", "AI tech-support and refund overpayment script"],
          [.10, 3, 3, 700, True], ["remote-access session", "P2P novelty", "refund-sized amount"], "PASSWORD"),
    _spec("AI_GENERATED_CHECK_FRAUD", "document", "check_fraud",
          ["check image samples", "account routing data"], "CHECK", "MOBILE",
          ["check_synthesis", "mobile_deposit", "funds_availability", "cashout"], [4, 6],
          ["lognormal", 2400, .50, 300, 9000, 1], ["clearing_delay", 86400, 259200, [8, 12, 16]],
          ["fan_out", 3, False], ["image", "diffusion-generated check with MICR line"],
          [.07, 2, 2, 9500, True], ["image texture anomaly", "new deposit device", "rapid cashout"], "BIOMETRIC"),
    _spec("AI_FORGED_INVOICE", "document", "bec_invoice",
          ["vendor invoice history", "approver identity"], "ACH", "ONLINE",
          ["invoice_forge", "mail_delivery", "approval", "settlement"], [4, 7],
          ["lognormal", 9800, .70, 1200, 50000, 10], ["business_hours", 3600, 172800, [9, 10, 14]],
          ["fan_in", 3, True], ["document", "style-matched invoice with altered bank details"],
          [.13, 0, 1, 52000, False], ["bank-detail change", "invoice-template drift", "new beneficiary"], "MFA"),
    _spec("AI_SYNTHETIC_TAX_DOCUMENT", "document", "check_fraud",
          ["tax-form template", "synthetic employer identity"], "ACH", "API",
          ["return_creation", "identity_match", "refund_claim"], [3, 5],
          ["threshold", 4900, .05, 2500, 4999, 1], ["seasonal", 43200, 604800, [6, 7, 8]],
          ["fan_in", 8, True], ["document", "synthetic W-2 and tax-return package"],
          [.02, 1, 3, 5000, True], ["refund-account reuse", "employer mismatch", "seasonal burst"], "PASSWORD"),
    _spec("FORGED_SHIPPING_PROOF", "document", "fake_merchant",
          ["tracking-page template", "dispute target"], "CARD_CNP", "ONLINE",
          ["sale", "tracking_forge", "delivery_claim", "dispute_response"], [4, 7],
          ["uniform", 180, .25, 25, 450, 1], ["clearing_delay", 21600, 172800, [10, 15, 20]],
          ["fan_in", 5, True], ["document", "fabricated carrier scan and delivery image"],
          [.17, 2, 2, 500, True], ["tracking reuse", "delivery-location conflict", "merchant concentration"], "PASSWORD",
          ["APPROVED", "APPROVED", "REVERSED"]),
    _spec("NFC_GHOST_TAP_RELAY", "card_present", "nfc_relay",
          ["relay devices", "near-field victim card"], "CARD_CP", "POS",
          ["proximity_capture", "relay_handshake", "tap", "repeat_tap"], [5, 10],
          ["uniform", 95, .35, 5, 220, 1], ["burst", 2, 45, [12, 17, 20]],
          ["fan_out", 5, False], ["telemetry", "NFC relay timing trace"],
          [.06, 1, 2, 250, False], ["impossible relay latency", "rapid POS sequence", "geo mismatch"], "NONE"),
    _spec("AI_QR_QUISHING", "card_present", "nfc_relay",
          ["legitimate QR replacement", "AI landing page"], "RTP", "MOBILE",
          ["qr_replace", "scan", "credential_capture", "payment"], [4, 7],
          ["micro", 65, .50, 1, 300, 1], ["event_cluster", 300, 7200, [8, 13, 18]],
          ["fan_in", 12, True], ["image", "brand-matched malicious QR poster"],
          [.25, 4, 4, 350, True], ["QR referrer", "many-to-one RTP", "new mobile devices"], "NONE"),
    _spec("AI_CARD_TESTING_BINS", "card_not_present", "card_testing",
          ["generated card candidates", "merchant checkout endpoint"], "CARD_CNP", "API",
          ["bin_enumeration", "micro_authorization", "validation", "monetization"], [12, 24],
          ["micro", 2.5, .65, .10, 12, .01], ["burst", 1, 20, [0, 2, 4]],
          ["fan_out", 15, False], ["code", "LLM-adapted checkout automation"],
          [.35, 1, 6, 15, True], ["tiny authorization burst", "BIN similarity", "IP rotation"], "NONE",
          ["DECLINED", "DECLINED", "APPROVED"]),
    _spec("AI_FAKE_MERCHANT_STOREFRONT", "card_not_present", "fake_merchant",
          ["generated storefront", "acquiring account"], "CARD_CNP", "ONLINE",
          ["store_launch", "traffic_generation", "sales", "payout"], [8, 16],
          ["lognormal", 72, .85, 3, 900, 1], ["retail_curve", 600, 86400, [11, 14, 19, 21]],
          ["fan_in", 20, True], ["web", "generated catalog reviews and merchant support"],
          [.30, 5, 5, 950, True], ["young merchant", "synthetic reviews", "payout concentration"], "PASSWORD"),
    _spec("AI_AUTONOMOUS_SHOPPER", "card_not_present", "card_testing",
          ["shopping agent", "stolen payment credential"], "CARD_CNP", "API",
          ["catalog_search", "cart_optimization", "checkout", "resale"], [5, 11],
          ["pareto", 420, 1.8, 20, 3500, 1], ["humanized", 120, 5400, [9, 12, 18, 22]],
          ["fan_out", 9, False], ["agent_trace", "autonomous product-selection and checkout plan"],
          [.28, 3, 3, 3600, True], ["machine-speed browsing", "cross-merchant card reuse", "resale goods"], "MFA"),
    _spec("AI_FRIENDLY_FRAUD_CHARGEBACK", "card_not_present", "friendly_fraud",
          ["legitimate purchase", "generated dispute narrative"], "CARD_CNP", "ONLINE",
          ["purchase", "delivery", "chargeback", "representment"], [4, 5],
          ["lognormal", 310, .55, 35, 1800, 1], ["chargeback_delay", 604800, 2592000, [9, 14, 18]],
          ["one_to_one", 2, True], ["text", "LLM-generated plausible dispute affidavit"],
          [.11, 0, 0, 1900, False], ["post-delivery dispute", "repeat claimant", "narrative similarity"], "MFA",
          ["APPROVED", "APPROVED", "REVERSED"]),
    _spec("AI_APP_SCAM", "rtp", "app_scam",
          ["persuasive AI persona", "victim bank account"], "RTP", "MOBILE",
          ["contact", "persuasion", "payee_add", "authorized_push"], [4, 6],
          ["lognormal", 1450, .80, 80, 12000, 1], ["urgent", 60, 3600, [8, 12, 19]],
          ["fan_in", 4, True], ["chat", "adaptive authorized-push-payment script"],
          [.19, 2, 3, 13000, True], ["new payee", "customer-authorized anomaly", "beneficiary convergence"], "MFA"),
    _spec("AI_MULE_LAYERING", "rtp", "mule_network",
          ["mule accounts", "incoming fraud proceeds"], "RTP", "API",
          ["funding", "layer_one", "layer_two", "cashout"], [8, 15],
          ["split", 18000, .18, 300, 6000, 10], ["burst", 15, 600, [1, 5, 23]],
          ["chain", 8, False], ["graph", "AI-optimized laundering route"],
          [.32, 5, 5, 6500, True], ["rapid pass-through", "multi-hop graph", "balance depletion"], "NONE"),
    _spec("CONFIRMATION_OF_PAYEE_DEFEAT", "rtp", "synthetic_identity",
          ["name-matching rules", "lookalike beneficiary"], "RTP", "MOBILE",
          ["name_probe", "alias_tuning", "payee_confirmation", "transfer"], [4, 6],
          ["threshold", 990, .07, 400, 999, 1], ["probe_then_pay", 30, 1800, [7, 13, 18]],
          ["one_to_one", 4, True], ["text", "LLM-generated beneficiary-name variants"],
          [.05, 1, 4, 1000, True], ["name-edit probes", "near-match beneficiary", "sub-threshold RTP"], "PASSWORD",
          ["DECLINED", "APPROVED"]),
    _spec("BEC_INVOICE_REDIRECT", "b2b", "bec_invoice",
          ["compromised vendor thread", "invoice calendar"], "WIRE", "ONLINE",
          ["thread_hijack", "bank_change", "invoice_redirect", "followup"], [4, 6],
          ["lognormal", 26000, .62, 4000, 120000, 100], ["business_hours", 3600, 259200, [9, 12, 15]],
          ["one_to_one", 3, True], ["email", "thread-consistent vendor bank-change request"],
          [.06, 1, 1, 125000, False], ["vendor account change", "mailbox anomaly", "invoice timing match"], "MFA"),
    _spec("FABRICATED_VENDOR_ENTITY", "b2b", "fake_merchant",
          ["shell company", "procurement onboarding access"], "ACH", "API",
          ["vendor_create", "catalog_seed", "invoice_series", "payout"], [7, 12],
          ["fixed", 4750, .09, 3800, 5200, 50], ["periodic", 259200, 604800, [10, 14]],
          ["fan_in", 6, True], ["document", "synthetic vendor registration and catalog"],
          [.04, 0, 1, 5250, True], ["new vendor", "repeated invoice amount", "shared ownership attributes"], "MFA"),
    _spec("PAYROLL_DIVERSION_AI", "b2b", "payroll_diversion",
          ["employee mailbox access", "payroll change window"], "ACH", "ONLINE",
          ["employee_impersonation", "account_change", "payroll_run", "withdrawal"], [4, 7],
          ["fixed", 3200, .14, 1800, 6500, 1], ["payroll_window", 86400, 1209600, [6, 7, 8]],
          ["fan_in", 5, True], ["email", "employee-style direct-deposit change request"],
          [.03, 0, 1, 7000, False], ["payroll account change", "employee writing drift", "shared destination"], "MFA"),
    _spec("REAL_ESTATE_WIRE_FRAUD", "b2b", "deepfake_ceo",
          ["closing schedule", "title-agent impersonation"], "WIRE", "PHONE",
          ["closing_recon", "instruction_replace", "voice_confirm", "wire"], [4, 5],
          ["lognormal", 185000, .35, 45000, 750000, 100], ["closing_window", 1800, 86400, [10, 13, 15]],
          ["one_to_one", 3, True], ["multimodal", "forged closing statement and cloned confirmation call"],
          [.01, 0, 1, 800000, False], ["last-minute instruction change", "large new beneficiary", "title-domain spoof"], "VOICE"),
    _spec("TRADE_FINANCE_DOCUMENT_FRAUD", "b2b", "check_fraud",
          ["letter-of-credit template", "shipping document corpus"], "WIRE", "API",
          ["document_bundle", "compliance_submission", "draw_request", "settlement"], [4, 7],
          ["pareto", 85000, 1.5, 10000, 500000, 100], ["business_hours", 14400, 345600, [8, 11, 14]],
          ["bipartite", 7, False], ["document", "synthetic bill of lading and letter of credit"],
          [.09, 0, 2, 550000, True], ["cross-document inconsistency", "trade-route anomaly", "counterparty graph novelty"], "MFA"),
    _spec("PIG_BUTCHERING_CRYPTO_PLATFORM", "crypto", "pig_butchering",
          ["fake exchange UI", "AI investment coach"], "CRYPTO", "ONLINE",
          ["platform_signup", "test_deposit", "fake_profit", "large_deposit", "withdrawal_block"], [6, 10],
          ["staircase", 6200, .70, 100, 100000, 10], ["slow_drip", 172800, 1209600, [18, 20, 22]],
          ["fan_in", 8, True], ["web", "generated exchange dashboard and profit statements"],
          [.16, 2, 3, 110000, True], ["deposit escalation", "fake platform domain", "withdrawal complaints"], "MFA"),
    _spec("AI_SMART_CONTRACT_SCAM", "crypto", "prompt_injection",
          ["deployed malicious contract", "token-community access"], "CRYPTO", "API",
          ["contract_deploy", "liquidity_seed", "victim_swap", "rug_pull"], [8, 14],
          ["pareto", 3400, 1.35, 20, 80000, .01], ["event_cluster", 5, 3600, [0, 8, 16]],
          ["fan_in", 18, True], ["code", "LLM-generated honeypot or rug-pull contract"],
          [.40, 6, 6, 90000, True], ["contract concentration", "one-way swaps", "liquidity removal"], "NONE"),
    _spec("CRYPTO_WALLET_DRAINER", "crypto", "prompt_injection",
          ["malicious signature request", "compromised dApp"], "CRYPTO", "ONLINE",
          ["wallet_connect", "permit_signature", "asset_sweep", "bridge"], [4, 9],
          ["split", 24000, .25, 50, 15000, .01], ["immediate", 1, 90, [0, 3, 21]],
          ["fan_out", 12, False], ["code", "obfuscated wallet-permission payload"],
          [.45, 8, 8, 16000, True], ["permit anomaly", "multi-token sweep", "rapid bridge hop"], "NONE"),
    _spec("ADVERSARIAL_MODEL_EVASION", "meta_attack", "card_testing",
          ["surrogate risk model", "decision feedback"], "CARD_CNP", "API",
          ["boundary_probe", "feature_search", "low_score_payment", "adaptation"], [15, 28],
          ["threshold", 498, .02, 450, 499, 1], ["humanized", 60, 7200, [7, 12, 19]],
          ["swarm", 16, False], ["model_trace", "adversarial feature-optimization transcript"],
          [.48, 12, 12, 500, True], ["boundary clustering", "feature co-adaptation", "repeated score probes"], "MFA",
          ["DECLINED", "APPROVED"]),
    _spec("MODEL_EXTRACTION_PROBE", "meta_attack", "prompt_injection",
          ["scoring API access", "query budget"], "CARD_CNP", "API",
          ["seed_queries", "coordinate_sweep", "response_capture", "surrogate_fit"], [20, 36],
          ["micro", 1.2, .30, .01, 4, .01], ["periodic", 10, 300, [0, 6, 12, 18]],
          ["bipartite", 20, False], ["model_trace", "active-learning query sequence"],
          [.50, 16, 16, 5, True], ["systematic feature sweep", "high query diversity", "score reconstruction"], "NONE",
          ["DECLINED", "APPROVED"]),
    _spec("TRAINING_DATA_POISONING", "meta_attack", "prompt_injection",
          ["feedback-label channel", "many controlled accounts"], "ACH", "API",
          ["account_seed", "clean_history", "label_injection", "concept_shift"], [18, 30],
          ["uniform", 52, .60, 2, 180, 1], ["slow_drip", 14400, 259200, [2, 7, 14, 20]],
          ["swarm", 24, False], ["data", "coordinated mislabeled feedback examples"],
          [.42, 10, 10, 200, True], ["label-feature conflict", "coordinated accounts", "distribution drift"], "PASSWORD",
          ["APPROVED", "REVERSED"]),
    _spec("PAYMENT_PROMPT_INJECTION", "meta_attack", "prompt_injection",
          ["payment copilot", "untrusted transaction text"], "RTP", "API",
          ["payload_embed", "tool_override", "beneficiary_replace", "execution"], [4, 6],
          ["lognormal", 2300, .90, 50, 25000, 1], ["immediate", 1, 120, [9, 13, 17]],
          ["one_to_one", 2, True], ["prompt", "indirect instruction hidden in invoice text"],
          [.14, 1, 2, 27000, False], ["instruction tokens", "tool-policy violation", "beneficiary substitution"], "NONE"),
    _spec("FRAUD_AS_A_SERVICE", "infrastructure", "mule_network",
          ["criminal marketplace", "tenant campaign templates"], "CRYPTO", "API",
          ["tenant_onboard", "campaign_launch", "commission_split", "settlement"], [10, 18],
          ["percentage", 1800, .22, 50, 9000, 1], ["burst", 30, 1800, [1, 9, 17]],
          ["bipartite", 14, False], ["marketplace", "AI fraud-kit configuration and support log"],
          [.38, 7, 7, 9500, True], ["shared infrastructure", "commission pattern", "cross-tenant artifacts"], "NONE"),
    _spec("DEEPFAKE_AS_A_SERVICE", "infrastructure", "deepfake_ceo",
          ["voice/video generation service", "customer target assets"], "CRYPTO", "ONLINE",
          ["asset_upload", "model_render", "sample_delivery", "subscription_payment"], [5, 9],
          ["fixed", 799, .10, 500, 1200, 1], ["periodic", 3600, 604800, [3, 11, 22]],
          ["fan_in", 9, True], ["multimodal", "deepfake service preview and delivery package"],
          [.12, 3, 4, 1250, True], ["subscription regularity", "media-hash linkage", "crypto service cluster"], "PASSWORD"),
    _spec("AI_MULE_NETWORKS", "infrastructure", "mule_network",
          ["recruited account pool", "AI routing optimizer"], "RTP", "MOBILE",
          ["recruitment", "account_warmup", "fund_dispersion", "cashout"], [12, 22],
          ["split", 32000, .30, 200, 7000, 10], ["escalating", 60, 86400, [0, 6, 18, 23]],
          ["merchant_ring", 18, False], ["graph", "AI-optimized mule recruitment and route plan"],
          [.36, 9, 9, 7500, True], ["community structure", "shared devices", "rapid fan-out and cashout"], "NONE"),
    _spec("AUTONOMOUS_AGENT_SWARMS", "infrastructure", "mule_network",
          ["multiple payment agents", "shared objective and budget"], "RTP", "API",
          ["agent_spawn", "parallel_probe", "coordinated_payments", "adaptive_reroute"], [24, 40],
          ["pareto", 240, 1.15, 1, 2200, 1], ["swarm", 1, 240, [0, 4, 8, 12, 16, 20]],
          ["swarm", 32, False], ["agent_trace", "multi-agent planning and tool-call graph"],
          [.55, 20, 20, 2500, True], ["parallel coordination", "shared objective", "rapid policy adaptation"], "NONE",
          ["DECLINED", "APPROVED"]),
]

VECTOR_SPECS = {spec.vector_id: spec for spec in _SPECS}


def validate_vector_registry(expected_ids: set[str] | None = None) -> None:
    if len(VECTOR_SPECS) != len(_SPECS):
        raise ValueError("Duplicate vector IDs in executable registry")
    if expected_ids is not None and set(VECTOR_SPECS) != expected_ids:
        missing = expected_ids - set(VECTOR_SPECS)
        extra = set(VECTOR_SPECS) - expected_ids
        raise ValueError(f"Vector registry mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
    signatures = [spec.mechanics_signature() for spec in _SPECS]
    if len(signatures) != len(set(signatures)):
        raise ValueError("Every executable vector must have a unique mechanics signature")
    for spec in _SPECS:
        if not (spec.preconditions and len(spec.attack_stages) >= 2
                and spec.expected_detection_signals and spec.artifact.technique
                and spec.campaign_size[0] >= len(spec.attack_stages)
                and spec.campaign_size[1] >= spec.campaign_size[0]):
            raise ValueError(f"Incomplete executable vector specification: {spec.vector_id}")


def _sample_amount(model: AmountModel, index: int, size: int) -> float:
    if model.distribution == "lognormal":
        value = np.random.lognormal(math.log(model.mean) - model.sigma ** 2 / 2, model.sigma)
    elif model.distribution == "uniform":
        value = np.random.uniform(max(model.minimum, model.mean * (1 - model.sigma)),
                                  min(model.maximum, model.mean * (1 + model.sigma)))
    elif model.distribution == "fixed":
        value = model.mean * (1 + np.random.normal(0, model.sigma))
    elif model.distribution == "pareto":
        value = model.minimum + (np.random.pareto(max(model.sigma, 1.01)) * model.mean)
    elif model.distribution == "staircase":
        value = model.minimum + (model.mean * (index + 1) / max(size, 1))
    elif model.distribution == "micro":
        value = np.random.lognormal(math.log(max(model.mean, .01)), model.sigma)
    elif model.distribution == "threshold":
        value = min(model.maximum, model.mean) * np.random.uniform(.88, .995)
    elif model.distribution == "split":
        value = model.mean / max(size, 1) * np.random.uniform(.75, 1.25)
    elif model.distribution == "percentage":
        value = model.mean * np.random.choice([.05, .10, .15, .20]) * np.random.uniform(.9, 1.1)
    else:
        raise ValueError(f"Unknown amount distribution: {model.distribution}")
    value = min(model.maximum, max(model.minimum, float(value)))
    return round(value / model.rounding) * model.rounding


def _timestamps(model: TimingModel, size: int, start: datetime.datetime,
                end: datetime.datetime) -> list[datetime.datetime]:
    if end <= start:
        return [start] * size
    max_span = max(0, int((end - start).total_seconds()))
    gaps = []
    for index in range(max(0, size - 1)):
        gap = random.randint(model.min_gap_seconds, max(model.min_gap_seconds, model.max_gap_seconds))
        if model.pattern == "escalating":
            gap = max(model.min_gap_seconds, int(gap / (index + 1)))
        gaps.append(gap)
    if sum(gaps) > max_span and sum(gaps) > 0:
        scale = max_span / sum(gaps)
        gaps = [max(0, int(gap * scale)) for gap in gaps]
    span = min(sum(gaps), max_span)
    latest_start = end - datetime.timedelta(seconds=span)
    anchor_seconds = random.randint(0, max(0, int((latest_start - start).total_seconds())))
    anchor = start + datetime.timedelta(seconds=anchor_seconds)
    if model.preferred_hours:
        anchor = anchor.replace(hour=random.choice(model.preferred_hours), minute=random.randint(0, 59),
                                second=random.randint(0, 59), microsecond=0)
        if anchor < start:
            anchor = start
        if anchor > latest_start:
            anchor = latest_start
    result = [anchor]
    for gap in gaps:
        result.append(min(end, result[-1] + datetime.timedelta(seconds=gap)))
    return result


def _entities(spec: VectorSpec, campaign_id: str, index: int) -> tuple[str, str]:
    count = max(2, spec.entity_graph.actor_count)
    nodes = [f"VEC_{campaign_id}_{position}" for position in range(count)]
    topology = spec.entity_graph.topology
    if topology == "one_to_one":
        return nodes[0], nodes[1]
    if topology == "fan_out":
        return nodes[0], nodes[1 + index % (count - 1)]
    if topology == "fan_in":
        return nodes[index % (count - 1)], nodes[-1]
    if topology == "chain":
        return nodes[index % (count - 1)], nodes[(index + 1) % count]
    if topology == "cycle":
        return nodes[index % count], nodes[(index + 1) % count]
    if topology == "bipartite":
        midpoint = max(1, count // 2)
        return nodes[index % midpoint], nodes[midpoint + index % (count - midpoint)]
    if topology in {"swarm", "merchant_ring"}:
        return nodes[index % count], nodes[(index * 7 + 3) % count]
    raise ValueError(f"Unknown entity topology: {topology}")


def _institution_context(spec: VectorSpec, index: int) -> dict[str, float]:
    """Derive plausible bank-side context from declared attack mechanics.

    These values represent independently maintained histories and verification
    outcomes. They are exported as ordinary request fields and never expose the
    fraud label, vector ID or campaign ID to a detector.
    """
    text = " ".join((spec.vector_id, *spec.expected_detection_signals)).lower()
    # Begin from the same broad distributions as legitimate traffic. Exact
    # neutral constants would become an accidental class signature even though
    # each individual value appears harmless.
    context = {
        "vendor_change_age_hours": max(.25, random.lognormvariate(7.1, 1.0)),
        "vendor_change_verified": 1.0,
        "payroll_beneficiary_match": 1.0,
        "beneficiary_age_days": max(.25, random.lognormvariate(5.7, 1.0)),
        "beneficiary_new_senders_24h": float(np.random.poisson(.12)),
        "merchant_age_days": max(.25, random.lognormvariate(6.4, .85)),
        "merchant_dispute_rate_90d": min(.25, random.betavariate(1.2, 90)),
        "consortium_declines_10m": float(np.random.poisson(.08)),
        "invoice_account_match": 1.0,
        "message_impersonation_score": random.betavariate(1.0, 16.0),
        "receiver_chargeback_rate_90d": min(.25, random.betavariate(1.1, 100)),
        "network_intelligence_risk": random.betavariate(1.0, 28.0),
        "identity_verification_risk": random.betavariate(1.0, 32.0),
        "workflow_change_risk": random.betavariate(1.0, 28.0),
    }
    # The synthetic benchmark predeclares 85% availability for the applicable
    # institution/consortium signal. The remaining 15% is deliberately missing
    # so the fields cannot become a perfect proxy for the fraud label.
    context_observed = .85
    if spec.family in {"card_present", "card_not_present", "crypto", "meta_attack", "infrastructure"} and random.random() < context_observed:
        context["network_intelligence_risk"] = random.uniform(.58, .94)
    if spec.family in {"identity", "social_engineering"} and random.random() < context_observed:
        context["identity_verification_risk"] = random.uniform(.55, .92)
    if spec.family in {"b2b", "document", "rtp"} and random.random() < context_observed:
        context["workflow_change_risk"] = random.uniform(.58, .94)
    if (any(token in text for token in ("vendor", "bank-detail", "account change", "new payee", "new beneficiary"))
            and random.random() < context_observed):
        context.update(vendor_change_age_hours=2.0 + index * .25,
                       vendor_change_verified=0.0, beneficiary_age_days=2.0 + index)
    if (any(token in text for token in ("invoice", "mailbox", "impersonation", "spear-phishing", "ceo"))
            and random.random() < context_observed):
        context.update(invoice_account_match=0.0, message_impersonation_score=.82)
    if (any(token in text for token in ("payroll", "direct-deposit"))
            and random.random() < context_observed):
        context.update(payroll_beneficiary_match=0.0, beneficiary_age_days=1.0 + index)
    if (any(token in text for token in ("card_testing", "card testing", "bin", "boundary_probe", "model extraction", "score probes"))
            and random.random() < context_observed):
        context["consortium_declines_10m"] = float(8 + index % 9)
    if (any(token in text for token in ("merchant", "storefront", "young entity", "shell company"))
            and random.random() < context_observed):
        context.update(merchant_age_days=2.0 + index, merchant_dispute_rate_90d=.14)
    if (any(token in text for token in ("fan-in", "fan_in", "many senders", "convergence", "mule"))
            and random.random() < context_observed):
        context.update(beneficiary_age_days=3.0 + index,
                       beneficiary_new_senders_24h=float(7 + index % 8))
    if (any(token in text for token in ("chargeback", "dispute", "representment"))
            and random.random() < context_observed):
        context["receiver_chargeback_rate_90d"] = .18
    return context


def execute_vector_campaign(spec: VectorSpec, base_transactions, start_date, end_date):
    """Turn an agent-family seed into the vector's own executable mechanics."""
    if not base_transactions:
        base_transactions = [Transaction(
            timestamp=start_date,
            sender_id="VECTOR_SEED_SENDER",
            sender_account="VECTOR_SEED_ACCOUNT",
            sender_device_fingerprint="VECTOR_SEED_DEVICE",
            sender_ip="127.0.0.1",
            receiver_id="VECTOR_SEED_RECEIVER",
            receiver_account="VECTOR_SEED_RECEIVER_ACCOUNT",
            is_fraud=True,
        )]
    templates = [txn for txn in base_transactions if txn.is_fraud] or list(base_transactions)
    size = random.randint(*spec.campaign_size)
    timestamps = _timestamps(spec.timing_model, size, start_date, end_date)
    campaign_id = f"VEC_{spec.vector_id[:12]}_{new_uuid().hex[:8]}"
    generated = []
    shared_device = templates[0].sender_device_fingerprint
    shared_ip = templates[0].sender_ip
    for index in range(size):
        template = templates[index % len(templates)]
        sender, receiver = _entities(spec, campaign_id, index)
        stage = spec.attack_stages[min(
            len(spec.attack_stages) - 1,
            int(index * len(spec.attack_stages) / max(size, 1)),
        )]
        device = (f"DEV_{campaign_id}_{index % spec.evasion.device_rotation}"
                  if spec.evasion.device_rotation else shared_device)
        ip_index = index % spec.evasion.ip_rotation if spec.evasion.ip_rotation else 0
        ip = (f"10.{(ip_index * 17) % 255}.{(ip_index * 31) % 255}.{(ip_index * 47 + 1) % 255}"
              if spec.evasion.ip_rotation else shared_ip)
        metadata = dict(template.metadata or {})
        metadata.update({
            "vector_spec_version": 1,
            "executable_vector": True,
            "base_agent_family": spec.base_agent,
            "preconditions": list(spec.preconditions),
            "amount_model": spec.amount_model.distribution,
            "timing_model": spec.timing_model.pattern,
            "entity_graph": spec.entity_graph.topology,
            "entity_graph_actor_count": spec.entity_graph.actor_count,
            "entity_graph_receiver_reuse": spec.entity_graph.receiver_reuse,
            "evasion_parameters": {
                "amount_jitter": spec.evasion.amount_jitter,
                "device_rotation": spec.evasion.device_rotation,
                "ip_rotation": spec.evasion.ip_rotation,
                "threshold_avoidance": spec.evasion.threshold_avoidance,
                "identity_rotation": spec.evasion.identity_rotation,
            },
            "expected_detection_signals": list(spec.expected_detection_signals),
        })
        artifact = {
            "modality": spec.artifact.modality,
            "content": spec.artifact.technique,
            "red_flags": list(spec.expected_detection_signals),
            "model": "vector-spec-engine-v1",
        }
        amount = _sample_amount(spec.amount_model, index, size)
        amount *= random.uniform(
            1 - spec.evasion.amount_jitter, 1 + spec.evasion.amount_jitter
        )
        if spec.evasion.threshold_avoidance is not None:
            amount = min(amount, spec.evasion.threshold_avoidance * .995)
        amount = min(spec.amount_model.maximum, max(spec.amount_model.minimum, amount))
        amount = round(amount / spec.amount_model.rounding) * spec.amount_model.rounding
        mcc_by_family = {
            "b2b": "7399", "crypto": "6051", "infrastructure": "6012",
            "meta_attack": "7372", "document": "6012", "rtp": "4829",
            "identity": "6012", "social_engineering": "7399",
            "card_present": "5999", "card_not_present": "5999",
        }
        receiver_mcc = (template.receiver_mcc
                        if str(template.receiver_mcc).isdigit()
                        else mcc_by_family.get(spec.family, "5999"))
        generated.append(replace(
            template,
            txn_id=str(new_uuid()), timestamp=timestamps[index],
            sender_id=sender,
            sender_account=(f"ACCT_{sender[-12:]}_{index}"
                            if spec.evasion.identity_rotation else f"ACCT_{sender[-12:]}"),
            sender_device_fingerprint=device, sender_ip=ip,
            receiver_id=receiver, receiver_account=f"ACCT_{receiver[-12:]}",
            receiver_mcc=receiver_mcc,
            amount=amount,
            payment_rail=spec.rail, channel=spec.channel,
            auth_method=spec.auth_method,
            status=spec.status_pattern[index % len(spec.status_pattern)],
            **_institution_context(spec, index),
            is_fraud=True, fraud_type=spec.vector_id, fraud_family=spec.family,
            fraud_stage=stage, fraud_campaign_id=campaign_id,
            metadata=metadata, genai_artifact=artifact,
        ))
    return generated


validate_vector_registry()
