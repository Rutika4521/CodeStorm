from __future__ import annotations

PRESETS = {
    "real_world": {
        "duration_days": 30,
        "base_txn_volume": 100_000,
        "fraud_rate": 0.015, # 1.5% fraud rate
        "fraud_mix": {
            "synthetic_identity": 0.15,
            "account_takeover": 0.15,
            "friendly_fraud": 0.20,
            "card_testing": 0.10,
            "app_scam": 0.10,
            "bec_invoice": 0.05,
            "check_fraud": 0.10,
            "mule_network": 0.10,
            "fake_merchant": 0.03,
            "nfc_relay": 0.02
        }
    },
    "rtp_stress_test": {
        "duration_days": 14,
        "base_txn_volume": 50_000,
        "fraud_rate": 0.03,
        "fraud_mix": {
            "app_scam": 0.40,
            "mule_network": 0.30,
            "account_takeover": 0.20,
            "pig_butchering": 0.10
        }
    },
    "genai_emergence": {
        "duration_days": 30,
        "base_txn_volume": 50_000,
        "fraud_rate": 0.02,
        "fraud_mix": {
            "deepfake_ceo": 0.15,
            "bec_invoice": 0.25,
            "check_fraud": 0.25, # AI forged checks
            "prompt_injection": 0.10,
            "pig_butchering": 0.25
        }
    }
}

# Threat Intelligence catalog.  Each research vector is mapped to the closest
# executable simulator agent.  The simulator samples 20-40 of these entries per
# full-spectrum run (seeded by fraud_sim.config), so the mix is never fixed while
# every catalog vector remains reachable.
THREAT_VECTORS = [
    ("SYNTHETIC_ID_CREATION_SCALE", "synthetic_identity"),
    ("DEEPFAKE_LIVENESS_BYPASS", "synthetic_identity"),
    ("AI_FORGED_KYC_KYB", "synthetic_identity"),
    ("VOICE_BIOMETRIC_CLONING", "deepfake_ceo"),
    ("LLM_SPEAR_PHISHING", "bec_invoice"),
    ("DEEPFAKE_CEO_VIDEO_CALL", "deepfake_ceo"),
    ("AI_VISHING_SCALE", "app_scam"),
    ("MULTI_CHANNEL_SOCIAL_ENGINEERING", "app_scam"),
    ("AI_PIG_BUTCHERING_ROMANCE", "pig_butchering"),
    ("FAKE_BANK_SUPPORT_CHATBOT", "app_scam"),
    ("AI_TECH_SUPPORT_REFUND_SCAM", "app_scam"),
    ("AI_GENERATED_CHECK_FRAUD", "check_fraud"),
    ("AI_FORGED_INVOICE", "bec_invoice"),
    ("AI_SYNTHETIC_TAX_DOCUMENT", "check_fraud"),
    ("FORGED_SHIPPING_PROOF", "fake_merchant"),
    ("NFC_GHOST_TAP_RELAY", "nfc_relay"),
    ("AI_QR_QUISHING", "nfc_relay"),
    ("AI_CARD_TESTING_BINS", "card_testing"),
    ("AI_FAKE_MERCHANT_STOREFRONT", "fake_merchant"),
    ("AI_AUTONOMOUS_SHOPPER", "card_testing"),
    ("AI_FRIENDLY_FRAUD_CHARGEBACK", "friendly_fraud"),
    ("AI_APP_SCAM", "app_scam"),
    ("AI_MULE_LAYERING", "mule_network"),
    ("CONFIRMATION_OF_PAYEE_DEFEAT", "synthetic_identity"),
    ("BEC_INVOICE_REDIRECT", "bec_invoice"),
    ("FABRICATED_VENDOR_ENTITY", "fake_merchant"),
    ("PAYROLL_DIVERSION_AI", "payroll_diversion"),
    ("REAL_ESTATE_WIRE_FRAUD", "deepfake_ceo"),
    ("TRADE_FINANCE_DOCUMENT_FRAUD", "check_fraud"),
    ("PIG_BUTCHERING_CRYPTO_PLATFORM", "pig_butchering"),
    ("AI_SMART_CONTRACT_SCAM", "prompt_injection"),
    ("CRYPTO_WALLET_DRAINER", "prompt_injection"),
    ("ADVERSARIAL_MODEL_EVASION", "card_testing"),
    ("MODEL_EXTRACTION_PROBE", "prompt_injection"),
    ("TRAINING_DATA_POISONING", "prompt_injection"),
    ("PAYMENT_PROMPT_INJECTION", "prompt_injection"),
    ("FRAUD_AS_A_SERVICE", "mule_network"),
    ("DEEPFAKE_AS_A_SERVICE", "deepfake_ceo"),
    ("AI_MULE_NETWORKS", "mule_network"),
    ("AUTONOMOUS_AGENT_SWARMS", "mule_network"),
]
THREAT_VECTOR_TO_AGENT = dict(THREAT_VECTORS)


def random_full_spectrum_mix(min_vectors: int = 20, max_vectors: int = 40) -> dict:
    """Return a seeded random probability mix over 20-40 research vectors."""
    if not 1 <= min_vectors <= max_vectors <= len(THREAT_VECTORS):
        raise ValueError("full-spectrum vector bounds must be within the catalog")
    import random
    count = random.randint(min_vectors, max_vectors)
    selected = random.sample(THREAT_VECTORS, count)
    raw = [random.random() + 0.01 for _ in selected]
    total = sum(raw)
    mix = {vector_id: round(weight / total, 6)
           for (vector_id, _), weight in zip(selected, raw)}
    # Correct rounding so ScenarioRunner's integer allocation sums predictably.
    first = next(iter(mix))
    mix[first] = round(mix[first] + (1.0 - sum(mix.values())), 6)
    return mix


# Full-spectrum starts with all catalog entries in the public preset for UI/API
# discoverability; ScenarioRunner replaces it with a random 20-40 subset at run
# time after the caller has set the global seed.
PRESETS["full_spectrum"] = {
    "duration_days": 30,
    "base_txn_volume": 150_000,
    "fraud_rate": 0.015,
    "fraud_mix": {vector_id: round(1.0 / len(THREAT_VECTORS), 6)
                  for vector_id, _ in THREAT_VECTORS},
}


def get_scenario(preset_name: str) -> ScenarioRunner:
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}")
        
    from .runner import ScenarioRunner
    config = PRESETS[preset_name]
    return ScenarioRunner(
        name=preset_name,
        duration_days=config["duration_days"],
        base_txn_volume=config["base_txn_volume"],
        fraud_mix=config["fraud_mix"],
        fraud_rate=config["fraud_rate"]
    )
