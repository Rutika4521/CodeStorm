from .runner import ScenarioRunner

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

def get_scenario(preset_name: str) -> ScenarioRunner:
    if preset_name not in PRESETS:
        raise ValueError(f"Unknown preset: {preset_name}")
        
    config = PRESETS[preset_name]
    return ScenarioRunner(
        name=preset_name,
        duration_days=config["duration_days"],
        base_txn_volume=config["base_txn_volume"],
        fraud_mix=config["fraud_mix"],
        fraud_rate=config["fraud_rate"]
    )
