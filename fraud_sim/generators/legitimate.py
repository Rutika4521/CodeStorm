import random
import datetime
from itertools import groupby
import numpy as np
from .base import Transaction
from fraud_sim.core.distributions import generate_retail_amount, generate_wire_amount
from fraud_sim.core.temporal import generate_nonhomogeneous_poisson_arrivals, generate_timestamp
from fraud_sim.core.identity import generate_identity, Identity
from fraud_sim.core.merchant import Merchant
from fraud_sim.core.card import generate_card_number, mask_card
import fraud_sim.config as config

class LegitimateGenerator:
    PROFILE_SHARES = {
        "retail": 0.27,
        "payroll": 0.08,
        "b2b": 0.10,
        "card_present": 0.25,
        "ecommerce": 0.30,
    }

    def __init__(self, merchants: list[Merchant]):
        if not merchants:
            raise ValueError("LegitimateGenerator requires at least one merchant")
        self.merchants = merchants
        self.merchant_weights = [
            merchant.popularity_weight if merchant.popularity_weight is not None else 1.0
            for merchant in merchants
        ]
        self.identities: list[Identity] = []
        self.identity_activity_weights: list[float] = []
        
    def add_identities(self, count: int):
        for _ in range(count):
            self.identities.append(generate_identity())
            # Persistent heterogeneous activity produces a realistic mix of
            # daily-active and occasional customers without exposing labels.
            self.identity_activity_weights.append(random.lognormvariate(0, .70))
            
    def _select_merchant(self) -> Merchant:
        return random.choices(self.merchants, weights=self.merchant_weights, k=1)[0]

    @staticmethod
    def _rail_for_profile(profile: str) -> str:
        choices = {
            "ecommerce": (['CARD_CNP'], [1]),
            "card_present": (['CARD_CP'], [1]),
            "payroll": (['ACH'], [1]),
            "b2b": (['ACH', 'WIRE', 'RTP'], [45, 35, 20]),
            "retail": (['ACH', 'RTP', 'P2P', 'CHECK', 'CRYPTO'], [25, 40, 20, 10, 5]),
        }
        rails, weights = choices[profile]
        return random.choices(rails, weights=weights, k=1)[0]

    @staticmethod
    def _channel_for_rail(rail: str) -> str:
        choices = {
            "CARD_CNP": (["ONLINE", "MOBILE", "PHONE"], [82, 15, 3]),
            "CARD_CP": (["POS", "MOBILE"], [92, 8]),
            "ACH": (["API", "ONLINE", "MOBILE", "BRANCH"], [28, 32, 25, 15]),
            "WIRE": (["API", "ONLINE", "BRANCH", "PHONE"], [30, 28, 32, 10]),
            "RTP": (["MOBILE", "API", "ONLINE"], [65, 20, 15]),
            "P2P": (["MOBILE", "ONLINE", "API"], [75, 20, 5]),
            "CHECK": (["BRANCH", "MOBILE", "ONLINE"], [55, 30, 15]),
            "CRYPTO": (["ONLINE", "MOBILE", "API"], [60, 25, 15]),
        }
        values, weights = choices[rail]
        return random.choices(values, weights=weights, k=1)[0]

    def generate_transaction(self, start_date: datetime.datetime, end_date: datetime.datetime,
                             timestamp: datetime.datetime | None = None,
                             profile: str | None = None,
                             sender: Identity | None = None) -> Transaction:
        sender = sender or (random.choice(self.identities) if self.identities else generate_identity())
        receiver = self._select_merchant()
        profile = profile or random.choices(
            list(self.PROFILE_SHARES), weights=list(self.PROFILE_SHARES.values()), k=1
        )[0]
        rail = self._rail_for_profile(profile)
        if rail in ["CARD_CNP", "CARD_CP"]:
            amount = generate_retail_amount()
            account = mask_card(generate_card_number())
        else:
            amount = generate_wire_amount() if random.random() < 0.1 else generate_retail_amount() * 5
            account = mask_card(f"ACCT_{random.randint(10000000, 99999999)}")
            
        if profile in {"b2b", "payroll"} and random.random() < .28:
            amount = round(amount / 10) * 10
        channel = self._channel_for_rail(rail)
        auth_choices = (["PIN", "BIOMETRIC", "MFA", "NONE"] if channel == "POS"
                        else ["PASSWORD", "PASSWORD", "MFA", "BIOMETRIC", "PIN", "NONE", "VOICE"])
        # Real authorization systems enrich a payment with institution-side
        # context. Legitimate traffic includes occasional hard negatives (new
        # but verified vendors, young merchants and isolated declines) so none
        # of these signals becomes an explicit fraud flag.
        vendor_change_age = max(0.25, random.lognormvariate(7.1, 1.0))
        vendor_verified = 1.0
        invoice_match = 1.0
        payroll_match = 1.0
        if random.random() < .025:
            vendor_change_age = random.uniform(.25, 48)
            vendor_verified = 1.0
        if random.random() < .012:
            invoice_match = 0.0
        if profile == "payroll" and random.random() < .015:
            payroll_match = 0.0
        return Transaction(
            timestamp=timestamp or generate_timestamp(start_date, end_date, profile=profile),
            sender_id=sender.id,
            sender_name=sender.name,
            sender_account=account,
            sender_device_fingerprint=sender.device_fingerprint,
            sender_ip=sender.ip_address,
            sender_geo=(sender.geo_lat, sender.geo_lon),
            receiver_id=receiver.id,
            receiver_name=receiver.name,
            receiver_account=receiver.id,
            receiver_mcc=receiver.mcc,
            amount=amount,
            currency=config.BASE_CURRENCY,
            payment_rail=rail,
            channel=channel,
            auth_method=random.choice(auth_choices),
            status="APPROVED",
            vendor_change_age_hours=vendor_change_age,
            vendor_change_verified=vendor_verified,
            payroll_beneficiary_match=payroll_match,
            beneficiary_age_days=max(.25, random.lognormvariate(5.7, 1.0)),
            beneficiary_new_senders_24h=float(np.random.poisson(.08)),
            merchant_age_days=max(.25, random.lognormvariate(6.4, .85)),
            merchant_dispute_rate_90d=min(.25, random.betavariate(1.2, 90)),
            consortium_declines_10m=float(np.random.poisson(.05)),
            invoice_account_match=invoice_match,
            message_impersonation_score=random.betavariate(1.0, 18.0),
            receiver_chargeback_rate_90d=min(.25, random.betavariate(1.1, 110)),
            network_intelligence_risk=random.betavariate(1.0, 28.0),
            identity_verification_risk=random.betavariate(1.0, 32.0),
            workflow_change_risk=random.betavariate(1.0, 28.0),
            is_fraud=False,
            metadata={
                "temporal_profile": profile,
                "merchant_popularity_rank": receiver.popularity_rank,
            },
        )

    def generate_transactions(self, start_date: datetime.datetime, end_date: datetime.datetime,
                              expected_volume: int) -> list[Transaction]:
        """Generate legitimate transactions with profile-specific NHPP arrivals."""
        scheduled = []
        for profile, share in self.PROFILE_SHARES.items():
            arrivals = generate_nonhomogeneous_poisson_arrivals(
                start_date, end_date, expected_volume * share, profile
            )
            scheduled.extend((timestamp, profile) for timestamp in arrivals)
        scheduled.sort(key=lambda item: item[0])
        transactions = []
        probabilities = np.asarray(self.identity_activity_weights, dtype=float)
        if len(probabilities):
            probabilities /= probabilities.sum()
        # Select customers without replacement within each synthetic day when
        # capacity permits. This prevents the former independent-row sampler
        # from creating unrealistic same-day repeats and matches point-in-time
        # history expected by the live behavioral detector.
        for _, daily_group in groupby(scheduled, key=lambda item: item[0].date()):
            events = list(daily_group)
            if self.identities:
                unique_count = min(len(events), len(self.identities))
                selected = np.random.choice(
                    len(self.identities), size=unique_count, replace=False, p=probabilities
                ).tolist()
                if len(events) > unique_count:
                    selected.extend(np.random.choice(
                        len(self.identities), size=len(events) - unique_count,
                        replace=True, p=probabilities,
                    ).tolist())
                senders = [self.identities[index] for index in selected]
            else:
                senders = [generate_identity() for _ in events]
            transactions.extend(
                self.generate_transaction(
                    start_date, end_date, timestamp=timestamp, profile=profile,
                    sender=sender,
                )
                for (timestamp, profile), sender in zip(events, senders)
            )
        return transactions
