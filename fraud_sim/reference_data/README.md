# Reference-data policy

This repository bundles only the three non-PCA columns (`Time`, `Amount`,
`Class`) from active OpenML dataset 1597 so the participant demo can run an
external benchmark without asking the user to upload data. OpenML describes it
as 284,807 real European card transactions from September 2013, created from a
ULB/Worldline research collaboration, and records its licence as `Public`:
https://www.openml.org/api/v1/json/data/1597

The associated practitioner paper is:
https://di.ulb.ac.be/map/adalpozz/pdf/FraudDetectionPaper_8.pdf

The bundled file is `openml_creditcard_1597.parquet`. It contains the full
284,807 rows but excludes the 28 anonymized PCA components because those cannot
be aligned with simulator fields. Every official run records the file hash,
source, access terms, limitations, and KS/Wasserstein/Jensen-Shannon distances.
This is a limited public external benchmark, not production-network
certification.

## Supported adapters

- `native`: this project's transaction schema. It is labelled **synthetic
  baseline** unless independently sourced metadata proves otherwise.
- `paysim`: PaySim 1 schema. PaySim is itself synthetic, so it must be labelled
  **public synthetic reference**, never “real-world data.” Official project:
  https://github.com/EdgarLopezPhD/PaySim. Paper: Lopez-Rojas, Elmir and
  Axelsson, *PaySim: A financial mobile money simulator for fraud detection*,
  EMSS 2016.
- `banksim`: BankSim schema; also a synthetic reference.
- `ieee_cis`: IEEE-CIS transaction schema. Access is governed by the dataset
  host/competition terms and it must not be redistributed without permission.

The PaySim project README identifies its source and citation but does not state
an explicit dataset licence. Consequently this project does not download or
redistribute it automatically. The person loading a reference must record the
source URL and applicable licence/terms in the UI.

## Bundled BankSim aggregate profile

`banksim_profile.json` is a deterministic, non-identifying statistical profile
computed from 594,643 BankSim rows (source SHA-256 and access URL are embedded
in the file). It contains only empirical quantile samples and aggregate counts;
the third-party raw CSV is not bundled. The original BankSim paper is
https://www.msc-les.org/proceedings/emss/2014/EMSS2014.pdf and dataset-host
access terms apply. BankSim is an **external synthetic structural reference**,
not real payment data. It extends the automatic no-upload audit to customer
frequency, merchant concentration, customer inter-arrival time, and receiver
reuse. Every supported dimension is checked against predeclared KS,
normalized-Wasserstein, and Jensen-Shannon ceilings.

Missing concepts are reported as unavailable. For example, PaySim has no fraud
campaign ID, device fingerprint, or decline/reversal status, so the comparison
pipeline does not manufacture them.
