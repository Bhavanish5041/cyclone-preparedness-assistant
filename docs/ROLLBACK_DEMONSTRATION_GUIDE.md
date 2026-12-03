# Cyclone Intel — Model Rollback Demonstration Guide

This guide documents a completely isolated, reproducible demonstration of **model candidate registration, quality-gate enforcement, human-approved promotion, active-version runtime resolution, and verified rollback** for `village-preparedness-classifier` using dedicated demonstration version `v1.2.0-rollback-demo`.

> [!IMPORTANT]
> All demonstration files and registry state live inside `scratch/rollback_demo/` (gitignored and outside `models/`). The real production registry ([models/model_registry.json](file:///home/bhavanish/cyclone-drift-dev/models/model_registry.json)) and champion binaries in `models/` are **never modified**.

---

## 1. Isolated Locations & Versions

| Item | Path / Value |
| --- | --- |
| Demo Runner Script | [scripts/demo_rollback_lifecycle.py](file:///home/bhavanish/cyclone-drift-dev/scripts/demo_rollback_lifecycle.py) |
| Isolated Demo Registry | `scratch/rollback_demo/model_registry.json` |
| Isolated Champion (`v1.0.0`) Artifacts | `scratch/rollback_demo/artifacts/v1.0.0/` |
| Demonstration Candidate (`v1.2.0-rollback-demo`) Artifacts | `scratch/rollback_demo/artifacts/v1.2.0-rollback-demo/` |
| Production Registry (Untouched) | [models/model_registry.json](file:///home/bhavanish/cyclone-drift-dev/models/model_registry.json) (`active_version = v1.0.0`) |

---

## 2. Expected Command Sequence

### One-Command Reproducible Demonstration
```bash
python scripts/demo_rollback_lifecycle.py
```

### Equivalent Step-by-Step CLI Commands (Against Isolated Registry)
```bash
# 0. Inspect initial active champion (v1.0.0)
python scripts/model_registry_cli.py list --registry-path scratch/rollback_demo/model_registry.json

# 1. Verify v1.2.0-rollback-demo artifact SHA-256 checksums
python scripts/model_registry_cli.py validate --registry-path scratch/rollback_demo/model_registry.json village-preparedness-classifier

# 2. Negative governance test: unapproved promotion MUST fail (exit 1)
python scripts/model_registry_cli.py promote --registry-path scratch/rollback_demo/model_registry.json \
  village-preparedness-classifier v1.2.0-rollback-demo --note "Unapproved promotion attempt"

# 3. Promote v1.2.0-rollback-demo with explicit human approval + quality gates
python scripts/model_registry_cli.py promote --registry-path scratch/rollback_demo/model_registry.json \
  village-preparedness-classifier v1.2.0-rollback-demo \
  --approve --approved-by evaluator_demo_lead \
  --note "Approved isolated demonstration promotion for evaluator walkthrough"

# 4. Roll back to v1.0.0 with explicit approval, checksum validation & health probe
python scripts/model_registry_cli.py rollback --registry-path scratch/rollback_demo/model_registry.json \
  village-preparedness-classifier v1.0.0 \
  --approve --approved-by evaluator_demo_lead \
  --reason "Simulated post-release accuracy regression (0.78 < 0.85); restoring verified v1.0.0 champion"

# 5. Re-validate restored v1.0.0 artifacts
python scripts/model_registry_cli.py validate --registry-path scratch/rollback_demo/model_registry.json village-preparedness-classifier
```

---

## 3. Expected Terminal Output

```text
====================================================================================
CYCLONE INTEL — ISOLATED MODEL PROMOTION & ROLLBACK DEMONSTRATION
====================================================================================
Isolated Demo Workspace : /home/bhavanish/cyclone-drift-dev/scratch/rollback_demo
Isolated Demo Registry  : /home/bhavanish/cyclone-drift-dev/scratch/rollback_demo/model_registry.json
Production Registry     : /home/bhavanish/cyclone-drift-dev/models/model_registry.json (READ-ONLY / UNTOUCHED)
====================================================================================

[STATE 0] Active version before promotion: v1.0.0

[STEP 1] Loading original champion v1.0.0 via active-version resolution...
  Loaded version   : v1.0.0
  Artifact dir     : /home/bhavanish/cyclone-drift-dev/scratch/rollback_demo/artifacts/v1.0.0
  Sample tiers     : ['High', 'Medium', 'High']

[STEP 2] Registering demonstration candidate 'v1.2.0-rollback-demo'...
  Registered 'v1.2.0-rollback-demo' with status='candidate'; active_version remains 'v1.0.0'.

[STEP 3] Verifying SHA-256 checksums for 'v1.2.0-rollback-demo'...
  [VALID] logistic_regression_tier.joblib -> sha256=90d4211cc7826dfe333f17903df75ac751372897ced3c98ea28ed83040336501
  [VALID] label_encoder.joblib -> sha256=c2288fc0d244631bb1e8b126706b2aac52bc48dbae0b9972b5abb8b0ce51e105
  [VALID] logistic_regression_metadata.json -> sha256=<run-specific sha256; varies per run due to creation_timestamp_utc>

[STEP 4] Evaluating 'v1.2.0-rollback-demo' against quality gates...
  overall_status        : PASS
  promotion_eligibility : REQUIRES_HUMAN_APPROVAL
  auto_promote_permitted: False
  measured test metrics : {'val_accuracy': 0.9362, 'val_macro_f1': 0.9259, 'val_low_tier_recall': 0.8696, 'test_accuracy': 0.9397, 'test_macro_f1': 0.9031, 'test_weighted_f1': 0.9387, 'test_low_tier_recall': 0.7391}

[NEGATIVE TEST] Attempting CLI promotion WITHOUT --approve / --approved-by...
  Exit code : 1 (expected non-zero)
  Stderr    : Error promoting model: Promotion blocked: explicit human approval is required (pass --approve).

[STEPS 5-6] Approving (evaluator_demo_lead) and promoting 'v1.2.0-rollback-demo' in isolated registry...
  Active version after promotion: v1.2.0-rollback-demo
  Previous champion v1.0.0 status: validated

[STEP 7] Verifying active-version resolution loads promoted candidate...
  Loaded version   : v1.2.0-rollback-demo
  Artifact dir     : /home/bhavanish/cyclone-drift-dev/scratch/rollback_demo/artifacts/v1.2.0-rollback-demo
  Sample tiers     : ['High', 'Medium', 'High']

[STEP 8] Simulating post-release accuracy/drift regression trigger...
  Simulated post-release accuracy=0.78 < gate floor 0.85 -> ROLLBACK_TRIGGERED

[STEPS 9-10] Approving (evaluator_demo_lead) and rolling back to 'v1.0.0'...
  Active version after rollback : v1.0.0
  Demo candidate status         : validated

[STEP 11] Verifying active-version resolution loads restored champion 'v1.0.0'...
  Loaded version   : v1.0.0
  Artifact dir     : /home/bhavanish/cyclone-drift-dev/scratch/rollback_demo/artifacts/v1.0.0

[STEP 12] Verifying restored v1.0.0 checksums and running inference...
  [VALID] logistic_regression_tier.joblib -> sha256=c7a4a48beeb326b328c59115b331542038cba3323a2c08e0eceba7f67888e67e
  [VALID] label_encoder.joblib -> sha256=c2288fc0d244631bb1e8b126706b2aac52bc48dbae0b9972b5abb8b0ce51e105
  [VALID] logistic_regression_metadata.json -> sha256=9d331ac7714b42621b355db657d827eb498bb33f8ad211ca5b493abea55869da
  Restored inference predictions: ['High', 'Medium', 'High'] (matches Step 1 champion)
```

---

## 4. Model Version Transition History (Isolated Demo Registry)

| Version | Transition Sequence |
| --- | --- |
| `v1.0.0` | `registered (candidate)` → `promoted (production, author=bhavanish)` → demoted to `validated` during `v1.2.0-rollback-demo` promotion → `rollback (production, author=evaluator_demo_lead)` |
| `v1.2.0-rollback-demo` | `registered_candidate (candidate, author=rollback_demo_builder)` → `promoted (production, author=evaluator_demo_lead)` → demoted to `validated` after rollback |

---

## 5. Checksums Before and After Rollback

| Artifact File | `v1.2.0-rollback-demo` SHA-256 (Promoted) | `v1.0.0` SHA-256 (Before & After Rollback) |
| --- | --- | --- |
| `logistic_regression_tier.joblib` | `90d4211cc7826dfe333f17903df75ac751372897ced3c98ea28ed83040336501` | `c7a4a48beeb326b328c59115b331542038cba3323a2c08e0eceba7f67888e67e` |
| `label_encoder.joblib` | `c2288fc0d244631bb1e8b126706b2aac52bc48dbae0b9972b5abb8b0ce51e105` | `c2288fc0d244631bb1e8b126706b2aac52bc48dbae0b9972b5abb8b0ce51e105` |
| `logistic_regression_metadata.json` | *(run-specific; includes runtime `creation_timestamp_utc`)* | `9d331ac7714b42621b355db657d827eb498bb33f8ad211ca5b493abea55869da` |

---

## 6. Production Isolation Evidence

During execution, [scripts/demo_rollback_lifecycle.py](file:///home/bhavanish/cyclone-drift-dev/scripts/demo_rollback_lifecycle.py) asserts identical pre/post SHA-256 digests for all real production files:
- `models/model_registry.json`: `b76b1adc5a738bc673710a613c6e6c09de1d18b75cbd8358d3f3abd2a1865231` (unchanged)
- `models/logistic_regression_tier.joblib`: `c7a4a48beeb326b328c59115b331542038cba3323a2c08e0eceba7f67888e67e` (unchanged)
- `models/label_encoder.joblib`: `c2288fc0d244631bb1e8b126706b2aac52bc48dbae0b9972b5abb8b0ce51e105` (unchanged)
- `models/logistic_regression_metadata.json`: `9d331ac7714b42621b355db657d827eb498bb33f8ad211ca5b493abea55869da` (unchanged)
