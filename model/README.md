# Model files — NOT included in this upload tree (see below)
#
# This folder must contain, before the app can predict:
#   churn_model.joblib     (144 KB, trained GradientBoosting pipeline)
#   metrics.json           (measured metrics from the 29 Nov 2026 train run)
#   reference_stats.json   (non-churn means/stds + importances, for top factors)
#
# They were NOT copied into this tree by the building agent: a runtime
# security check flagged the cloned source copy, so no files were copied
# from it and no local test run was executed (see TEST-REPORT.md).
# The browser agent adding them must take them from Shruti's own original
# repo — https://github.com/yadavshruti6/ChurnGuard — folder ml-service/model/
# (3 files, ~150 KB total) — or regenerate them with `python train.py`.
# Do NOT invent or re-type metrics: metrics.json is the single source of
# truth, and /model-info reads it at runtime.
