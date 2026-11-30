# Changelog

All notable changes to leakage-audit are documented here.

## [0.1.0] - 2026-11-23

Initial public release.

- Exact duplicate detection across image datasets using MD5 hashing
- Near-duplicate detection using perceptual hashing (pHash distance 5 or less)
- Duplicate clustering that groups exact and near duplicates into leakage clusters
- Cluster-based train/test splitting so no duplicate cluster crosses the split
- Acquisition-bias probe: a logistic regression on simple image statistics that tests whether the source of an image can be predicted from the image alone
- Streamlit web app with a built-in demo dataset and ZIP upload, live at https://leakage-audit.streamlit.app/
