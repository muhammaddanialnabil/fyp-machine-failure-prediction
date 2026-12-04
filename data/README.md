# Dataset

`ai4i2020.csv` is the AI4I 2020 Predictive Maintenance Dataset (synthetic, 10,000 rows, 14 columns).

- Source: UCI Machine Learning Repository, doi 10.24432/C5HS5C. Creator: S. Matzka. Licence: CC BY 4.0.
- SHA-256 of the file used for every number in the report:
  `59db4f1d9c34c58136d89e5a006ec190dcea19e9dbea74f6b3b0c6f22a44d183`
- It was obtained from a public GitHub copy because the UCI site could not be reached from the build
  environment. Download the original from UCI yourself and compare the hash:
  `sha256sum ai4i2020.csv` (macOS/Linux) or `certutil -hashfile ai4i2020.csv SHA256` (Windows).
  If the hash differs, do not trust the numbers until you have rerun the experiments.
- The program checks the file on every run (row count, columns, label values).
