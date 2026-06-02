# Model Report

## Baseline Models

| model               | split      |   accuracy |      auc |   precision |   recall |
|:--------------------|:-----------|-----------:|---------:|------------:|---------:|
| logistic_regression | test       |   0.51369  | 0.531026 |    0.480696 | 0.53706  |
| logistic_regression | train      |   0.523072 | 0.53713  |    0.496673 | 0.549686 |
| logistic_regression | validation |   0.507102 | 0.518267 |    0.463551 | 0.516997 |
| random_forest       | test       |   0.52247  | 0.54945  |    0.490851 | 0.651883 |
| random_forest       | train      |   0.593147 | 0.641393 |    0.557055 | 0.686608 |
| random_forest       | validation |   0.527376 | 0.559565 |    0.486069 | 0.642493 |

## LightGBM

| model    | split      |   accuracy |      auc |   precision |   recall |
|:---------|:-----------|-----------:|---------:|------------:|---------:|
| lightgbm | test       |   0.541918 | 0.543089 |    0.512522 | 0.35642  |
| lightgbm | train      |   0.642433 | 0.709748 |    0.691902 | 0.441222 |
| lightgbm | validation |   0.549716 | 0.547086 |    0.508917 | 0.347592 |
