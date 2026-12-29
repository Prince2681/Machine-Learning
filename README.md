A multi-class text classification pipeline that categorizes tweets into six cyberbullying types using TF-IDF vectorization and a tuned `LinearSVC` model.

### Dataset
* **File:** `cyberbullying_tweets.csv`
* **Original Shape:** 47,692 rows × 2 columns (`tweet_text`, `cyberbullying_type`)
* **Data Quality:** 0 null values, 36 duplicate rows noted
* **After Cleaning:** 47,234 rows (458 rows removed after becoming empty post-preprocessing)
* **Classes (Label Encoded):**
  * `0`: `age`
  * `1`: `ethnicity`
  * `2`: `gender`
  * `3`: `not_cyberbullying`
  * `4`: `other_cyberbullying`
  * `5`: `religion`

### Workflow
1. **Text Preprocessing (`clean_text`):**
   * Lowercases text and removes URLs, `@mentions`, `#` symbols, and non-alphabetic characters.
   * Normalizes whitespace, removes English stopwords (NLTK), filters out tokens with length ≤ 2, and applies `WordNetLemmatizer`.
2. **Label Encoding & Split:**
   * Encodes target labels with `LabelEncoder`.
   * Stratified 80/20 train-test split (`random_state=42`): **37,787** training tweets, **9,447** testing tweets.
3. **Feature Extraction:**
   * `TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)` producing a sparse matrix of 5,000 unigram/bigram features.
4. **Model Training & Tuning:**
   * **Baseline:** `LinearSVC(C=1.0, random_state=42, max_iter=2000)`
   * **Hyperparameter Tuning:** 3-fold `GridSearchCV` over `C = [0.01, 0.1, 1, 10, 100]`
   * **Best Parameter:** `C = 0.1` (Best CV Accuracy: **82.43%**)
5. **Evaluation & Inference:**
   * Generates a classification report and Seaborn confusion matrix heatmap.
   * Includes sample inference on new tweets and inspects `decision_function` confidence scores.

### Results
| Model | Test Accuracy | Macro Avg F1 | Weighted Avg F1 |
| :--- | :---: | :---: | :---: |
| Baseline `LinearSVC` (`C=1.0`) | 81.62% | 0.81 | 0.82 |
| Tuned `LinearSVC` (`C=0.1`) | **82.67%** | **0.82** | **0.82** |

**Per-Class Performance (Tuned Model, `C=0.1`):**
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `age` | 0.93 | 0.98 | 0.95 | 1,598 |
| `ethnicity` | 0.97 | 0.98 | 0.97 | 1,592 |
| `gender` | 0.90 | 0.82 | 0.86 | 1,588 |
| `not_cyberbullying` | 0.62 | 0.50 | 0.55 | 1,559 |
| `other_cyberbullying` | 0.59 | 0.71 | 0.65 | 1,510 |
| `religion` | 0.94 | 0.95 | 0.95 | 1,600 |

> **Key Insight:** Classes with distinctive vocabulary (`ethnicity`, `age`, `religion`) achieve high F1-scores (0.95–0.97), while the two broader categories (`not_cyberbullying` and `other_cyberbullying`) show the most confusion due to overlapping and ambiguous language.

---

## Project 2: Automobile Selling Price Prediction with Simple Linear Regression

A regression notebook predicting a vehicle's selling price from a single feature (manufacturing `Year`) using Ordinary Least Squares (`LinearRegression`).

### Dataset
* **File:** `automobile_cleaned.csv`
* **Shape:** 5,356 rows × 18 columns (pre-cleaned and encoded)
* **Feature (`X`):** `Year`
* **Target (`y`):** `Selling_Price`

### Workflow
1. **Train-Test Split:** 80/20 split (`random_state=42`).
2. **Model Training:** Fits `sklearn.linear_model.LinearRegression` on `Year` vs. `Selling_Price`.
   * **Intercept ($b_0$):** `-3,158,876`
   * **Coefficient ($b_1$):** `1,573.82` (each 1-year increase in model year increases predicted price by ~$1,574).
3. **Evaluation Metrics:** Computes $R^2$, MAE, MSE, RMSE, and MAPE on the test set.

### Results
| Metric | Value | Interpretation |
| :--- | :---: | :--- |
| **R² Score** | `0.6706` | Explains **67.1%** of variance in selling price |
| **MAE** | `$4,887` | Average absolute prediction error |
| **MSE** | `$38,966,257` | Mean squared error |
| **RMSE** | `$6,242` | Typical prediction error in dollars |
| **MAPE** | `203.1%` | Inflated by very low-priced vehicles (e.g., $500 cars)
