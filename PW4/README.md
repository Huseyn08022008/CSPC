
# Practical Work 4 — Machine Learning
## Session A: Supervised Learning — Concrete Compressive Strength

## 1. Objective

The objective of Session A is to apply supervised machine-learning techniques to predict the compressive strength of concrete and classify concrete mixtures according to a specified strength threshold.

The practical work includes:

- Loading and cleaning a real-world dataset.
- Exploring the dataset using descriptive statistics and visualizations.
- Splitting the data into training and testing sets.
- Applying linear and polynomial regression.
- Building binary classification models using K-Nearest Neighbors (KNN) and Decision Trees.
- Evaluating model performance using appropriate metrics.
- Investigating feature importance.
- Creating physically informed features and evaluating their effect on regression performance.

## 2. Dataset Description

The dataset used is the UCI Concrete Compressive Strength dataset.

Source: https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength

It contains information about concrete mixtures and their experimentally measured compressive strength.

There are eight input features and one target variable.

| Feature | Description | Unit |
|---|---|---|
| cement | Cement quantity | kg/m³ |
| slag | Blast furnace slag quantity | kg/m³ |
| ash | Fly ash quantity | kg/m³ |
| water | Water quantity | kg/m³ |
| superplastic | Superplasticizer quantity | kg/m³ |
| coarse_agg | Coarse aggregate quantity | kg/m³ |
| fine_agg | Fine aggregate quantity | kg/m³ |
| age | Concrete age | days |
| strength | Compressive strength | MPa |

## 3. A1–A2: Data Loading, Cleaning and Exploration

The original dataset contained 1030 observations and 9 columns.

Data cleaning identified:

- 25 duplicate rows.
- No missing values in any column.

After removing duplicates, the cleaned dataset contained 1005 observations and 9 columns.

### Descriptive statistics

| Feature | Mean | Std | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Cement | 278.63 | 104.34 | 102.0 | 540.0 |
| Slag | 72.04 | 86.17 | 0.0 | 359.4 |
| Ash | 55.54 | 64.21 | 0.0 | 200.1 |
| Water | 182.08 | 21.34 | 121.8 | 247.0 |
| Superplasticizer | 6.03 | 5.92 | 0.0 | 32.2 |
| Coarse aggregate | 974.38 | 77.58 | 801.0 | 1145.0 |
| Fine aggregate | 772.69 | 80.34 | 594.0 | 992.6 |
| Age | 45.86 | 63.73 | 1.0 | 365.0 |
| Strength | 35.25 | 16.28 | 2.33 | 82.6 |

The cleaned dataset was saved as:

`data/concrete.csv`

Exploratory plots were generated and saved in the `results/` directory.

## 4. A3: Training and Testing Split

The cleaned dataset was divided into training and testing subsets.

The following parameters were used:

- Test size: 20%
- Random state: 42

The resulting datasets contained:

| Dataset | Number of samples |
|---|---:|
| Training | 804 |
| Testing | 201 |
| Total | 1005 |

The same split was used for regression experiments to ensure consistent comparisons.

## 5. A4: Linear Regression

A Linear Regression model was trained to predict concrete compressive strength using the eight input features.

### Regression equation

```text
strength = -23.3893
         + 0.1167 * cement
         + 0.0981 * slag
         + 0.0846 * ash
         - 0.1314 * water
         + 0.3315 * superplastic
         + 0.0155 * coarse_agg
         + 0.0206 * fine_agg
         + 0.1106 * age
```

### Evaluation metrics

| Metric | Training | Testing |
|---|---:|---:|
| RMSE | 10.0018 | 11.1913 |
| R² | 0.6099 | 0.5802 |

Additional test metric:

- MAE: 8.8953

The adjusted training R² was 0.6059.

### Interpretation

The test R² of 0.5802 indicates that the linear model explains approximately 58% of the variation in concrete compressive strength on the test set.

The test RMSE is slightly higher than the training RMSE, indicating a modest difference between training and testing performance.

The negative water coefficient suggests that, when the other features are held constant, increasing water quantity is associated with lower predicted compressive strength in this fitted linear model.

## 6. A5: Polynomial Regression

Polynomial regression was applied to investigate whether nonlinear relationships could improve prediction accuracy.

Models with polynomial degrees 1, 2, 3 and 4 were evaluated.

### Results

| Degree | Number of features | Train RMSE | Test RMSE | Train R² | Test R² |
|---|---:|---:|---:|---:|---:|
| 1 | 8 | 10.0018 | 11.1913 | 0.6099 | 0.5802 |
| 2 | 44 | 6.9892 | 8.3080 | 0.8095 | 0.7686 |
| 3 | 164 | 4.3961 | 5.9515 | 0.9246 | 0.8813 |
| 4 | 494 | 2.3339 | 39.4096 | 0.9788 | -4.2061 |

### Interpretation

Polynomial degree 3 achieved the best test performance, with an R² of 0.8813 and an RMSE of approximately 5.9515.

Increasing the polynomial degree from 3 to 4 significantly improved training performance but caused test performance to collapse.

The negative test R² of -4.2061 indicates that the degree-4 model performed worse than simply predicting the mean target value for every test observation.

This is a clear example of overfitting: the model learned the training data too closely and failed to generalize.

Therefore, degree 3 provided the best generalization among the tested polynomial models.

## 7. A6: Binary Classification

The regression target was converted into a binary classification target using a strength threshold of 40 MPa.

The classification rule was:

```python
y_class = (df["strength"] >= 40).astype(int)
```

The classes were defined as:

- Class 0: Strength below 40 MPa.
- Class 1: Strength greater than or equal to 40 MPa.

### Class distribution

| Class | Proportion |
|---|---:|
| Class 0 | 64.18% |
| Class 1 | 35.82% |

A stratified train-test split was used to preserve the class proportions.

### 7.1 K-Nearest Neighbors

KNN models were evaluated using different values of K.

| K | Training accuracy | Testing accuracy |
|---:|---:|---:|
| 1 | 99.75% | 83.08% |
| 3 | 93.41% | 80.10% |
| 5 | 90.67% | 81.59% |
| 7 | 89.30% | 83.58% |
| 15 | 84.83% | 82.59% |
| 25 | 84.08% | 80.60% |
| 51 | 80.47% | 78.11% |
| 101 | 75.75% | 73.63% |

K = 7 was selected because it achieved the highest test accuracy among the evaluated KNN configurations.

The K = 1 model had nearly perfect training accuracy but lower test accuracy, suggesting that it was more sensitive to individual training observations.

### Scaling comparison

| Configuration | Test accuracy |
|---|---:|
| With StandardScaler | 83.58% |
| Without scaling | 82.09% |

Scaling slightly improved KNN performance.

This is expected because KNN uses distances between observations, and features with larger numerical ranges could otherwise dominate the distance calculation.

### Stability across random splits

KNN with K = 7 was also evaluated using five different random states.

| Random state | Test accuracy |
|---:|---:|
| 0 | 80.10% |
| 1 | 85.07% |
| 2 | 82.09% |
| 3 | 83.58% |
| 4 | 80.60% |

Mean accuracy: 82.29%

Spread (maximum minus minimum): approximately 4.98 percentage points.

This demonstrates that model performance depends partly on how the data is divided into training and testing subsets.

### 7.2 Decision Tree

Decision Tree classifiers were evaluated using different maximum depths.

The entropy criterion was used.

| Maximum depth | Number of leaves | Training accuracy | Testing accuracy |
|---:|---:|---:|---:|
| 1 | 2 | 75.50% | 70.15% |
| 2 | 4 | 75.50% | 70.15% |
| 3 | 8 | 83.96% | 79.60% |
| 4 | 16 | 86.94% | 82.59% |
| 5 | 26 | 88.93% | 84.58% |
| 6 | 38 | 93.03% | 84.08% |
| 8 | 61 | 97.26% | 85.57% |
| None | 80 | 99.75% | 88.06% |

A tree with maximum depth 5 was selected as a compromise between interpretability and predictive performance.

Although the unrestricted tree achieved the highest test accuracy, it was considerably more complex and had a much larger difference between training and testing accuracy.

### Main decision tree rules

The first split was based on concrete age:

```text
age <= 42
```

For younger concrete, the next important split involved cement quantity.

For older concrete, the next important split involved superplasticizer quantity.

Other features appearing in the following levels included water, fine aggregate and cement.

These splits are learned from this dataset and should not be interpreted as universal engineering thresholds.

## 8. A7: Classification Evaluation

The selected models were evaluated using:

- True Positives (TP)
- False Positives (FP)
- False Negatives (FN)
- True Negatives (TN)
- Accuracy
- Precision
- Recall
- F1-score

### Results

| Metric | KNN (K=7) | Decision Tree (depth=5) |
|---|---:|---:|
| TP | 54 | 58 |
| FP | 15 | 17 |
| FN | 18 | 14 |
| TN | 114 | 112 |
| Accuracy | 83.58% | 84.58% |
| Precision | 78.26% | 77.33% |
| Recall | 75.00% | 80.56% |
| F1-score | 76.60% | 78.91% |

### Confusion matrices

KNN:

```text
[[114, 15],
 [ 18, 54]]
```

Decision Tree:

```text
[[112, 17],
 [ 14, 58]]
```

The Decision Tree achieved higher accuracy, recall and F1-score.

KNN achieved slightly higher precision, meaning that a larger proportion of its positive predictions were correct.

### Construction-site interpretation

A particularly dangerous error is a False Positive.

This occurs when the model predicts that concrete reaches at least 40 MPa, although its actual strength is below 40 MPa.

Precision is an important metric in this situation because it measures the proportion of positive predictions that are actually positive.

However, these machine-learning predictions must not replace laboratory strength testing or applicable construction quality-control procedures.

### KNN probability threshold comparison

The KNN model was also evaluated using different classification probability thresholds.

| Threshold | TP | FP | FN | TN | Precision | Recall |
|---:|---:|---:|---:|---:|---:|---:|
| 0.3 | 61 | 23 | 11 | 106 | 72.62% | 84.72% |
| 0.5 | 54 | 15 | 18 | 114 | 78.26% | 75.00% |
| 0.7 | 39 | 11 | 33 | 118 | 78.00% | 54.17% |
| 0.9 | 18 | 1 | 54 | 128 | 94.74% | 25.00% |

A threshold of 0.9 provides the highest precision and produces only one false positive.

However, recall decreases to 25%, meaning that many concrete samples that actually meet the strength threshold are not identified as positive.

Therefore, a threshold of 0.9 is a conservative choice when avoiding false positives is especially important, but it is not necessarily the best overall operating threshold.

## 9. A8: Feature Importance

Feature importance was investigated using several approaches:

1. Raw Linear Regression coefficients.
2. Standardized Linear Regression coefficients.
3. Decision Tree feature importance.
4. KNN permutation importance.
5. Decision Tree permutation importance.

### Results

| Feature | Raw coefficient | Standardized coefficient | Tree importance | KNN permutation | Tree permutation |
|---|---:|---:|---:|---:|---:|
| Cement | 0.1167 | 12.1188 | 0.2525 | 0.1646 | 0.1698 |
| Slag | 0.0981 | 8.4373 | 0.0363 | 0.0552 | 0.0085 |
| Ash | 0.0846 | 5.4395 | 0.0374 | 0.0159 | 0.0000 |
| Water | -0.1314 | -2.8279 | 0.0952 | 0.0680 | 0.0119 |
| Superplasticizer | 0.3315 | 1.9708 | 0.1645 | 0.0663 | 0.1881 |
| Coarse aggregate | 0.0155 | 1.1990 | 0.0109 | 0.0384 | 0.0017 |
| Fine aggregate | 0.0206 | 1.6699 | 0.0905 | 0.0808 | 0.0720 |
| Age | 0.1106 | 6.8945 | 0.3126 | 0.1757 | 0.1648 |

### Interpretation

Age and cement are consistently among the most important features across several methods.

Age is particularly important in the Decision Tree and both permutation-importance evaluations.

This is physically reasonable because concrete generally gains compressive strength as it cures.

Cement quantity also plays an important role in determining the strength of the mixture.

Superplasticizer has particularly high importance in the Decision Tree permutation analysis.

Fine aggregate also contributes to KNN predictions.

The negative linear regression coefficient for water indicates a negative association with predicted strength when the other variables are held constant.

The different importance methods do not necessarily produce identical rankings because they measure different properties.

Feature importance describes model behavior and does not establish causation.

## 10. Physics Bonus: Physically Informed Features

Two physically motivated transformations were introduced:

1. The age feature was transformed using the natural logarithm:

```python
log_age = np.log(age)
```

2. A water-to-binder ratio was added:

```python
water_binder_ratio = water / (cement + slag + ash)
```

The original water feature was retained.

Therefore, the resulting dataset contained nine features.

A Linear Regression model was trained using these transformed features.

### Results

- Number of features: 9
- Test RMSE: 7.5779
- Test R²: 0.8075

### Model comparison

| Model | Number of features | Test R² |
|---|---:|---:|
| Linear Regression | 8 | 0.5802 |
| Polynomial Degree 2 | 44 | 0.7686 |
| Polynomial Degree 3 | 164 | 0.8813 |
| Polynomial Degree 4 | 494 | -4.2061 |
| Physics-informed Linear Regression | 9 | 0.8075 |

### Interpretation

The physics-informed model significantly improved upon ordinary Linear Regression.

Its test R² increased from 0.5802 to 0.8075.

It also outperformed polynomial degree 2 while using only nine features.

However, polynomial degree 3 still achieved the best test R² of 0.8813.

This experiment demonstrates that incorporating physical knowledge into feature engineering can improve predictive performance without requiring a highly complex model.

## 11. Results and Conclusions

Session A demonstrated the complete supervised machine-learning workflow, from data preparation to model evaluation and feature interpretation.

The main conclusions are:

1. Data cleaning removed 25 duplicate observations, leaving 1005 valid records with no missing values.
2. Linear Regression provided a baseline test R² of 0.5802.
3. Polynomial degree 3 achieved the best regression performance, with a test R² of 0.8813.
4. Polynomial degree 4 showed severe overfitting, with a negative test R².
5. KNN with K = 7 achieved 83.58% test accuracy.
6. The selected Decision Tree achieved 84.58% test accuracy.
7. A higher probability threshold reduced false positives but also reduced recall.
8. Age and cement were consistently important features across several feature-importance methods.
9. Physics-informed feature engineering improved linear regression test R² to 0.8075.

Overall, the practical work showed that model complexity, data preprocessing, feature scaling, probability thresholds and physical knowledge all influence machine-learning performance.

## 12. Generated Files

The following files were generated during Session A:

```text
data/
    concrete.csv

results/
    A6_knn_accuracy.png
    A6_tree_accuracy.png
    A metrics.csv
    A8_feature_importance.csv
    A8_feature_importance.png
    physics_bonus_comparison.csv
```

Additional exploratory plots from A2 and any other generated figures are also stored in the `results/` directory.

## 13. Tools and Libraries

The practical work was implemented in Python using:

- pandas
- NumPy
- Matplotlib
- scikit-learn

Main machine-learning methods:

- LinearRegression
- PolynomialFeatures
- KNeighborsClassifier
- DecisionTreeClassifier
- StandardScaler
- permutation_importance

The experiments used fixed random states where appropriate to improve reproducibility.




# Session B: Unsupervised Machine Learning

## 14. Dataset Description

The Wine Recognition dataset from scikit-learn was used for the unsupervised learning experiments.

The dataset contains:
- 178 wine samples.
- 13 numerical chemical features.
- 3 cultivar classes.
- No missing values.

The cultivar labels were kept separate during unsupervised learning and used only afterward to evaluate the clustering results.

The three cultivar classes contain 59, 71, and 48 samples.

## 15. Principal Component Analysis (PCA)

### 15.1 PCA Without Standardization

PCA was first applied to the original features without scaling.

The first principal component explained approximately 99.81% of the total variance.

This result was mainly caused by the proline feature, whose numerical scale and variance were much larger than those of most other features.

This experiment demonstrated why standardization is important before applying PCA to features with different scales.

### 15.2 PCA With Standardization

All 13 features were standardized using StandardScaler before applying PCA.

The first two principal components explained approximately 55.41% of the total variance.

Eight principal components were required to explain at least 90% of the total variance.

The first component was strongly associated with flavanoids, total phenols, and OD280/OD315 measurements.

The second component was mainly associated with color intensity, alcohol, and proline.

The results show that standardization allows PCA to capture variation across different chemical measurements instead of being dominated by a single large-scale feature.

Generated plots:
- `B3_scree_plot.png`
- `B3_PCA_scatter.png`

## 16. K-Means Clustering

### 16.1 Effect of Random Initialization

K-Means with three clusters was tested using eight different random states and `n_init=1`.

The inertia values ranged from approximately 1277.93 to 1282.46.

Different initializations produced slightly different results because K-Means can converge to different local minima.

Using `n_init=10` helps improve the result by trying multiple initializations and selecting the solution with the lowest inertia.

### 16.2 Choosing the Number of Clusters

K-Means was tested with values of K from 1 to 10.

The elbow method suggested that three clusters were a reasonable choice because the decrease in inertia became smaller after K=3.

Therefore, K=3 was selected for the final clustering model.

Generated files:
- `B4_elbow_results.csv`
- `B4_elbow_plot.png`
- `B4_random_initializations.csv`

## 17. Cluster Analysis

K-Means was fitted using the standardized dataset with:
- `n_clusters=3`
- `n_init=10`
- `random_state=0`

The resulting cluster sizes were:

| Cluster | Number of samples |
|---|---:|
| 0 | 65 |
| 1 | 51 |
| 2 | 62 |

The cluster centers were transformed back into the original feature units for interpretation.

Main observations:

- Cluster 0 had relatively low alcohol, color intensity, and proline values.
- Cluster 1 had higher malic acid and color intensity, together with lower flavanoid values.
- Cluster 2 had higher alcohol, phenols, flavanoids, and proline values.

These differences show that K-Means identified groups with distinct chemical characteristics.

Generated files:
- `B5_cluster_centers.csv`
- `B5_cluster_sizes.csv`
- `B5_clusters_PCA.png`

## 18. Comparison with Actual Cultivars

After clustering, the cluster assignments were compared with the actual cultivar labels.

The cultivar labels were not used to train K-Means.

For standardized features, the contingency table showed:

| Cluster | Cultivar 0 | Cultivar 1 | Cultivar 2 |
|---|---:|---:|---:|
| 0 | 0 | 65 | 0 |
| 1 | 0 | 3 | 48 |
| 2 | 59 | 3 | 0 |

The agreement was calculated by matching each cluster to its most frequent cultivar:

**Standardized K-Means agreement: 96.63%.**

For comparison:

- K-Means on raw features achieved approximately 70.22% agreement.
- K-Means on the first two standardized PCA components achieved approximately 96.63% agreement.

The raw-feature result was weaker because features with larger numerical scales, especially proline, dominated the distance calculations.

Standardization substantially improved clustering performance.

Interestingly, the first two standardized PCA components retained enough information to produce the same agreement as clustering with all 13 standardized features, even though they explained only approximately 55.41% of the total variance.

Note: This agreement is a cluster-to-cultivar majority-matching measure, not ordinary supervised classification accuracy. Cluster numbers do not inherently correspond to cultivar labels.

Generated file:
- `B agreement.csv`

## 19. Bonus: Supervised Wine Classification

A supervised K-Nearest Neighbors classifier was also tested.

The dataset was split into training and testing sets using:
- `test_size=0.25`
- `random_state=42`
- `stratify=cultivar`

Two models were compared:

| Model | Test accuracy |
|---|---:|
| KNN with all 13 standardized features | 93.33% |
| KNN with 2 PCA components | 93.33% |

Both models achieved the same test accuracy.

This suggests that the first two principal components retained sufficient information for classification on this particular test split.

The PCA and scaling transformations were fitted within the training pipeline to avoid data leakage.

Unlike K-Means, the supervised KNN models used the cultivar labels during training.

## 20. Snakemake Workflow

A Snakemake workflow was created to automate the main practical work.

The workflow contains four rules:

1. `all` defines the final required output files.
2. `fetch` downloads the concrete dataset.
3. `session_a` executes the supervised learning analysis.
4. `session_b` executes the unsupervised learning analysis.

The workflow was executed successfully using:

```bash
snakemake --cores 1
```

A second execution confirmed that Snakemake did not need to rerun completed jobs when their inputs remained unchanged.

Then, after changing a hyperparameter in `sessionA.py`, Snakemake detected the modified input and reran only the `session_a` rule.

The `fetch` and `session_b` rules were not rerun.

This demonstrated dependency tracking and automatic execution of only the affected parts of the workflow.

## 21. Session B Conclusions

Session B demonstrated the application of unsupervised learning, dimensionality reduction, clustering, and supervised classification.

The main conclusions are:

1. PCA without standardization was dominated by the proline feature.
2. Standardization allowed PCA to capture more balanced patterns across the chemical measurements.
3. Eight principal components explained at least 90% of the variance.
4. The elbow method suggested three clusters.
5. Standardized K-Means achieved 96.63% cluster-to-cultivar agreement.
6. Clustering on raw features achieved a lower agreement of 70.22%.
7. The first two standardized PCA components retained enough information to achieve the same clustering agreement.
8. Both supervised KNN models achieved 93.33% test accuracy.
9. Snakemake successfully automated the workflow and reran only the affected rule after a script modification.

Overall, the experiments demonstrated the importance of feature scaling, dimensionality reduction, model evaluation, and workflow automation.

## 22. Session B Generated Files

The following files were generated during Session B:

```text
results/
    B agreement.csv
    B2_raw_PC1_loadings.csv
    B3_PCA_scatter.png
    B3_explained_variance.csv
    B3_scree_plot.png
    B4_elbow_plot.png
    B4_elbow_results.csv
    B4_random_initializations.csv
    B5_cluster_centers.csv
    B5_cluster_sizes.csv
    B5_clusters_PCA.png
```

