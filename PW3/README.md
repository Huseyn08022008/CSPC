
# Practical Work 3
## Data, Distributions, Testing, and Causation

# Dataset 1 — Heart Disease


## Task 1 — Loading the data

I loaded the heart disease dataset using pandas and stored it in a DataFrame.

The dataset contains 303 rows and 14 columns.

I selected four continuous variables for the statistical analysis:
- Age
- Cholesterol (chol)
- Resting blood pressure (trestbps)
- Maximum heart rate (thalach)


## Task 2 — Distribution of variables

I used frequency histograms to visualise the distributions of the four continuous variables.

The histograms help us understand how the values are spread and identify possible asymmetry or unusual values.

![Heart distributions](heart_distributions.png)


## Task 3 — Normality tests

To investigate whether the four variables follow a normal distribution, I used the Shapiro-Wilk test.

The null hypothesis (H0) assumes that the data follows a normal distribution. The alternative hypothesis (H1) assumes that it does not.

I used a significance level of 0.05.

Results:

- Age: p = 0.006069 — not normally distributed.
- Cholesterol: p < 0.000001 — not normally distributed.
- Resting blood pressure: p = 0.000002 — not normally distributed.
- Maximum heart rate: p = 0.000070 — not normally distributed.

Since all p-values are below 0.05, I rejected the null hypothesis for all four variables.

Therefore, none of the four variables can be considered normally distributed according to the Shapiro-Wilk test.



## Task 4 — Comparing Maximum Heart Rate

The objective was to determine whether patients with heart disease have a different maximum heart rate (thalach) compared to healthy patients.

I divided the dataset into two independent groups:
- Heart disease: target = 1
- Healthy: target = 0

Since the Shapiro-Wilk test indicated that thalach was not normally distributed, I chose the non-parametric Mann-Whitney U test.

Results:
- Mann-Whitney U statistic: 5806.5
- P-value: < 0.000001

The p-value is below 0.05, so the difference between the two groups is statistically significant.

Mean maximum heart rate:
- Heart disease: 139.26 (standard error = 1.92)
- Healthy: 158.38 (standard error = 1.50)

Patients with heart disease have a lower mean maximum heart rate than healthy patients.

I also created a bar plot with error bars representing the standard error of each mean. The graph agrees with the statistical conclusion.

![Heart rate comparison](heart_rate_comparison.png)




## Task 5 — Relationship Between Age and Maximum Heart Rate

To investigate the relationship between age and maximum heart rate, I used Spearman's rank correlation coefficient.

I chose Spearman correlation because the variables were not normally distributed.

Results:
- Spearman correlation coefficient: -0.3916
- P-value: < 0.000001

The correlation is negative and statistically significant.

This indicates a moderate negative relationship: as age increases, maximum heart rate tends to decrease.

A scatter plot was created to visualise this relationship.

![Age and maximum heart rate](age_thalach_correlation.png)






# Dataset 2 — Chemical Exposure

## Task 6 — Naive Chemical Analysis

The chemical dataset contains 1000 observations and five variables: benzene, cadmium, pollution index, age, and malignancy.

I used Spearman's rank correlation to measure the association between each chemical and malignancy.

Results:

- Benzene: correlation = 0.3765, p < 0.000001.
- Cadmium: correlation = 0.8849, p < 0.000001.

Both correlations are positive and statistically significant.

Based on this initial analysis, cadmium appears to have a much stronger association with malignancy than benzene.

However, correlation alone does not establish causation. Other variables must be investigated.




## Task 7 — Confounding Analysis

To investigate whether another variable could explain the strong association between cadmium and malignancy, I examined the pollution index.

First, I calculated the Spearman correlations with malignancy:

- Benzene: 0.3765.
- Cadmium: 0.8849.
- Pollution index: 0.8996.
- Age: -0.0415.

I also found an extremely strong correlation between cadmium and pollution index (0.9817).

To investigate further, I divided the observations into four groups according to their pollution index and calculated the chemical correlations with malignancy within each group.

Results:

| Pollution group | Benzene | Cadmium |
|---|---:|---:|
| Low | 0.6909 | 0.3597 |
| Medium-low | 0.7125 | 0.3570 |
| Medium-high | 0.7128 | 0.3224 |
| High | 0.7152 | 0.2564 |

Within every pollution group, benzene has a stronger positive association with malignancy than cadmium.

This suggests that the strong overall association between cadmium and malignancy is largely explained by its relationship with the pollution index.

The stratified results support benzene as the likely causal chemical in the synthetic dataset, while cadmium appears to be a misleading indicator.

However, correlation and stratification alone cannot prove causation.




# Bonus — Category Predictability

I selected the target variable, which indicates whether a patient has heart disease.

Category proportions:

- Healthy (0): 54.13%.
- Heart disease (1): 45.87%.

I calculated Shannon entropy using the formula:

H(X) = -Σ p(x) log₂ p(x)

Results:

- Entropy: 0.9951 bits.
- Maximum entropy: 1.0000 bits.
- Majority-class guessing accuracy: 54.13%.

The entropy is very close to its maximum value, indicating that the two categories are almost equally distributed.

Therefore, the target variable is highly unpredictable using only the category proportions.





# Final Conclusion

In this practical work, I performed a statistical analysis of two datasets using Python, pandas, NumPy, SciPy, and Matplotlib.

For the heart disease dataset, all four continuous variables failed the Shapiro-Wilk normality test at the 0.05 significance level. Therefore, I used non-parametric statistical methods for the group comparison and correlation analysis.

The Mann-Whitney U test showed a statistically significant difference in maximum heart rate between healthy individuals and patients with heart disease. The healthy group had a higher mean maximum heart rate (158.38) than the disease group (139.26).

Spearman's correlation revealed a moderate negative relationship between age and maximum heart rate (-0.3916).

For the synthetic chemical dataset, the initial analysis suggested that cadmium had a much stronger association with malignancy than benzene. However, after dividing observations into pollution groups, benzene showed a stronger association in every group.

This demonstrates why correlation does not necessarily imply causation. The overall cadmium association is strongly influenced by its relationship with the pollution index. The stratified analysis supports benzene as the likely causal chemical in the synthetic dataset, although observational correlations alone cannot establish causation.

Finally, the entropy analysis showed that the heart disease target variable is almost equally distributed between its two categories, with an entropy of 0.9951 bits out of a maximum of 1 bit.

Overall, this practical work demonstrated the importance of choosing appropriate statistical methods, interpreting results carefully, and distinguishing correlation from causation.


# References

1. UCI Machine Learning Repository. Heart Disease Dataset (Cleveland).
   https://archive.ics.uci.edu/dataset/45/heart+disease

2. Chemical exposure and malignancy dataset.
   Synthetic dataset provided on Moodle for Practical Work 3.


