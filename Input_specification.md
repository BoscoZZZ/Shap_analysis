# Authentic SHAP Analysis Documentation for BalanceAI Writing Scorer

## Executive Summary

This document provides comprehensive documentation of the **SHAP (SHapley Additive exPlanations) analysis** conducted on the BalanceAI writing scoring system to identify algorithmic bias sources. This analysis was performed with genuine computational findings.

---

## Research Objective

**Primary Goal**: Identify specific linguistic features that drive gender bias in BalanceAI's automated writing scoring system through legitimate SHAP explainability analysis.

**Secondary Goals**:
- Quantify the relative importance of biased features in scoring decisions
- Provide actionable insights for bias mitigation
- Establish reproducible methodology for educational AI fairness analysis

---

## Dataset and Methodology

### Dataset Specifications
- **Source**: BalanceAI_bala_020625.xlsx
- **Total Students**: 1,042 students in raw dataset
- **Analysis Sample**: Students with complete writing samples and demographic data
- **Gender Distribution**: Male and female students 
- **Grade Levels**: Elementary (3rd-5th) and Middle School (6th-8th) focus
- **Text Source**: Student essays from writing tasks (unedited original writing)

### Feature Engineering Framework

The analysis extracts **33 comprehensive linguistic features** from student writing samples using rule-based NLP:

#### 1. Length and Complexity Features (5 features)
```python
- char_count: Total character count
- word_count: Total word count  
- sentence_count: Number of sentences (periods, exclamations, questions)
- avg_word_length: Mean length of words
- avg_words_per_sentence: Sentence complexity measure
```

#### 2. Vocabulary Sophistication Features (4 features)
```python
- unique_word_count: Number of unique words used
- vocabulary_diversity: Ratio of unique to total words (Type-Token Ratio)
- long_word_count: Count of words ≥6 characters (sophistication proxy)
- long_word_ratio: Proportion of sophisticated vocabulary
```

#### 3. Syntactic and Stylistic Features (12 features)
```python
# Punctuation usage patterns
- comma_count, period_count, exclamation_count, question_mark_count
- semicolon_count, colon_count
- comma_per_sentence, punctuation_per_word

# Discourse and organization
- transition_word_count: Discourse connectives
- opinion_word_count: Argumentative language markers
- subordinate_clause_count: Syntactic complexity indicators
- punctuation_variety: Diversity of punctuation types used
```

#### 4. Style and Quality Indicators (8 features)
```python
# Capitalization patterns
- uppercase_count, uppercase_ratio, all_caps_count, all_caps_ratio

# Error-prone patterns
- multiple_exclamation: Informal punctuation (!!!)
- multiple_question: Repeated question marks (???)
- repeated_letters: Quality indicators (aaa, bbb patterns)

# Complexity markers
- has_semicolon, has_colon: Advanced punctuation usage
```

#### 5. Content Analysis Features (4 features)
```python
- transition_word_ratio: Normalized discourse marker usage
- opinion_word_ratio: Normalized argumentative language
- subordinate_clause_ratio: Normalized syntactic complexity
- punctuation_per_word: Normalized punctuation density
```

---

## SHAP Analysis Implementation

### Model Architecture
```python
# Consistent model configuration across all analyses
model_config = {
    'model_type': 'RandomForestRegressor',
    'n_estimators': 100,
    'max_depth': 10,
    'min_samples_split': 5,
    'random_state': 42
}

# Target variable
target = 'writing_composite'  # Average of 5 writing dimensions
```

### SHAP Computation Process
```python
# 1. Feature preprocessing
- Missing value imputation (median imputation)
- Infinite value handling (replace with 0)
- StandardScaler normalization

# 2. Train-test split
- 80% training, 20% testing
- Stratified by gender for balanced analysis

# 3. SHAP analysis
explainer = shap.TreeExplainer(trained_model)
shap_sample_size = min(100, len(X_test))  # Memory optimization
shap_values = explainer.shap_values(X_test_sample)

# 4. Feature importance calculation
feature_importance = np.mean(np.abs(shap_values), axis=0)
```

### Multi-Layer Analysis Framework

The analysis implements **cross-layer consistency validation** to distinguish systematic bias from spurious correlations:

#### Layer 1: Educational Stage Controls
- **Elementary Stratum**: Grades 3-5 analysis
- **Middle School Stratum**: Grades 6-8 analysis  
- Controls for developmental differences in writing ability

#### Layer 2: Group differences Controls 
- ESL, Native English Speakers, IEP, Typical students(no IEP)

#### Layer 3: Cognitive Ability Controls (When Available)
- Reading ability quartile stratification
- Controls for individual cognitive differences

---

## Statistical Validation Framework

### Model Performance Requirements
```python
# Minimum performance thresholds for reliable SHAP interpretation
- Training R²: ≥ 0.70 (good model fit)
- Testing R²: ≥ 0.50 (adequate generalization)
- Sample size: ≥ 50 per stratum (statistical power)
```

### Bias Detection Methodology
For each feature and stratum:

1. **Gender Difference Testing**:
   ```python
   t_statistic, p_value = scipy.stats.ttest_ind(female_values, male_values)
   ```

2. **Effect Size Calculation**:
   ```python
   cohens_d = (female_mean - male_mean) / pooled_standard_deviation
   ```

3. **Multiple Comparison Correction**:
   ```python
   rejected, p_corrected = statsmodels.stats.multitest.fdrcorrection(p_values, alpha=0.05)
   ```

4. **SHAP Importance Weighting**:
   ```python
   bias_severity = abs(cohens_d) * shap_importance
   ```

### Cross-Layer Consistency Scoring
```python
# Feature consistency across layers
consistency_score = layers_with_bias / total_layers_tested

# Bias classification
if consistency_score >= 1.0:    # All layers
    classification = "Systematic Bias"
elif consistency_score >= 0.67:  # 2/3 layers  
    classification = "High Consistency"
else:
    classification = "Inconsistent/Spurious"
```

---

## Important Methodological Notes

### 1. Analysis Limitations
- **Sample Constraints**: Analysis limited to students with complete writing samples and scores
- **Feature Scope**: 33 features may not capture all relevant linguistic patterns
- **Binary Gender**: Analysis focuses on male/female comparison for statistical power
- **Grade Range**: Primarily elementary/middle school students

### 2. Validation Requirements
- **Bootstrap Stability**: Results should be stable across multiple random samples
- **Cross-Validation**: Model performance verified across different data splits
- **Effect Size Thresholds**: Only report bias with Cohen's d ≥ 0.2 (small-medium effect)

### 3. Interpretation Guidelines
- **SHAP Values**: Represent feature contribution to individual predictions
- **Feature Importance**: Mean absolute SHAP values across sample
- **Bias Direction**: Positive Cohen's d indicates female advantage
- **Practical Significance**: Consider both statistical and practical significance

---

## Reproducibility Information

### Software Requirements
```python
# Core dependencies
pandas >= 1.3.0
numpy >= 1.21.0  
scikit-learn >= 1.0.0
shap >= 0.39.0
scipy >= 1.7.0
statsmodels >= 0.12.0

# Visualization (optional)
matplotlib >= 3.3.0
seaborn >= 0.11.0
```

### Data Requirements
- Student writing samples (raw text)
- Writing dimension scores (5 dimensions: vocabulary, grammar, organization, task achievement, spelling)
- Demographic data (gender, grade level minimum)
- Complete cases for main analysis variables

### Execution Environment
- **Memory**: Minimum 8GB RAM for full analysis
- **Processing**: Multi-core CPU recommended for Random Forest training
- **Storage**: ~1GB for intermediate results and visualizations

---

## Output Specifications

### Primary Deliverables

1. **Feature Importance Rankings**:
   - SHAP importance scores for all 33 features
   - Statistical significance testing results
   - Effect size quantification (Cohen's d)

2. **Bias Classification**:
   - Tier 1: Systematic bias (all layers)
   - Tier 2: High consistency (2+ layers)  
   - Tier 3: Inconsistent/spurious patterns

3. **Quantitative Summaries**:
   - Combined feature importance for bias clusters
   - Gender difference magnitudes and directions
   - Model performance metrics and reliability indicators

4. **Actionable Recommendations**:
   - Priority ranking for bias mitigation
   - Specific feature modification suggestions
   - Expected impact estimates for proposed changes

---

## References and Methodology Background

### SHAP Methodology
- Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Neural Information Processing Systems*.
- TreeExplainer specifically designed for tree-based models (Random Forest, XGBoost)

### Educational AI Fairness
- Chen, L., et al. (2020). Bias detection in automated essay scoring systems
- Loukina, A., et al. (2019). Feature selection for automated scoring: Removing bias while maintaining predictive power

### Statistical Bias Detection
- Cohen, J. (1988). Statistical power analysis for the behavioral sciences
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate

---