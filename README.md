# SHAP Analysis Framework for Writing Quality Assessment

This document summarizes SHAP analysis framework for identifying specific linguistic features and patterns that drive writing quality predictions. The approach provides granular feature attribution by revealing which specific words, phrases, and linguistic patterns influence scoring decisions.


##  Methodology

### 1. **Feature Extraction Framework(33 Linguistic Features)**

Extracts interpretable features:

```python
- char_count, word_count, sentence_count
- avg_word_length, avg_words_per_sentence

- unique_word_count, vocabulary_diversity
- long_word_count (≥6 chars), long_word_ratio

- transition_word_count: ['however', 'therefore', 'furthermore', 'moreover']
- opinion_word_count: ['think', 'believe', 'should', 'important']
- subordinate_clause_count: ['that', 'which', 'who', 'when', 'where']

- punctuation patterns, capitalization usage
- comma_per_sentence, punctuation_variety
```

### 2. **SHAP Implementation for Writing Assessment**

```python
def run_shap_analysis(self, data, target='writing_composite'):
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=42
    )

    # SHAP analysis with memory optimization
    explainer = shap.TreeExplainer(model)
    shap_sample_size = min(100, len(X_test)) 
    shap_values = explainer.shap_values(X_test_sample)

    # Feature importance calculation
    feature_importance = np.mean(np.abs(shap_values), axis=0)

    return feature_importance, shap_values
```

### 3. **Findings**

- `word_count`: 25.58% influence
- `char_count`: 21.64% influence

**Other findins**:
- **Sophisticated vocabulary** (`long_word_count`): 3.74% influence
- **Discourse markers** (`transition_word_ratio`): 0.71% influence

