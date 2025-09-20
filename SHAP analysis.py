"""
Real Feature Analysis for BalanceAI Writing Scorer
Extracts linguistic features without complex dependencies and performs SHAP analysis
to identify specific sources of algorithmic bias.
"""

import pandas as pd
import numpy as np
import re
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy import stats
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import fdrcorrection
import warnings
warnings.filterwarnings('ignore')

class SimplifiedFeatureAnalyzer:
    
    def __init__(self, data_path='../BalanceAI_bala_020625.xlsx'):
        """Initialize with BalanceAI dataset"""
        print("🔍 SIMPLIFIED REAL FEATURE-LEVEL BIAS ANALYSIS")
        print("="*55)
        
        self.df = pd.read_excel(data_path)
        self.writing_scores = ['overall_voc', 'overall_gra', 'overall_org', 'overall_tas', 'overall_spe']
        
        # Focus on main writing task with most data
        self.text_column = 'writingTask1beforeEdit'
        self.analysis_df = None
        self.features_df = None
        self.shap_results = {}
        
        # SHAP model configuration for consistency
        self.model_config = {
            'n_estimators': 100,
            'max_depth': 10,
            'min_samples_split': 5,
            'random_state': 42
        }
        
    def extract_simple_features(self, text):
        """Extract linguistic features using simple string operations"""
        
        if pd.isna(text) or text == '':
            return {}
        
        text = str(text)
        
        # Basic text statistics
        features = {}
        
        # 1. LENGTH FEATURES
        features['char_count'] = len(text)
        features['word_count'] = len(text.split())
        
        # Sentence count (approximate using periods, exclamations, questions)
        sentence_endings = text.count('.') + text.count('!') + text.count('?')
        features['sentence_count'] = max(1, sentence_endings)  # At least 1 sentence
        
        # Average lengths
        words = text.split()
        features['avg_word_length'] = np.mean([len(word.strip('.,!?;:')) for word in words]) if words else 0
        features['avg_words_per_sentence'] = features['word_count'] / features['sentence_count']
        
        # 2. VOCABULARY FEATURES
        # Clean words (remove punctuation)
        clean_words = [re.sub(r'[^a-zA-Z]', '', word).lower() for word in words]
        clean_words = [word for word in clean_words if word]  # Remove empty strings
        
        unique_words = set(clean_words)
        features['vocabulary_diversity'] = len(unique_words) / len(clean_words) if clean_words else 0
        features['unique_word_count'] = len(unique_words)
        
        # Sophisticated vocabulary (long words)
        long_words = [word for word in clean_words if len(word) >= 6]
        features['long_word_count'] = len(long_words)
        features['long_word_ratio'] = len(long_words) / len(clean_words) if clean_words else 0
        
        # 3. PUNCTUATION FEATURES
        features['comma_count'] = text.count(',')
        features['semicolon_count'] = text.count(';')
        features['question_mark_count'] = text.count('?')
        features['exclamation_count'] = text.count('!')
        features['period_count'] = text.count('.')
        features['colon_count'] = text.count(':')
        
        # Punctuation ratios
        features['comma_per_sentence'] = features['comma_count'] / features['sentence_count']
        features['punctuation_per_word'] = (features['comma_count'] + features['period_count'] + 
                                          features['exclamation_count'] + features['question_mark_count']) / features['word_count'] if features['word_count'] > 0 else 0
        
        # 4. STYLE FEATURES
        # Capitalization
        features['uppercase_count'] = sum(1 for char in text if char.isupper())
        features['uppercase_ratio'] = features['uppercase_count'] / len(text) if text else 0
        
        # All caps words
        all_caps_words = [word for word in words if word.isupper() and len(word) > 1]
        features['all_caps_count'] = len(all_caps_words)
        features['all_caps_ratio'] = len(all_caps_words) / len(words) if words else 0
        
        # 5. DISCOURSE FEATURES (simple keyword counting)
        text_lower = text.lower()
        
        # Transition words
        transitions = ['however', 'therefore', 'furthermore', 'moreover', 'also', 'additionally',
                      'first', 'second', 'third', 'finally', 'in conclusion', 'because', 'although',
                      'while', 'since', 'thus', 'hence', 'consequently']
        
        features['transition_word_count'] = sum(1 for trans in transitions if trans in text_lower)
        features['transition_word_ratio'] = features['transition_word_count'] / features['word_count'] if features['word_count'] > 0 else 0
        
        # Opinion/argument words
        opinion_words = ['think', 'believe', 'opinion', 'should', 'must', 'important', 'good', 'bad',
                        'better', 'worse', 'best', 'worst', 'agree', 'disagree']
        
        features['opinion_word_count'] = sum(1 for word in opinion_words if word in text_lower)
        features['opinion_word_ratio'] = features['opinion_word_count'] / features['word_count'] if features['word_count'] > 0 else 0
        
        # 6. ERROR-PRONE FEATURES
        # Multiple punctuation (informal style)
        features['multiple_exclamation'] = len(re.findall(r'!{2,}', text))
        features['multiple_question'] = len(re.findall(r'\?{2,}', text))
        
        # Repetitive patterns
        features['repeated_letters'] = len(re.findall(r'([a-zA-Z])\1{2,}', text))  # aaa, bbb, etc.
        
        # 7. COMPLEXITY FEATURES
        # Subordinate clauses (approximate with 'that', 'which', 'who', 'when', 'where')
        subordinate_markers = ['that', 'which', 'who', 'when', 'where', 'whose', 'whom']
        features['subordinate_clause_count'] = sum(1 for marker in subordinate_markers if f' {marker} ' in text_lower)
        features['subordinate_clause_ratio'] = features['subordinate_clause_count'] / features['sentence_count']
        
        # Complex punctuation usage
        features['has_semicolon'] = 1 if features['semicolon_count'] > 0 else 0
        features['has_colon'] = 1 if features['colon_count'] > 0 else 0
        features['punctuation_variety'] = len(set(char for char in text if char in '.,;:!?'))
        
        return features
    
    def create_feature_dataset(self):
        """Extract features from all writing samples"""
        
        print(f"Extracting features from {self.text_column}...")
        
        # Filter to analysis subset (male/female only)
        self.analysis_df = self.df[self.df['gender'].isin(['male', 'female'])].copy()
        
        # Get texts with writing scores
        text_data = self.analysis_df.dropna(subset=[self.text_column] + self.writing_scores)
        
        print(f"   Students with both text and scores: {len(text_data)}")
        print(f"   Gender distribution: {text_data['gender'].value_counts().to_dict()}")
        
        # Extract features for each text
        print("   Extracting linguistic features...")
        feature_list = []
        valid_indices = []
        
        for idx, row in text_data.iterrows():
            text = row[self.text_column]
            features = self.extract_simple_features(text)
            
            if features and features.get('word_count', 0) > 10:  # Minimum quality threshold
                feature_list.append(features)
                valid_indices.append(idx)
        
        print(f"   Valid feature extractions: {len(feature_list)}")
        
        # Create features dataframe
        self.features_df = pd.DataFrame(feature_list, index=valid_indices)
        
        # Add demographic and score data
        for col in ['gender'] + self.writing_scores:
            self.features_df[col] = self.analysis_df.loc[valid_indices, col]
        
        # Create writing composite
        self.features_df['writing_composite'] = self.features_df[self.writing_scores].mean(axis=1)
        
        # Add stratification variables
        for idx in valid_indices:
            if idx in self.analysis_df.index:
                grade = self.analysis_df.loc[idx, 'grade']
                if not pd.isna(grade):
                    if grade <= 5:
                        stage = 'elementary'
                    elif grade <= 8:
                        stage = 'middle'
                    else:
                        stage = 'high'
                    self.features_df.loc[idx, 'educational_stage'] = stage
        
        print(f"   Final feature dataset: {self.features_df.shape}")
        print(f"   Feature columns: {len([col for col in self.features_df.columns if col not in ['gender'] + 
            self.writing_scores + ['writing_composite', 'educational_stage']])}")
        
        return self.features_df
    
    def run_shap_analysis(self, stratum_data, stratum_name, target_score='writing_composite'):
        """Run SHAP analysis on a data stratum"""
        
        print(f"\\n SHAP Analysis: {stratum_name}")
        print("-" * 35)
        
        print(f"   Sample size: {len(stratum_data)}")
        
        if len(stratum_data) < 50:
            print("Insufficient sample size for reliable SHAP analysis")
            return None
        
        # Prepare feature matrix
        feature_cols = [col for col in stratum_data.columns 
                       if col not in ['gender'] + self.writing_scores + ['writing_composite', 'educational_stage']]
        
        X = stratum_data[feature_cols]
        y = stratum_data[target_score]
        
        print(f"   Features: {len(feature_cols)}")
        
        # Handle missing values and infinite values
        X = X.fillna(X.median())
        X = X.replace([np.inf, -np.inf], 0)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train model
        model = RandomForestRegressor(**self.model_config)
        model.fit(X_train_scaled, y_train)
        
        # Model performance
        train_score = model.score(X_train_scaled, y_train)
        test_score = model.score(X_test_scaled, y_test)
        print(f"   Model R²: Train={train_score:.3f}, Test={test_score:.3f}")
        
        if test_score < 0.1:
            print("Poor model performance - SHAP results may be unreliable")
        
        # SHAP analysis
        print("   Computing SHAP values...")
        
        explainer = shap.TreeExplainer(model)
        
        # Use a sample for SHAP to avoid memory issues
        shap_sample_size = min(100, len(X_test_scaled))
        shap_sample_indices = np.random.choice(len(X_test_scaled), shap_sample_size, replace=False)
        X_shap = X_test_scaled[shap_sample_indices]
        
        shap_values = explainer.shap_values(X_shap)
        
        # Feature importance
        feature_importance = np.mean(np.abs(shap_values), axis=0)
        
        # Create results
        shap_results = {}
        for i, feature in enumerate(feature_cols):
            shap_results[feature] = {
                'importance': feature_importance[i],
                'mean_shap': np.mean(shap_values[:, i])
            }
        
        # Sort by importance
        sorted_features = sorted(shap_results.items(), key=lambda x: x[1]['importance'], reverse=True)
        
        print(f"   Top 10 most important features:")
        for feature, stats in sorted_features[:10]:
            print(f"      {feature}: importance={stats['importance']:.4f}")
        
        return {
            'shap_results': shap_results,
            'model_performance': {'train_r2': train_score, 'test_r2': test_score},
            'sample_size': len(stratum_data),
            'feature_count': len(feature_cols)
        }
    
    def analyze_gender_bias_in_features(self, shap_analysis_result, stratum_data, stratum_name):
        """Identify which features contribute to gender bias"""
        
        if shap_analysis_result is None:
            return None
        
        print(f"\\n Gender Bias Analysis: {stratum_name}")
        print("-" * 40)
        
        males = stratum_data[stratum_data['gender'] == 'male']
        females = stratum_data[stratum_data['gender'] == 'female']
        
        print(f"   Sample: {len(males)}M, {len(females)}F")
        
        if len(males) < 15 or len(females) < 15:
            print("Insufficient sample size for reliable bias analysis")
            return None
        
        # Analyze feature differences by gender
        feature_cols = [col for col in stratum_data.columns 
                       if col not in ['gender'] + self.writing_scores + ['writing_composite', 'educational_stage']]
        
        biased_features = {}
        p_values = []
        
        for feature in feature_cols:
            male_values = males[feature].dropna()
            female_values = females[feature].dropna()
            
            if len(male_values) < 5 or len(female_values) < 5:
                continue
            
            # Statistical test for gender difference
            t_stat, p_value = ttest_ind(female_values, male_values)
            
            # Effect size
            pooled_std = np.sqrt(((len(male_values) - 1) * male_values.var() + 
                                (len(female_values) - 1) * female_values.var()) / 
                               (len(male_values) + len(female_values) - 2))
            
            if pooled_std > 0:
                cohens_d = (female_values.mean() - male_values.mean()) / pooled_std
            else:
                cohens_d = 0
            
            # Get SHAP importance
            shap_importance = shap_analysis_result['shap_results'].get(feature, {}).get('importance', 0)
            
            biased_features[feature] = {
                'female_mean': female_values.mean(),
                'male_mean': male_values.mean(),
                'difference': female_values.mean() - male_values.mean(),
                'cohens_d': cohens_d,
                'p_value': p_value,
                'shap_importance': shap_importance
            }
            
            p_values.append(p_value)
        
        # Apply FDR correction
        if p_values:
            rejected, p_corrected = fdrcorrection(p_values, alpha=0.05)
            
            feature_names = list(biased_features.keys())
            for i, feature in enumerate(feature_names):
                biased_features[feature]['p_corrected'] = p_corrected[i]
                biased_features[feature]['significant'] = rejected[i]
        
        # Identify problematic features (significant bias + meaningful effect + SHAP importance)
        problematic_features = {}
        for feature, stats in biased_features.items():
            if (stats.get('significant', False) and 
                abs(stats['cohens_d']) > 0.2 and  # Small-medium effect size
                stats.get('shap_importance', 0) > 0.005):  # Meaningful SHAP importance
                
                problematic_features[feature] = stats
        
        # Sort by bias strength (effect size * SHAP importance)
        sorted_problematic = sorted(
            problematic_features.items(),
            key=lambda x: abs(x[1]['cohens_d']) * x[1]['shap_importance'],
            reverse=True
        )
        
        print(f"   Features with significant gender differences: {sum(1 for stats in biased_features.values() if stats.get('significant', False))}")
        print(f"   Problematic features (bias + importance): {len(problematic_features)}")
        
        if sorted_problematic:
            print(f"\\n   Top biased features:")
            for feature, stats in sorted_problematic[:8]:
                direction = "favors females" if stats['cohens_d'] > 0 else "favors males"
                print(f"        {feature}: {direction}")
                print(f"         Effect size d={stats['cohens_d']:.3f}, p={stats['p_corrected']:.4f}")
                print(f"         SHAP importance={stats['shap_importance']:.4f}")
                print(f"         Female avg={stats['female_mean']:.3f}, Male avg={stats['male_mean']:.3f}")
        
        return {
            'all_features': biased_features,
            'problematic_features': problematic_features,
            'top_biased': sorted_problematic[:10]
        }
    
    def run_complete_analysis(self):
        """Run complete feature-level bias analysis"""
        
        print("COMPLETE FEATURE-LEVEL BIAS ANALYSIS")
        print("="*50)
        
        # Create feature dataset
        self.create_feature_dataset()
        
        if self.features_df is None or len(self.features_df) < 100:
            print("Insufficient feature data for analysis")
            return None
        
        print(f"\\n Analysis Dataset: {len(self.features_df)} students")
        print(f"   Gender: {self.features_df['gender'].value_counts().to_dict()}")
        print(f"   Educational stages: {self.features_df['educational_stage'].value_counts().to_dict()}")
        
        # Run analyses across layers
        results = {}
        
        # Layer 1: Baseline
        print("\\n" + "="*60)
        print("LAYER 1: BASELINE ANALYSIS")
        baseline_shap = self.run_shap_analysis(self.features_df, 'baseline')
        baseline_bias = self.analyze_gender_bias_in_features(baseline_shap, self.features_df, 'baseline')
        results['baseline'] = {'shap': baseline_shap, 'bias': baseline_bias}
        
        # Layer 2: Educational stage controls
        print("\\n" + "="*60)
        print("LAYER 2: EDUCATIONAL STAGE CONTROLS")
        for stage in ['elementary', 'middle']:
            stage_data = self.features_df[self.features_df['educational_stage'] == stage]
            if len(stage_data) >= 80:  # Need reasonable sample
                stage_shap = self.run_shap_analysis(stage_data, f'{stage}_stage')
                stage_bias = self.analyze_gender_bias_in_features(stage_shap, stage_data, f'{stage}_stage')
                results[f'{stage}_stage'] = {'shap': stage_shap, 'bias': stage_bias}
        
        # Analyze cross-layer consistency
        print("\\n" + "="*60)
        print("CROSS-LAYER CONSISTENCY ANALYSIS")
        consistent_bias = self.find_consistent_bias_features(results)
        
        # Generate recommendations
        print("\\n" + "="*60)
        print(" ACTIONABLE RECOMMENDATIONS")
        recommendations = self.generate_recommendations(consistent_bias, results)
        
        # Final summary
        print("\\n" + "="*60)
        print(" FEATURE-LEVEL ANALYSIS COMPLETE")
        self.print_final_summary(consistent_bias, recommendations)
        
        return {
            'layer_results': results,
            'consistent_bias': consistent_bias,
            'recommendations': recommendations
        }
    
    def find_consistent_bias_features(self, layer_results):
        """Find features biased across multiple layers"""
        
        # Collect problematic features from all layers
        all_problematic = {}
        
        for layer_name, layer_data in layer_results.items():
            if layer_data['bias'] and 'problematic_features' in layer_data['bias']:
                for feature, stats in layer_data['bias']['problematic_features'].items():
                    if feature not in all_problematic:
                        all_problematic[feature] = []
                    all_problematic[feature].append({
                        'layer': layer_name,
                        'effect_size': stats['cohens_d'],
                        'shap_importance': stats['shap_importance'],
                        'p_value': stats['p_corrected']
                    })
        
        # Find consistently biased features
        consistent_bias = {}
        for feature, evidence_list in all_problematic.items():
            if len(evidence_list) >= 2:  # Appears in multiple layers
                consistent_bias[feature] = {
                    'evidence_count': len(evidence_list),
                    'layers': [e['layer'] for e in evidence_list],
                    'mean_effect_size': np.mean([abs(e['effect_size']) for e in evidence_list]),
                    'mean_importance': np.mean([e['shap_importance'] for e in evidence_list]),
                    'evidence_details': evidence_list
                }
        
        # Sort by strength of evidence
        sorted_consistent = sorted(
            consistent_bias.items(),
            key=lambda x: x[1]['evidence_count'] * x[1]['mean_effect_size'] * x[1]['mean_importance'],
            reverse=True
        )
        
        print(f"Features with cross-layer bias evidence: {len(consistent_bias)}")
        
        if sorted_consistent:
            print("\\n MOST PROBLEMATIC FEATURES:")
            for feature, stats in sorted_consistent[:8]:
                layers = ', '.join(stats['layers'])
                print(f"\\n {feature}:")
                print(f"   Evidence in {stats['evidence_count']} layers: {layers}")
                print(f"   Mean effect size: {stats['mean_effect_size']:.3f}")
                print(f"   Mean SHAP importance: {stats['mean_importance']:.4f}")
        
        return consistent_bias
    
    def generate_recommendations(self, consistent_bias, layer_results):
        """Generate actionable recommendations"""
        
        recommendations = []
        
        if not consistent_bias:
            recommendations.append({
                'priority': 'LOW',
                'action': 'Continue monitoring - no consistent bias patterns detected'
            })
            return recommendations
        
        # High priority: Most consistent biased features
        top_biased = sorted(consistent_bias.items(), 
                          key=lambda x: x[1]['evidence_count'] * x[1]['mean_effect_size'],
                          reverse=True)[:5]
        
        if top_biased:
            feature_names = [item[0] for item in top_biased]
            recommendations.append({
                'priority': 'HIGH',
                'category': 'Feature Modification',
                'action': f'Remove or reweight these consistently biased features: {", ".join(feature_names)}',
                'details': 'These features show persistent bias across educational stages'
            })
        
        # Specific feature recommendations
        feature_fixes = {
            'word_count': 'Normalize by prompt requirements instead of using raw counts',
            'avg_word_length': 'Use grade-normed vocabulary complexity metrics', 
            'transition_word_count': 'Account for different valid organizational styles',
            'opinion_word_count': 'Consider genre-specific expectations for argumentative writing',
            'comma_count': 'Normalize punctuation metrics by text length',
            'uppercase_ratio': 'May reflect enthusiasm vs. poor mechanics - needs context'
        }
        
        for feature_name, _ in top_biased:
            if feature_name in feature_fixes:
                recommendations.append({
                    'priority': 'MEDIUM',
                    'category': 'Feature Engineering',
                    'action': f'{feature_name}: {feature_fixes[feature_name]}',
                    'details': f'Targeted fix for biased feature: {feature_name}'
                })
        
        # General recommendations
        recommendations.append({
            'priority': 'HIGH',
            'category': 'Monitoring',
            'action': 'Implement continuous bias monitoring for identified features',
            'details': 'Set alerts when bias exceeds d=0.2 threshold'
        })
        
        return recommendations
    
    def print_final_summary(self, consistent_bias, recommendations):
        """Print final analysis summary"""
        
        print("\\n FINAL SUMMARY:")
        print(f"   Consistently biased features: {len(consistent_bias)}")
        print(f"   High priority recommendations: {len([r for r in recommendations if r.get('priority') == 'HIGH'])}")
        
        if consistent_bias:
            print("\\n ACTION REQUIRED:")
            for rec in recommendations:
                if rec.get('priority') == 'HIGH':
                    print(f"   • {rec['action']}")
        else:
            print("\\n No systematic feature-level bias detected")

# Usage
if __name__ == "__main__":
    analyzer = SimplifiedFeatureAnalyzer()
    results = analyzer.run_complete_analysis()