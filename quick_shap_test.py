"""
Quick SHAP test to see if we can reproduce the claimed values
"""

import sys
import os
sys.path.append('/Users/guangzhouzhangzhimin/Desktop/BalanceAI_Cloud/AugAnalysis')

from simplified_feature_analysis import SimplifiedFeatureAnalyzer
import pandas as pd
import numpy as np

def quick_shap_test():
    """Run a minimal SHAP analysis to check if values are reproducible"""
    analyzer = SimplifiedFeatureAnalyzer('/Users/guangzhouzhangzhimin/Desktop/BalanceAI_Cloud/BalanceAI_bala_020625.xlsx')
    
    # Get features
    analyzer.create_feature_dataset()
    
    if analyzer.features_df is not None and len(analyzer.features_df) > 100:
        print(f"Running SHAP test on {len(analyzer.features_df)} samples...")
        
        # Run baseline SHAP analysis
        baseline_result = analyzer.run_shap_analysis(analyzer.features_df, 'forensic_test')
        
        if baseline_result and 'shap_results' in baseline_result:
            shap_results = baseline_result['shap_results']
            
            # Sort features by importance
            sorted_features = sorted(shap_results.items(), 
                                   key=lambda x: x[1]['importance'], reverse=True)
            
            print(f"\nTop 10 SHAP feature importance (forensic test):")
            total_importance = sum(stats['importance'] for _, stats in sorted_features)
            
            for i, (feature, stats) in enumerate(sorted_features[:10]):
                importance_pct = (stats['importance'] / total_importance) * 100
                print(f"{i+1:2d}. {feature}: {importance_pct:.2f}% (raw: {stats['importance']:.4f})")
            
            # Check specifically for char_count and word_count
            if 'char_count' in shap_results:
                char_importance = (shap_results['char_count']['importance'] / total_importance) * 100
                print(f"\n🔍 char_count importance: {char_importance:.2f}% (claimed: 21.83%)")
                
            if 'word_count' in shap_results:
                word_importance = (shap_results['word_count']['importance'] / total_importance) * 100
                print(f"🔍 word_count importance: {word_importance:.2f}% (claimed: 16.51%)")
            
            return True
        else:
            print("SHAP analysis failed")
            return False
    else:
        print("Feature dataset creation failed")
        return False

if __name__ == "__main__":
    quick_shap_test()