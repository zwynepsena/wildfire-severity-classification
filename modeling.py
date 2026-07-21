import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import LabelEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_curve, auc, ConfusionMatrixDisplay
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight

def main():
    os.makedirs('results', exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    train = pd.read_csv('train_processed.csv')
    test = pd.read_csv('test_processed.csv')
    
    X_train = train.drop(columns=['frp_category'])
    y_train_raw = train['frp_category']
    
    X_test = test.drop(columns=['frp_category'])
    y_test_raw = test['frp_category']
    
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw)
    y_test = le.transform(y_test_raw)
    
    high_idx = list(le.classes_).index('High')
    
    models = {
        'Dummy': DummyClassifier(strategy='most_frequent', random_state=42),
        'LogReg Balanced': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced', solver='saga', n_jobs=-1),
        'Lasso': LogisticRegression(penalty='l1', solver='saga', max_iter=1000, random_state=42, class_weight='balanced', n_jobs=-1),
        'RF': RandomForestClassifier(n_estimators=100, random_state=42),
        'ExtraTrees': ExtraTreesClassifier(n_estimators=100, random_state=42),
        'LGBM': LGBMClassifier(n_estimators=100, random_state=42, verbose=-1),
        'XGB': XGBClassifier(n_estimators=100, random_state=42, eval_metric='mlogloss'),
        'XGB Balanced': XGBClassifier(n_estimators=100, random_state=42, eval_metric='mlogloss'),
        'Decision Tree': DecisionTreeClassifier(random_state=42, class_weight='balanced'),
        'SVM': LinearSVC(max_iter=2000, random_state=42, class_weight='balanced'),
        'Ridge Classifier': RidgeClassifier(),
        'CatBoost': CatBoostClassifier(iterations=100, random_seed=42, verbose=0, auto_class_weights='Balanced'),
        'MLP Neural Network': MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)
    }
    
    weights = compute_sample_weight('balanced', y_train)
    summary = []
    roc_data = {}
    cm_data = {}
    importances_data = {}
    
    for name, model in models.items():
        if name == 'XGB Balanced':
            getattr(model, 'fit')(X_train, y_train, sample_weight=weights)
        else:
            model.fit(X_train, y_train)
            
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        per_class_f1 = f1_score(y_test, y_pred, average=None, labels=list(range(len(le.classes_))))
        high_f1 = per_class_f1[high_idx]
        
        summary.append((name, acc, macro_f1, high_f1))
        
        print(f"--- {name} ---")
        print(f"Accuracy: {acc:.4f}")
        print("Classification Report:")
        print(classification_report(y_test, y_pred, target_names=le.classes_))
        
        cm = confusion_matrix(y_test, y_pred)
        cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
        print("Confusion Matrix:")
        print(cm_df)
        print("\n")
        
        if name in ['RF', 'XGB', 'CatBoost', 'Decision Tree']:
            importances = model.feature_importances_
            importances_data[name] = importances
            indices = np.argsort(importances)[::-1][:20]
            
            plt.figure(figsize=(10, 8))
            sns.barplot(x=importances[indices], y=X_train.columns[indices])
            plt.title(f'Top 20 Feature Importances ({name})')
            plt.tight_layout()
            if name == 'RF':
                filename = 'rf_importance.png'
            elif name == 'XGB':
                filename = 'xgb_importance.png'
            elif name == 'CatBoost':
                filename = 'catboost_importance.png'
            elif name == 'Decision Tree':
                filename = 'decision_tree_importance.png'
            else:
                filename = f"{name.lower().replace(' ', '_')}_importance.png"
            plt.savefig(f'results/{filename}')
            plt.close()
            
        if hasattr(model, 'predict_proba'):
            roc_data[name] = model.predict_proba(X_test)
        elif hasattr(model, 'decision_function'):
            roc_data[name] = model.decision_function(X_test)
            
        cm_data[name] = cm

    # Plot multi-class ROC curves
    plt.figure(figsize=(10, 8))
    y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
    n_classes = y_test_bin.shape[1]
    
    for name, y_proba in list(roc_data.items()):
        try:
            if y_proba is None:
                continue
            if len(y_proba.shape) != 2 or y_proba.shape[1] != n_classes:
                print(f"Warning: ROC curve skipped for {name} due to unexpected output shape: {y_proba.shape if hasattr(y_proba, 'shape') else 'no shape'}")
                continue
                
            fpr_dict = dict()
            tpr_dict = dict()
            for i in range(n_classes):
                fpr_dict[i], tpr_dict[i], _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
            
            all_fpr = np.unique(np.concatenate([fpr_dict[i] for i in range(n_classes)]))
            mean_tpr = np.zeros_like(all_fpr)
            for i in range(n_classes):
                mean_tpr += np.interp(all_fpr, fpr_dict[i], tpr_dict[i])
            mean_tpr /= n_classes
            
            macro_auc = auc(all_fpr, mean_tpr)
            plt.plot(all_fpr, mean_tpr, label=f'{name} (AUC = {macro_auc:.4f})')
        except Exception as e:
            print(f"Warning: Error plotting ROC curve for {name}: {e}")
        
    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Multi-class ROC (Macro-average One-vs-Rest)')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig('results/roc_curves.png')
    plt.close()

    # Side-by-side feature importance (2x2 grid for 4 models)
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes_flat = axes.flatten()
    for ax, name in zip(axes_flat, ['RF', 'XGB', 'CatBoost', 'Decision Tree']):
        importances = importances_data[name]
        indices = np.argsort(importances)[::-1][:15]
        sns.barplot(x=importances[indices], y=X_train.columns[indices], ax=ax)
        ax.set_title(f'Top 15 Feature Importances ({name})')
    plt.tight_layout()
    plt.savefig('results/feature_importance_comparison.png')
    plt.close()

    # Determine top 5 models by Macro F1 score
    top_5_models = sorted(summary, key=lambda x: x[2], reverse=True)[:5]

    # Confusion matrices for Top 5 models
    fig, axes = plt.subplots(1, 5, figsize=(25, 5))
    for ax, (name, acc, macro_f1, high_f1) in zip(axes, top_5_models):
        cm = cm_data[name]
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
        disp.plot(ax=ax, cmap='Blues', colorbar=False)
        ax.set_title(f'{name} Confusion Matrix')
        ax.grid(False)
    plt.tight_layout()
    plt.savefig('results/confusion_matrices.png')
    plt.close()

    # Save a bar chart comparing Macro F1 scores across all models to results/model_comparison.png
    summary_df = pd.DataFrame(summary, columns=['Model', 'Accuracy', 'Macro F1', 'High F1'])
    summary_df_sorted = summary_df.sort_values(by='Macro F1', ascending=False)
    
    plt.figure(figsize=(12, 6))
    sns.barplot(data=summary_df_sorted, x='Macro F1', y='Model', palette='viridis', hue='Model', legend=False)
    plt.title('Model Comparison - Macro F1 Score (Sorted Descending)', fontsize=14, fontweight='bold')
    plt.xlabel('Macro F1 Score', fontsize=12)
    plt.ylabel('Model', fontsize=12)
    
    for index, value in enumerate(summary_df_sorted['Macro F1']):
        plt.text(value + 0.01, index, f'{value:.4f}', va='center', fontsize=10, fontweight='semibold')
        
    plt.xlim(0, 1.05)
    plt.tight_layout()
    plt.savefig('results/model_comparison.png')
    plt.close()

    print(f"{'Model':<20} | {'Accuracy':<8} | {'Macro F1':<8} | {'High F1':<8}")
    print("-" * 53)
    for name, acc, macro_f1, high_f1 in summary:
        print(f"{name:<20} | {acc:<8.4f} | {macro_f1:<8.4f} | {high_f1:<8.4f}")
        
    # Save the summary table as results/model_summary.csv
    summary_df.to_csv('results/model_summary.csv', index=False)
    print("\nModel summary saved to results/model_summary.csv")

def run_pycaret_comparison():
    from pycaret.classification import setup, compare_models, pull
    
    print("\n=== Running PyCaret Comparison ===")
    train_df = pd.read_csv('train_processed.csv')
    
    print("Setting up PyCaret...")
    setup(data=train_df, target='frp_category', session_id=42, verbose=False)
    
    print("Comparing models using cross-validation...")
    compare_models(verbose=False)
    
    comparison_df = pull()
    print("\nPyCaret CV Comparison Results:")
    print(comparison_df)
    
    os.makedirs('results', exist_ok=True)
    comparison_df.to_csv('results/pycaret_cv_comparison.csv', index=False)
    print("PyCaret comparison results saved to results/pycaret_cv_comparison.csv")
    
    print("\nWARNING: PyCaret uses random CV, scores may be inflated vs temporal test")

if __name__ == "__main__":
    main()

