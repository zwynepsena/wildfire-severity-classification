import pandas as pd
from pycaret.classification import setup, compare_models, pull, predict_model
from sklearn.metrics import accuracy_score, classification_report

def main():
    train_df = pd.read_csv('train_processed.csv')
    test_df = pd.read_csv('test_processed.csv')

    print("Setting up PyCaret...")
    setup(data=train_df, target='frp_category', session_id=42, verbose=False)

    print("Comparing models...")
    best_models = compare_models(n_select=5, verbose=False)
    
    print("\nTop 5 Models Comparison:")
    print(pull())

    best_model = best_models[0]
    print(f"\nBest Model: {best_model.__class__.__name__}")

    print("Generating predictions on test set...")
    predictions = predict_model(best_model, data=test_df, verbose=False)
    
    y_true = predictions['frp_category']
    y_pred = predictions['prediction_label']
    
    acc = accuracy_score(y_true, y_pred)
    print(f"\nAccuracy on Test Set: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))

if __name__ == "__main__":
    main()
