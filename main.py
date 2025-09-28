from train import load_and_preprocess_data, train_test_split_custom, train_final_model
import json
import joblib

def main():
    print("=== FINAL OPTIMIZED CALORIE PREDICTION MODEL ===\n")
    
    # load data
    X, y, feature_columns = load_and_preprocess_data()
    
    # split data
    X_train, X_test, y_train, y_test = train_test_split_custom(X, y, test_size=0.2, random_state=42)
    print(f"\nTraining samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    
    # training
    model, scaler, history, test_metrics = train_final_model(X_train, X_test, y_train, y_test)
    
    # predictions
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled, verbose=0).flatten()
    
    # save 
    print("\nSaving final optimized model...")
    model.save('calorie_model.keras')
    
    joblib.dump(scaler, ' Average error under 300 calories.scaler.pkl')
    
    with open('mappings.json', 'w') as f:
        json.dump({
            'feature_names': feature_columns
        }, f, indent=2)
    
    print(f"\n=== IMPROVEMENT JOURNEY ===")
    print(f"Original model MAE: ~273 calories")
    print(f"First optimized MAE: 269.2 calories")
    print(f"Final optimized MAE: {test_metrics['mae']:.1f} calories")
    print(f"Total improvement: {273 - test_metrics['mae']:.1f} calories!")
    
    return model, scaler, test_metrics

if __name__ == "__main__":
    main()