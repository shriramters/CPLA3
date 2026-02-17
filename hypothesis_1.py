import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # Load processed data
    df = pd.read_csv('processed_data_part2.csv')
    
    # Model 1: Mean RT ~ word freq + word length
    model1 = smf.ols('mean_rt ~ frequency + word_length', data=df).fit()
    
    # Model 2: Mean RT ~ surprisal + word length
    # surprisal is already -log(gpt3 probability)
    model2 = smf.ols('mean_rt ~ surprisal + word_length', data=df).fit()
    
    # Comparison
    print("Model 1 Summary (Frequency):")
    print(model1.summary())
    print("\n" + "="*50 + "\n")
    print("Model 2 Summary (GPT-3 Surprisal):")
    print(model2.summary())
    
    print("\nModel Comparison:")
    print(f"Model 1 R-squared: {model1.rsquared:.4f}, AIC: {model1.aic:.2f}")
    print(f"Model 2 R-squared: {model2.rsquared:.4f}, AIC: {model2.aic:.2f}")
    
    if model2.aic < model1.aic:
        print("\nModel 2 (GPT-3 Surprisal) is the better model (lower AIC).")
    else:
        print("\nModel 1 (Frequency) is the better model (lower AIC).")
        
    # Visualization
    df['pred1'] = model1.predict(df)
    df['pred2'] = model2.predict(df)
    
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    sns.scatterplot(data=df, x='mean_rt', y='pred1', alpha=0.5)
    plt.plot([df['mean_rt'].min(), df['mean_rt'].max()], 
             [df['mean_rt'].min(), df['mean_rt'].max()], 
             color='red', linestyle='--')
    plt.title('Model 1: Actual vs Predicted RT (Freq + Len)')
    plt.xlabel('Actual Mean RT (ms)')
    plt.ylabel('Predicted Mean RT (ms)')
    
    plt.subplot(1, 2, 2)
    sns.scatterplot(data=df, x='mean_rt', y='pred2', alpha=0.5)
    plt.plot([df['mean_rt'].min(), df['mean_rt'].max()], 
             [df['mean_rt'].min(), df['mean_rt'].max()], 
             color='red', linestyle='--')
    plt.title('Model 2: Actual vs Predicted RT (GPT-3 + Len)')
    plt.xlabel('Actual Mean RT (ms)')
    plt.ylabel('Predicted Mean RT (ms)')
    
    plt.tight_layout()
    plt.savefig('hypothesis1_comparison.png')
    print("\nVisualization saved to hypothesis1_comparison.png")

if __name__ == "__main__":
    main()
