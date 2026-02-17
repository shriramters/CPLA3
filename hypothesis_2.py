import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
import nltk

def categorize_words(words):
    """Categorizes a list of words into Content or Function words using POS tagging."""
    tagged = nltk.pos_tag(words, tagset='universal')
    content_tags = {'NOUN', 'VERB', 'ADJ', 'ADV'}
    categories = []
    for word, tag in tagged:
        if tag in content_tags:
            categories.append('content')
        else:
            categories.append('function')
    return categories

def main():
    df = pd.read_csv('processed_data_part2.csv')
    print("Categorizing words into content and function...")
    df['category'] = categorize_words(df['word'].tolist())
    content_df = df[df['category'] == 'content'].copy()
    function_df = df[df['category'] == 'function'].copy()
    print(f"Content words: {len(content_df)}, Function words: {len(function_df)}")
    
    results = []
    # CONTENT MODELS
    print("\nRunning models for Content words...")
    res1 = smf.ols('mean_rt ~ frequency + word_length', data=content_df).fit()
    res2 = smf.ols('mean_rt ~ surprisal + word_length', data=content_df).fit()
    results.append(('Content', 'Frequency', res1.rsquared, res1.aic))
    results.append(('Content', 'GPT-3 Surprisal', res2.rsquared, res2.aic))
    
    # FUNCTION MODELS
    print("Running models for Function words...")
    res3 = smf.ols('mean_rt ~ frequency + word_length', data=function_df).fit()
    res4 = smf.ols('mean_rt ~ surprisal + word_length', data=function_df).fit()
    results.append(('Function', 'Frequency', res3.rsquared, res3.aic))
    results.append(('Function', 'GPT-3 Surprisal', res4.rsquared, res4.aic))
    
    res_df = pd.DataFrame(results, columns=['Category', 'Predictor', 'R-squared', 'AIC'])
    print("\nHypothesis 2 Results Summary:")
    print(res_df.to_string(index=False))
    
    plt.figure(figsize=(14, 10))
    
    # Content models plot
    plt.subplot(2, 2, 1)
    sns.scatterplot(x=content_df['mean_rt'], y=res1.predict(content_df), alpha=0.5)
    plt.title('Content: Freq + Len')
    plt.xlabel('Actual Mean RT (ms)')
    plt.ylabel('Predicted Mean RT (ms)')
    
    plt.subplot(2, 2, 2)
    sns.scatterplot(x=content_df['mean_rt'], y=res2.predict(content_df), alpha=0.5)
    plt.title('Content: GPT-3 + Len')
    plt.xlabel('Actual Mean RT (ms)')
    plt.ylabel('Predicted Mean RT (ms)')
    
    # Function models plot
    plt.subplot(2, 2, 3)
    sns.scatterplot(x=function_df['mean_rt'], y=res3.predict(function_df), alpha=0.5)
    plt.title('Function: Freq + Len')
    plt.xlabel('Actual Mean RT (ms)')
    plt.ylabel('Predicted Mean RT (ms)')
    
    plt.subplot(2, 2, 4)
    sns.scatterplot(x=function_df['mean_rt'], y=res4.predict(function_df), alpha=0.5)
    plt.title('Function: GPT-3 + Len')
    plt.xlabel('Actual Mean RT (ms)')
    plt.ylabel('Predicted Mean RT (ms)')
    
    plt.tight_layout()
    plt.savefig('hypothesis2_comparison.png')
    print("\nVisualization saved to hypothesis2_comparison.png")

if __name__ == "__main__":
    main()
