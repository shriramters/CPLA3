import pandas as pd
from nltk.stem import WordNetLemmatizer
import statsmodels.formula.api as smf
from scipy import stats

def main():
    df = pd.read_csv('processed_data_part2.csv')
    df['word_lower'] = df['word'].str.lower()
    lemmatizer = WordNetLemmatizer()
    
    # Lemmatize
    df['lemma'] = df['word_lower'].apply(lambda x: lemmatizer.lemmatize(x))
    
    # Aggregate Lemma stats
    # frequency: sum of surface frequencies
    # mean_rt: mean of surface mean_rts
    lemma_stats = df.groupby('lemma').agg({
        'frequency': 'sum',
        'mean_rt': 'mean'
    }).reset_index().rename(columns={'frequency': 'lemma_frequency', 'mean_rt': 'lemma_mean_rt'})
    
    df = pd.merge(df, lemma_stats, on='lemma')
    df['lemma_length'] = df['lemma'].apply(len)
    
    # Hypothesis 1: Root vs Surface frequency
    print("\nTesting Hypothesis 1: Root vs Surface frequency...")
    model_surface = smf.ols('mean_rt ~ frequency + word_length', data=df).fit()
    model_lemma = smf.ols('mean_rt ~ lemma_frequency + lemma_length', data=df).fit()
    
    print(f"Surface Model R-squared: {model_surface.rsquared:.4f}, AIC: {model_surface.aic:.2f}")
    print(f"Lemma Model R-squared: {model_lemma.rsquared:.4f}, AIC: {model_lemma.aic:.2f}")
    
    # Hypothesis 2: Pseudo vs Regular affixes
    pseudo_words = ['corner', 'summer', 'silver', 'brother', 'mother']
    regular_words = ['higher', 'longer', 'smaller', 'better', 'teacher']
    
    pseudo_df = df[df['word_lower'].isin(pseudo_words)].drop_duplicates(subset=['word_lower'])
    regular_df = df[df['word_lower'].isin(regular_words)].drop_duplicates(subset=['word_lower'])
    
    print("\nSelected Words for Hypothesis 2:")
    print("Pseudo-affixed:", pseudo_df[['word', 'mean_rt', 'frequency', 'word_length']].to_string(index=False))
    print("\nRegular-affixed:", regular_df[['word', 'mean_rt', 'frequency', 'word_length']].to_string(index=False))
    
    t_stat, p_val = stats.ttest_ind(pseudo_df['mean_rt'], regular_df['mean_rt'])
    print(f"\nGroup Comparison:")
    print(f"Pseudo Mean RT: {pseudo_df['mean_rt'].mean():.2f} ms")
    print(f"Regular Mean RT: {regular_df['mean_rt'].mean():.2f} ms")
    print(f"T-statistic: {t_stat:.3f}, P-value: {p_val:.4f}")
    
    df.to_csv('fobs_data.csv', index=False)

if __name__ == "__main__":
    main()
