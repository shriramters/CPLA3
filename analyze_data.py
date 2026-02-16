import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
print("Loading data...")
rt_df = pd.read_csv('naturalstories_corpus/naturalstories_RTS/processed_RTs.tsv', sep='\t')
freq_df = pd.read_csv('naturalstories_corpus/freqs/freqs-1.tsv', sep='\t', header=None)

# Filter frequency data: only 'word' tokens and keep relevant columns
# as per README, Structure is : Col 2 is the word, Col 3 is the frequency
freq_df = freq_df[freq_df[0].str.contains(r'\.word$')].copy()
freq_df = freq_df.rename(columns={2: 'word', 3: 'frequency'})
freq_df = freq_df[['word', 'frequency']]
# Remove duplicate words by taking the first occurrence
freq_df = freq_df.drop_duplicates(subset=['word'])

# Mean RT
print("Calculating mean RT per word...")
mean_rt_per_word = rt_df.groupby('word')['RT'].mean().reset_index()
mean_rt_per_word = mean_rt_per_word.rename(columns={'RT': 'mean_rt'})

# Calculate word length
print("Merging data and calculating word length...")
mean_rt_per_word['word'] = mean_rt_per_word['word'].astype(str)
freq_df['word'] = freq_df['word'].astype(str)

# Merge the dataframes
merged_df = pd.merge(mean_rt_per_word, freq_df, on='word', how='inner')

# Calculate word length
merged_df['word_length'] = merged_df['word'].apply(len)

# Plots
print("Generating plots...")
# Plot 1: Word Length vs. Mean RT
plt.figure(figsize=(10, 6))
sns.scatterplot(data=merged_df, x='word_length', y='mean_rt', alpha=0.6)
plt.title('Word Length vs. Mean Reading Time')
plt.xlabel('Word Length (characters)')
plt.ylabel('Mean Reading Time (ms)')
plt.savefig('word_length_vs_mean_rt.png')
plt.close()

# Plot 2: Word Frequency vs. Mean RT
plt.figure(figsize=(10, 6))
sns.scatterplot(data=merged_df, x='frequency', y='mean_rt', alpha=0.6)
plt.title('Word Frequency vs. Mean Reading Time')
plt.xlabel('Word Frequency')
plt.ylabel('Mean Reading Time (ms)')
plt.xscale('log')
plt.savefig('word_frequency_vs_mean_rt.png')
plt.close()

# Correlations
print("Computing correlations...")
corr_length_freq = merged_df['word_length'].corr(merged_df['frequency'])
corr_length_mean_rt = merged_df['word_length'].corr(merged_df['mean_rt'])
corr_freq_mean_rt = merged_df['frequency'].corr(merged_df['mean_rt'])
print(f"Pearson correlation between length and frequency: {corr_length_freq:.3f}")
print(f"Pearson correlation between word length and mean RT: {corr_length_mean_rt:.3f}")
print(f"Pearson correlation between word frequency and mean RT: {corr_freq_mean_rt:.3f}")
