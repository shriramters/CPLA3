import pandas as pd
import numpy as np
import glob
import os

def load_frequencies(freqs_dir):
    """Combines and sums word frequencies from all TSV files in the directory."""
    all_freq_files = glob.glob(os.path.join(freqs_dir, "freqs-*.tsv"))
    freq_dfs = []
    for f in all_freq_files:
        df = pd.read_csv(f, sep='\t', header=None)
        # Filter for entries identifying actual words
        df = df[df[0].str.contains(r'\.word$')].copy()
        df = df.rename(columns={2: 'word', 3: 'frequency'})
        freq_dfs.append(df[['word', 'frequency']])
    
    combined_freq = pd.concat(freq_dfs)
    return combined_freq.groupby('word')['frequency'].sum().reset_index()

def main():
    gpt3_file = 'naturalstories_corpus/probs/all_stories_gpt3.csv'
    freqs_dir = 'naturalstories_corpus/freqs'
    rt_file = 'naturalstories_corpus/naturalstories_RTS/processed_RTs.tsv'
    
    # Load and aggregate Reading Times by word type
    rt_df = pd.read_csv(rt_file, sep='\t')
    mean_rt_df = rt_df.groupby('word')['RT'].mean().reset_index().rename(columns={'RT': 'mean_rt'})
    
    # Load and combine Frequency data
    freq_df = load_frequencies(freqs_dir)
    
    # Load and aggregate GPT-3 log probabilities
    # We identify word boundaries by tokens starting with a space
    gpt3_df = pd.read_csv(gpt3_file)
    gpt3_df['is_new_word'] = gpt3_df['token'].str.startswith(' ')
    gpt3_df.loc[gpt3_df.groupby(['story']).head(1).index, 'is_new_word'] = True
    gpt3_df['word_idx'] = gpt3_df.groupby('story')['is_new_word'].cumsum()
    
    # Sum log probabilities for sub-word tokens to get total word logprob
    word_gpt3 = gpt3_df.groupby(['story', 'word_idx']).agg({
        'token': lambda x: ''.join([str(t) for t in x]),
        'logprob': lambda x: x.sum()
    }).reset_index()
    
    # Convert to surprisal and clean strings for matching
    word_gpt3['surprisal'] = -word_gpt3['logprob']
    word_gpt3['word'] = word_gpt3['token'].str.strip()
    
    # Average surprisal across all occurrences of a word type
    mean_surprisal_df = word_gpt3.groupby('word')['surprisal'].mean().reset_index()
    
    # Merge datasets on word type
    final_df = pd.merge(mean_rt_df, freq_df, on='word')
    final_df = pd.merge(final_df, mean_surprisal_df, on='word')
    
    final_df['word_length'] = final_df['word'].apply(len)
    
    final_df.to_csv('processed_data_part2.csv', index=False)
    print(f"Data saved to processed_data_part2.csv (Shape: {final_df.shape})")

if __name__ == "__main__":
    main()
