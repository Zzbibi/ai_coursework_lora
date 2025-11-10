import pandas as pd

df = pd.read_csv('../original_data/train.tsv', sep='\t')

print(f"数据类型: {type(df)}")

df = df['sentence1']

print(f"数据类型: {type(df)}")

df = df.rename('sentence')

df.to_csv('../processed_data/train.csv', sep='\t', index=False)