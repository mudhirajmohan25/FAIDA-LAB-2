import pandas as pd
import numpy as np
import time

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)
print("Original Shape:", df.shape)
print(df.head())

print("\nMissing Values:\n", df.isnull().sum())

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df = df.drop(columns=['Cabin'])
print("\nAfter Cleaning Shape:", df.shape)

print("\n--- Survival by Pclass ---")
print(df.groupby('Pclass')['Survived'].mean())

print("\n--- Survival by Sex ---")
print(df.groupby('Sex')['Survived'].mean())

print("\n--- Top 5 Oldest ---")
print(df.sort_values(by='Age', ascending=False).head(5)[['Name','Age','Pclass','Survived']])

ages = df['Age'].values

start = time.time()
total_loop = 0
for a in ages:
    total_loop += a
end = time.time()
print(f"\nLoop Time: {end-start:.6f} sec, Total: {total_loop}")

start = time.time()
total_numpy = np.sum(ages)
end = time.time()
print(f"NumPy Time: {end-start:.6f} sec, Total: {total_numpy}")

print("\nLab-2 Done Buggu!")