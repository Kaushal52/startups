import requests
from bs4 import BeautifulSoup
import pandas as pd

# Step 1: Send HTTP request
url = "https://growthlist.co/india-startups/"
headers = {"User-Agent": "Mozilla/5.0"}
response = requests.get(url, headers=headers)
soup = BeautifulSoup(response.text, 'html.parser')

# Step 2: Find the specific table div
table_div = soup.find("div", id="footable_parent_21788")

# Step 3: Extract rows and columns
data = []
if table_div:
    rows = table_div.find_all("tr")
    for row in rows:
        cols = [col.get_text(strip=True) for col in row.find_all(["td", "th"])]
        if cols:
            data.append(cols)

# Step 4: Convert to DataFrame
df = pd.DataFrame(data[1:], columns=data[0])
print(df.head())

# Optionally save
df.to_csv("india_startups.csv", index=False)
import pandas as pd

# Load your dataset (if not already loaded)
# df = pd.read_csv("your_file.csv")  # Uncomment if needed

# View column names
print("Column Names:")
print(df.columns.tolist())

# View first 5 rows
print("\nData Preview:")
print(df.head())

for col in df.columns:
    print(f"\nUnique values in '{col}':")
    print(df[col].unique())

# Strip leading/trailing spaces and standardize case (title case for categories)
categorical_cols = ['Industry', 'Country', 'Funding Type']

for col in categorical_cols:
    df[col] = df[col].str.strip().str.title()

# Remove $ and commas, then convert to numeric
df['Funding Amount (USD)'] = df['Funding Amount (USD)'].replace('[\$,]', '', regex=True).replace('', '0')
df['Funding Amount (USD)'] = pd.to_numeric(df['Funding Amount (USD)'], errors='coerce')

df['Last Funding Date'] = pd.to_datetime(df['Last Funding Date'], errors='coerce')

print(df.dtypes)                # Confirm data types
print(df.head())                # Preview cleaned data
print(df['Funding Amount (USD)'].describe())  # Summary stats

df = df.drop(columns=[ 'Website'])

print("Remaining columns:")
print(df.columns.tolist())

df = df[df['Funding Amount (USD)'] != 0]

print(df.head())
df.to_csv('INS25.csv', index=False)

industry_funding = df.groupby('Industry')['Funding Amount (USD)'].sum().sort_values(ascending=False)
print("Total Funding Amount by Industry:")
print(industry_funding)

highest_funding_company = df.loc[df['Funding Amount (USD)'].idxmax()]
print("\nCompany with the Highest Funding:")
print(f"Name: {highest_funding_company['Name']}")
print(f"Funding Amount: {highest_funding_company['Funding Amount (USD)']}")

funding_type_counts = df['Funding Type'].value_counts()
print("\nFunding Type Distribution:")
print(funding_type_counts)

import matplotlib.pyplot as plt

# 1. Total Funding Amount by Industry (Bar Plot)
industry_funding.plot(kind='bar', figsize=(10, 6), color='skyblue')
plt.title('Total Funding Amount by Industry')
plt.xlabel('Industry')
plt.ylabel('Funding Amount (USD)')
plt.xticks(rotation=90)
plt.show()

# 2. Funding Type Distribution (Bar Plot)
funding_type_counts.plot(kind='bar', figsize=(8, 6), color='lightgreen')
plt.title('Funding Type Distribution')
plt.xlabel('Funding Type')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()

# Summary statistics for the 'Funding Amount (USD)'
print("\nSummary Statistics for 'Funding Amount (USD)':")
print(df['Funding Amount (USD)'].describe())

df['Funding Amount (USD)'].plot(kind='hist', bins=20, color='lightcoral', edgecolor='black', figsize=(10, 6))
plt.title('Funding Amount Distribution')
plt.xlabel('Funding Amount (USD)')
plt.ylabel('Frequency')
plt.show()

import seaborn as sns

plt.figure(figsize=(12, 6))
sns.boxplot(x='Industry', y='Funding Amount (USD)', data=df, palette='Set2')
plt.title('Funding Amount Distribution by Industry')
plt.xlabel('Industry')
plt.ylabel('Funding Amount (USD)')
plt.xticks(rotation=90)
plt.show()

funding_type_totals = df.groupby('Funding Type')['Funding Amount (USD)'].sum().sort_values(ascending=False)
print("Funding Type with the Most Money Involved:")
print(funding_type_totals)

top_10_highest_funding = df.nlargest(10, 'Funding Amount (USD)')
print("\nTop 10 Companies with the Highest Funding:")
print(top_10_highest_funding[['Name', 'Funding Amount (USD)']])

top_10_lowest_funding = df.nsmallest(10, 'Funding Amount (USD)')
print("\nTop 10 Companies with the Lowest Funding:")
print(top_10_lowest_funding[['Name', 'Funding Amount (USD)']])

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import pandas as pd

# Load your cleaned dataset
df = pd.read_csv("INS25.csv")

# One-Hot Encoding for categorical features (Industry, Funding Type)
df_encoded = pd.get_dummies(df[['Industry', 'Funding Type']], drop_first=True)

# Normalize numerical columns (Funding Amount)
scaler = StandardScaler()
df_normalized = pd.DataFrame(scaler.fit_transform(df[['Funding Amount (USD)']]), columns=['Funding Amount (USD)'])

# Combine the encoded categorical data with the normalized numerical data
X = pd.concat([df_encoded, df_normalized], axis=1)

import matplotlib.pyplot as plt

wcss = []
for i in range(1, 11):  # Trying different k values from 1 to 10
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

# Plotting the Elbow graph
plt.plot(range(1, 11), wcss)
plt.title('Elbow Method')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')
plt.show()

# Fitting K-Means with the optimal number of clusters
kmeans = KMeans(n_clusters=3, init='k-means++', max_iter=300, n_init=10, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)

# Display the first few rows with cluster labels
print(df[['Name', 'Industry', 'Funding Amount (USD)', 'Funding Type', 'Cluster']].head())

from sklearn.decomposition import PCA

# Reduce the features to 2 dimensions using PCA
pca = PCA(n_components=2)
principal_components = pca.fit_transform(X)

# Create a DataFrame with the PCA results and cluster labels
df_pca = pd.DataFrame(principal_components, columns=['PCA1', 'PCA2'])
df_pca['Cluster'] = df['Cluster']

# Plot the clusters
plt.figure(figsize=(10, 6))
plt.scatter(df_pca[df_pca['Cluster'] == 0]['PCA1'], df_pca[df_pca['Cluster'] == 0]['PCA2'], s=100, label='Cluster 1', c='red')
plt.scatter(df_pca[df_pca['Cluster'] == 1]['PCA1'], df_pca[df_pca['Cluster'] == 1]['PCA2'], s=100, label='Cluster 2', c='blue')
plt.scatter(df_pca[df_pca['Cluster'] == 2]['PCA1'], df_pca[df_pca['Cluster'] == 2]['PCA2'], s=100, label='Cluster 3', c='green')

# Plot the centroids
centroids = kmeans.cluster_centers_
centroids_pca = pca.transform(centroids)
plt.scatter(centroids_pca[:, 0], centroids_pca[:, 1], s=300, c='black', marker='X', label='Centroids')

plt.title('K-Means Clustering Results')
plt.xlabel('PCA1')
plt.ylabel('PCA2')
plt.legend()
plt.show()

# Analyze the cluster centers
cluster_centers = pd.DataFrame(kmeans.cluster_centers_, columns=X.columns)
print("Cluster Centers:")
print(cluster_centers)

# Group by clusters and see the average funding amount
cluster_summary = df.groupby('Cluster').agg(
    average_funding_amount=('Funding Amount (USD)', 'mean'),
    industry_distribution=('Industry', lambda x: x.value_counts().head(1))
)
print(cluster_summary)

# Plot the number of companies in each cluster
cluster_counts = df['Cluster'].value_counts()
cluster_counts.plot(kind='bar', title='Number of Companies in Each Cluster')
plt.xlabel('Cluster')
plt.ylabel('Number of Companies')
plt.show()

# Plot Funding Amount distribution per cluster
df.groupby('Cluster')['Funding Amount (USD)'].plot(kind='hist', bins=30, alpha=0.5)
plt.legend(title='Cluster', labels=[f"Cluster {i}" for i in range(3)])
plt.title('Funding Amount Distribution per Cluster')
plt.xlabel('Funding Amount (USD)')
plt.show()

from sklearn.metrics import silhouette_score

silhouette_avg = silhouette_score(X, kmeans.labels_)
print(f'Silhouette Score: {silhouette_avg}')

for i in range(2, 11):  # Test k values from 2 to 10
    kmeans = KMeans(n_clusters=i, init='k-means++', max_iter=300, n_init=10, random_state=42)
    kmeans.fit(X)
    silhouette_avg = silhouette_score(X, kmeans.labels_)
    print(f'For k = {i}, Silhouette Score: {silhouette_avg}')

# After fitting KMeans with k=2
kmeans = KMeans(n_clusters=2, init='k-means++', max_iter=300, n_init=10, random_state=42)
kmeans.fit(X)
df['Cluster'] = kmeans.labels_

# Examine the cluster centers
cluster_centers = pd.DataFrame(kmeans.cluster_centers_, columns=X.columns)
print("Cluster Centers:\n", cluster_centers)

import matplotlib.pyplot as plt
import seaborn as sns

# Plotting clusters in 2D
sns.scatterplot(x='Funding Amount (USD)', y='Industry', hue='Cluster', data=df, palette='viridis')
plt.title('Clusters by Funding Amount and Industry')
plt.show()

