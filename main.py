# Here I'm implementing K-Means Algorithm for Customer Segmentation

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os


# I used this method cause of the file path issues. You can directly use pd.read_csv("file_path") if you are running this code in a Jupyter Notebook or any IDE that supports relative paths.
base_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(base_dir,"data","Customer_Segmentation(Kaggle).xlsx")



# 1. Loading dataset
df = pd.read_excel(file_path)

# 2. Selecting features / Feature Engineering
df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
customer_df = df.groupby("CustomerID").agg({
    "TotalPrice": "sum",      # Total spending
    "InvoiceNo": "nunique",   # Number of purchases
    "Quantity": "sum"         # Total items bought
}).reset_index()
X = customer_df[["TotalPrice", "InvoiceNo", "Quantity"]]


# 3. Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Elbow Method
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot elbow
plt.plot(range(1, 11), wcss)
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

# 5. Training final model
kmeans = KMeans(n_clusters=5, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# 6. Adding clusters
customer_df["Cluster"] = clusters

# 7. Visualizing clusters
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=clusters, cmap='viridis')
plt.xlabel("Income")
plt.ylabel("Spending Score")
plt.title("Customer Segments")
plt.show()