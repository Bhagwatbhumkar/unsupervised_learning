# Customer Segmentation using K-Means Clustering

An **unsupervised machine learning** project that groups customers into segments based on their age, annual income and spending score, without using any labels.

## What this project does
- Loads customer data (real CSV if available, otherwise generates sample data)
- Scales the features with `StandardScaler`
- Chooses the number of clusters using the **Elbow method** and **Silhouette score**
- Trains a **K-Means** model and profiles each cluster
- Visualizes the clusters in 2D using **PCA**

## Tech stack
Python, Pandas, NumPy, Matplotlib, Scikit-learn

## Project structure
```
customer-segmentation-kmeans/
├── customer_segmentation.py   # main script
├── requirements.txt
├── images/                    # generated plots
└── customer_segments.csv      # output with cluster labels
```

## How to run
```bash
pip install -r requirements.txt
python customer_segmentation.py
```

To use the real **Mall Customers** dataset (from Kaggle), place `Mall_Customers.csv` in the project folder. The script will use it automatically. If the file is missing, it generates sample customer data instead.

## Results
The script prints the best k and the average Age, Income and Spending Score of each cluster, and saves these plots in `images/`:
- `elbow_silhouette.png` - choosing the number of clusters
- `clusters_pca.png` - clusters in 2D
- `income_vs_spending.png` - income vs spending by cluster

Example segments found: high income and high spending, high income and low spending, young with low income and high spending, low income and low spending, and average customers.

## What I learned
- How K-Means groups data by distance and why feature scaling matters
- How to pick k with the Elbow method and Silhouette score
- How to use PCA to visualize high-dimensional clusters

## Author
Bhagwat Bhumkar - [GitHub](https://github.com/Bhagwatbhumkar)
