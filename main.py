import anndata
import scanpy as sc
import numpy as np
from sklearn.decomposition import PCA as pca
import argparse
from kmeans import KMeans
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser(description='number of clusters to find')
    parser.add_argument('--n-clusters', type=int,
                        help='number of features to use in a tree',
                        default=2)
    parser.add_argument('--data', type=str, default='data.csv',
                        help='data path')

    a = parser.parse_args()
    return(a.n_clusters, a.data)

def read_data(data_path):
    return anndata.read_csv(data_path)

def preprocess_data(adata: anndata.AnnData, scale :bool=True):
    """Preprocessing dataset: filtering genes/cells, normalization and scaling."""
    sc.pp.filter_cells(adata, min_counts=5000)
    sc.pp.filter_cells(adata, min_genes=500)

    sc.pp.normalize_per_cell(adata, counts_per_cell_after=1e4)
    adata.raw = adata

    sc.pp.log1p(adata)
    if scale:
        sc.pp.scale(adata, max_value=10, zero_center=True)
        adata.X[np.isnan(adata.X)] = 0

    return adata


def PCA(X, num_components: int):
    return pca(num_components).fit_transform(X)

def main():
    n_clusters, data_path = parse_args()
    heart = read_data(data_path)
    heart = preprocess_data(heart)
    X = PCA(heart.X, 100)
    # Your code
    score=np.zeros(8)
    coords=[2,3,4,5,6,7,8,9]
    max_silhouette=0
    best_cluster_set=np.array([])
    for i in range(8):
        num_clusters=i+2
        kmeans=KMeans(num_clusters)
        cluster_set=kmeans.fit(X)
        temp=kmeans.silhouette(cluster_set,X)
        score[i]=temp
        if(temp>max_silhouette):
            max_silhouette=temp
            best_cluster_set=cluster_set
            centroids=kmeans.centroids
        print("k = ",num_clusters," : ",temp)
    plt.plot(coords,score,'b-')
    plt.savefig('task3.png')
    # X2=PCA(heart.X, 2)
    # visualize_cluster(X2[:,0],X2[:,1],best_cluster_set,centroids)
def visualize_cluster(x, y, clustering, centroids):
    plt.scatter(x,y, c=clustering, marker='.', alpha=1)
    centroid_x = [centroid[0] for centroid in centroids]
    centroid_y = [centroid[1] for centroid in centroids]
    plt.scatter(centroid_x, centroid_y, marker="X", c='red', s=100)
    plt.savefig('task4.png')
if __name__ == '__main__':
    main()
