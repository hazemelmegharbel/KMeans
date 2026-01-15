import numpy as np



class KMeans():

    def __init__(self, n_clusters: int, init: str='kmeans++', max_iter = 300):
        """

        :param n_clusters: number of clusters
        :param init: centroid initialization method. Should be either 'random' or 'kmeans++'
        :param max_iter: maximum number of iterations
        """
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.centroids = None # Initialized in initialize_centroids()

    def fit(self, X: np.ndarray):
        self.initialize_centroids(X)
        iteration = 0
        clustering = np.zeros(X.shape[0])
        while iteration < self.max_iter:
            # your code
            centroids = self.centroids
            dist=self.euclidean_distance(X,centroids)
            for i in range(X.shape[0]):
                arr=np.sort(dist[i])
                min=arr[0]
                clustering[i]=np.where(min==dist[i])[0][0]
            self.update_centroids(clustering,X)
            iteration+=1
        return clustering

    def get_cluster_i(self, i, X,clustering):
        cluster=np.empty((0,100))
        pos=np.where(clustering==i)[0]
        cluster=X[pos]
        # for j in range(len(pos)):
        #     cluster=np.vstack((cluster,X[pos[j]]))
        return cluster

    def update_centroids(self, clustering: np.ndarray, X: np.ndarray):
        #your code
        new_centroids=np.empty((0,100))
        for i in range(self.n_clusters):
            data_pts=self.get_cluster_i(i,X,clustering)
            centroid_i=np.mean(data_pts, axis=0)
            new_centroids=np.vstack((new_centroids,centroid_i))
        self.centroids=new_centroids
        return

    def initialize_centroids(self, X: np.ndarray):
        """
        Initialize centroids either randomly or using kmeans++ method of initialization.
        :param X:
        :return:
        """
        if self.init == 'random':
            # your code
            centroids=X[np.random.choice(X.shape[0],self.n_clusters,replace=False)]
            self.centroids=centroids
        elif self.init == 'kmeans++':
            # your code
            centroids= np.empty((0,100))
            ind=np.random.choice(X.shape[0],1,replace=False)
            cent_1=X[ind]
            centroids=np.vstack((centroids,cent_1))
            for i in range(self.n_clusters-1):
                centroid_to_compare=centroids[len(centroids)-1]
                dummy_arr=np.empty((0,100))
                dummy_arr=np.vstack((dummy_arr,centroid_to_compare))
                dist=self.euclidean_distance(dummy_arr,X)
                distances_to_centroid=dist[0]
                probs=distances_to_centroid/np.sum(distances_to_centroid)
                ind2=np.random.choice(X.shape[0], 1, replace=False, p=probs)
                cent_i=X[ind2]
                centroids = np.vstack((centroids, cent_i))
            self.centroids=centroids
        else:
            raise ValueError('Centroid initialization method should either be "random" or "k-means++"')


    def euclidean_distance(self, X1:np.ndarray, X2:np.ndarray):
        """
        Computes the euclidean distance between all pairs (x,y) where x is a row in X1 and y is a row in X2.
        Tip: Using vectorized operations can hugely improve the efficiency here.
        :param X1:
        :param X2:
        :return: Returns a matrix `dist` where `dist_ij` is the distance between row i in X1 and row j in X2.
        """
        # your code
        mat = np.empty((0, X1.shape[0]))
        for i in range(X2.shape[0]):
            #working over the columns for efficiency- row is the distance of a single centroid to the entire dataset
            #loop over the array of centroids to get each centroid distance!
            row = np.sqrt(np.sum(np.square(np.subtract(X1, X2[i])), axis=1))
            mat = np.vstack((mat, row))
        mat = np.transpose(mat)
        return mat
    def get_centroids(self):
        return self.centroids
    def silhouette(self, clustering: np.ndarray, X: np.ndarray):
        # your code
        silhouette=np.array([])
        dist=self.euclidean_distance(X, self.centroids)
        for i in range(X.shape[0]):
            cluster_rep=int(clustering[i])
            dist_to_current_cluster=dist[i][cluster_rep]
            arr=dist[i]
            arr=np.delete(arr,int(clustering[i]))
            arr=np.sort(arr)
            next_best_dist=arr[0]
            score_o=(next_best_dist - dist_to_current_cluster) / max(next_best_dist, dist_to_current_cluster)
            silhouette=np.append(silhouette,score_o)
        return np.mean(silhouette)
