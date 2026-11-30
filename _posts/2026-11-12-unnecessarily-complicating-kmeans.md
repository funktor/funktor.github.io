---
layout: post
title:  "Unnecessarily complicating K-Means..."
date:   2026-11-30 18:50:11 +0530
categories: ml
---
K-Means is probably one of the first standard ML algorithm that an ML engineer learns to implement from scratch. Although K-Means is a very simple and straightforward algorithm to implement but it has a wide range of applicability across different ML related domains such as customer segmentation and churn prediction in marketing, image segmentation in computer vision, grouping similar users and products in recommendation systems and so on. 
<br/><br/>
Ignoring the scaling challenges associated with hundreds of billions of data points, a good enough implementation can be done to cluster millions of points pretty accurately on a single PC. The simplicity of the algorithm lies in its loss function.
<br/><br/>
![kmeans1](/docs/assets/kmeans2.png)
<br/><br/>
In the above loss function to minimize, each `X(i)` is a `nx1` vector and `Z(k)` is also `nx1` vector. `k` denotes the cluster index and `Z(k)` is the centroid corresponding to cluster `k`. `X(i)` are the data points. `f(i,k)=1` if point `i` belongs to cluster `k` else `f(i,k)=0`. Thus, we minimize the distances of each point to its 'assigned' cluster or in other words, assign the points to clusters so that the total sum of distances of each point to its assigned cluster centroid is minimized. 
<br/><br/>
Note that we have not yet established that 'assigned' means the 'nearest' cluster.
<br/><br/>
Note that the optimization steps involved to minimize the above loss is an `EM-algorithm` (Expectation-Maximization) because to assign points to one of the clusters, I need to know the cluster centroids, but the cluster centroids are not known beforehand and also has to be estimated. In problems such as this, involving chicken-and-egg relation, EM algorithm is a suitable approach provided it goes to convergence. 
<br/><br/>
The idea is to first assume some cluster centroids, find the best assignment and then re-estimate the cluster centroids in the next iteration and so on.
<br/><br/>
```
1. Assume random cluster centroids.
2. Solve for the above assignment problem by minimizing the loss.
3. Re-estimate cluster centroids based on 2.
4. Repeat steps 2 & 3 iteratively until the above loss has not moved by some epsilon.
```
<br/><br/>
In step 2 above, solving for the assignment problem is pretty straightforward because the loss terms are `(X(i)-Z(k))**2` which is the distance of `X(i)` from `Z(k)`. Thus, solving step 2 implies finding the nearest cluster centroid for each point. Another way to look at it is to think of a cost matrix `C[i,k]` with entries equal to `(X(i)-Z(k))**2`. Then from each row take exactly one column such that the total sum of values is minimum. 
<br/><br/>
Without any constraints, this is a classic greedy algorithm problem which is solved by taking the column with the minimum cost from each row.
<br/><br/>
For step 3, once we know the cluster assignments based on step 2 i.e. we now know the values of `f[i,k]`, we can then solve the optimization problem for the unknowns `Z(k)` i.e. cluster centroids. Fortunately, we have a convex optimization problem in our hand with a global minima as follows:
<br/><br/>
![kmeans1](/docs/assets/kmeans5.png)
<br/><br/>
Thus, it is proven that the updated values for the cluster centroids in iteration `t` is nothing but the average of all the points assigned to that cluster centroid in the previous iteration. Here is a simple Python implementation using vectorised NumPy operations:
<br/><br/>
```python
import numpy as np

def get_initial_centroids(inp:np.ndarray, k:int):
    """
    Get initial centroids.
    """
    rng = np.random.default_rng()
    z = rng.choice(inp, size=k, replace=False, axis=0)
    return z
 
def kmeans(inp:np.ndarray, k:int, num_iters:int):
    """
    Returns cluster centroids and assignments.
    """
    z = get_initial_centroids(inp, k)
    f = None

    for iter in range(num_iters):
        # sum[i,j] (inp[i]-z[j])^T.(inp[i]-z[j])
        zT = z.T
        a = np.sum(inp**2, axis=1, keepdims=True)
        b = np.sum(zT**2, axis=0, keepdims=True)
        c = inp @ zT

        # d[i,j] - distance of point i from centroid j.
        d = a + b - 2*c

        # loss is the sum of the minimum distances for each point.
        loss = np.min(d, axis=1).sum()
        print(f"Loss at epoch={iter} : {loss}")

        # f is 1 for centroid with minimum distance from point else 0
        f = (d == d.min(axis=1, keepdims=True)).astype(int)

        # g gives the number of points assigned to each centroid
        g = np.sum(f, axis=0, keepdims=True)

        # centroids are the mean of the points assigned to cluster.
        # g.T + 1e-10 small constant added to avoid division by 0.
        z = (f.T @ inp)/(g.T + 1e-10)

    return z, f
```
<br/><br/>
Each element of the distance matrix `NxC` can be computed by the following vectorized operations. Note that the first two terms we are adding are of dimensions `Nx1` and `1xC` respectively and thus addition may look incompatible, but actually each column in the 1st matrix is repeated C times and each rows in the 2nd matrix is repeated N times before addition, so that the final addition takes place between 2 `NxC` matrices.
<br/><br/>
But in NumPy, we do not need to explicitly repeat the columns or the rows and its internally taken care of. The 3rd matrix is already an `NxC` matrix.
<br/><br/>
![kmeans1](/docs/assets/kmeans10.png)
<br/><br/>
The initial centroids are selected randomly from the existing points but it may not be an optimal approach as the chosen points may all belong to the same cluster. `K-Means++` is a preferred algorithm for selection of initial centroids. The algorithm iteratively selects the centroids such that the next point to select is sampled from points which are far away from existing centroids. 
<br/><br/>
A simple Python implementation for K-Means++.
<br/><br/>
```python
import numpy as np
import random

def get_initial_centroids(inp:np.ndarray, k:int):
    """
    Get initial centroids using K-Means++
    """
    centroid_indices = []

    # select 1st point randomly
    centroid_indices += [random.randint(0, inp.shape[0]-1)]

    while len(centroid_indices) < k:
        # select next centroids from remaining points
        non_centroid_indices = list(set(list(range(inp.shape[0])))-set(centroid_indices))
        centroids = inp[centroid_indices,:]

        # find the minimum distance of each point to any cluster.
        inp_h = inp[non_centroid_indices,:]
        zT = centroids.T
        a = np.sum(inp_h**2, axis=1, keepdims=True)
        b = np.sum(zT**2, axis=0, keepdims=True)
        c = inp_h @ zT
        d = a + b - 2*c

        min_distances = np.min(d, axis=1).reshape((d.shape[0],))
        sum_min_distances = np.sum(min_distances)
        min_distances = min_distances/sum_min_distances
        dc = np.cumsum(min_distances)

        # sample uniformly from the distribution of the distances. Higher min distances has higher probabilities of getting sampled.
        u = random.uniform(0.0, 1.0)
        l,r = 0, dc.shape[0]-1
        p = -1
        while l <= r:
            m = int((l+r)/2)
            if u <= dc[m]:
                p = m
                r = m-1
            else:
                l = m+1

        if p == -1:
            break

        centroid_indices += [non_centroid_indices[p]]

    return inp[centroid_indices,:]
```
<br/><br/>
Note that the training did not go through the usual gradient descent or other such optimization routines as we saw in our earlier posts. This is because we could analytically solve for `Z(k)` by setting the derivative of the loss w.r.t. `Z(k)` to 0. Complicating the problem and the loss function a bit here. The next problem deals with `Deep Clustering Networks`. The idea is to learn reduced dimension representations for the input vectors that would be optimized for the clustering problem i.e. learn the embeddings such that the points in the reduced dimension are better clustered around their centroids.
<br/><br/>
If we learn the embeddings separately, it may happen that the points in reduced dimension are "scattered everywhere". But learning the embeddings and the clusters jointly avoids this problem. A lot of problems require reducing the dimensionality of data e.g. high dimensional data (lots of features), sparse vectors etc. Learning the reduced representation through `PCA` or `SVD` does not optimize the downstream problem of clustering or classification. 
<br/><br/>
![kmeans1](/docs/assets/kmeans8.png)
<br/><br/>
The loss function is composed of two terms 1. reconstruction loss from input vectors and decoder outputs 2. k-means loss same as before. Note that the gradients of the loss w.r.t. the centroids is similar as before, but instead of the original inputs, now the centroids are computed as means over the reduced representations and still do not require gradient descent to compute given the encoder weights. Thus, the centroids can be learnt without backpropagation.
<br/><br/>
![kmeans1](/docs/assets/kmeans9.png)
<br/><br/>
A common strategy to train such a network is to pre-train the encoder-decoder network first and then fine-tune the encoder-decoder weights based on the centroids. Implementing the training using our autograd framework written in earlier posts for tensors. The full set of forward and backward operators are shared in [this gist](https://gist.github.com/funktor/729fc09db41a3db736729840b3a2dc11). An example of the forward and backward pass for the matrix dot product operation is shown below:
<br/><br/>
```python
class uDotvNode(Node):
    def __init__(self, u:Node, v:Node):
        self.u = u
        self.v = v

    def forward(self, param_vals:np.ndarray):
        """
        Forward pass of u @ v
        """
        # check forward cache
        if self not in NNContext.fwd_cache:
            u_f = self.u.forward(param_vals)
            v_f = self.v.forward(param_vals)
            NNContext.fwd_cache[self] = np.dot(u_f, v_f)

        return NNContext.fwd_cache[self]

    def backward(self):
        """
        Backward pass of w = u @ v
        [dw/du dw/dv]
        """
        # check backward cache
        if self not in NNContext.bwd_cache:
            u_f = NNContext.fwd_cache[self.u]
            v_f = NNContext.fwd_cache[self.v]

            n_u = get_total_shape(u_f.shape)
            m_u = u_f.shape[-1]
            p_u = int(n_u/m_u)

            v_ft = np.swapaxes(v_f, -2, -1)
            n_v = get_total_shape(v_ft.shape)
            m_v = v_ft.shape[-1]
            p_v = int(n_v/m_v)

            a = np.kron(np.eye(p_u, p_u, dtype=np.float32), v_ft)
            b = np.kron(u_f, np.eye(p_v, p_v, dtype=np.float32))

            arr = [[a, b]]

            u_b = self.u.backward()
            v_b = self.v.backward()

            out = u_b + v_b
            NNContext.bwd_cache[self] = tensor_prod(arr, out)

        return NNContext.bwd_cache[self]
```
<br/><br/>
The optimizer used during our training is the Adam optimizer. Here is a simple NumPy based implementation for our custom training framework:
<br/><br/>
```python
class AdamOptim:
    def __init__(self, num_params, learning_rate=0.001):
        self.num_params = num_params

        # NNContext holds the training parameters in a global context
        self.m = [np.zeros(shape=node.shape) for node in NNContext.node_list]
        self.v = [np.zeros(shape=node.shape) for node in NNContext.node_list]
        self.beta_1 = 0.9
        self.beta_2 = 0.999
        self.epsilon = 1e-8
        self.iter = 1
        self.alpha = learning_rate

    def optimize(self, curr_values, gradients):
        """
        Update the curr_values using the Adam optimization algorithm
        """
        for i in range(self.num_params):
            grad = gradients[i].reshape(self.m[i].shape)
            self.m[i] = self.beta_1*self.m[i] + (1-self.beta_1)*grad
            self.v[i] = self.beta_2*self.v[i] + (1-self.beta_2)*grad*grad

            m_alt = self.m[i]/(1-self.beta_1**self.iter)
            v_alt = self.v[i]/(1-self.beta_2**self.iter)

            curr_values[i] -= (self.alpha*m_alt)/(np.sqrt(v_alt) + self.epsilon)

        self.iter += 1
        return curr_values
```
<br/><br/>
Finally the training routine for deep clustering network as follows. The example use 100 points as 16 dimensional vectors which are reduced to 4 dimensions by passing through 2 layers of a deep autoencoder network. The clustering routine clusters the points into 5 clusters. The quality of clusters are evaluated using both the k-means loss function as well as the normalised mutual information score after each epoch. The clusters are generated synthetically with an actual cluster label attached to each point:
<br/><br/>
```python
from sklearn.datasets import make_blobs
from sklearn.metrics import normalized_mutual_info_score
import math, collections

NNContext.init()

"""
Define run parameters
"""
n = 100 # number of points
d = 16 # dimensionality of each point
d_0 = 8 # reduced dimensionality at layer 1
d_1 = 4 # final reduced dimensionality at layer 2
k = 5 # number of clusters

learning_rate = 1e-3

"""
Define model parameters
"""
# parameter weights for each layer
H_0 = ParameterNode(shape=(d, d_0))
H_1 = ParameterNode(shape=(d_0, d_1))

"""
Define model inputs
"""
inp = ConstantNode()
z = ConstantNode()

"""
Define model layers
"""
# Autoencoder Network
# L_01 and L_02 and encoders, L_03 and L_04 are decoders.

L_01 = uDotvNode(inp, H_0)
L_02 = uDotvNode(L_01, H_1)
L_03 = uDotvNode(L_02, TransposeNode(H_1, 0, 1))
L_04 = uDotvNode(L_03, TransposeNode(H_0, 0, 1))

# Autoencoder optimized using the MSE loss between actual input and output of decoder network
recon = MSENode(inp, L_04) # 1 x 1

# Clustering Network
L_05 = TransposeNode(z, 0, 1)
L_06 = PowerNode(L_02, 2.0)
L_07 = PowerNode(L_05, 2.0)
L_08 = AxisSumNode(L_06, 1)
L_09 = AxisSumNode(L_07, 0)
L_10 = uDotvNode(L_02, L_05)
L_11 = SumNode(L_08, L_09)
L_12 = SumNode(L_11, MulConstantNode(L_10, -2.0))

# Convert each row into a softmax s.t. cell corresponding to min distance is 1 rest all 0.
# If more than one same min distance, the cell value 1.0 is distributed equally.
# Multiplying distances by a large negative number does that trick.
L_13 = SoftmaxNode(MulConstantNode(L_12, -1e6))

# Multiplying distances by L_13 keeps only the min distance per row as non-zero.
L_14 = MulNode(L_13, L_12)

"""
Define loss to minimize
"""
# Total cost is reconstruction loss + sum of distances of each point from its nearest centroid.
cost_node = SumNode(recon, SumReduceNode(L_14)) # 1 x 1

rng = np.random.default_rng()

# generate synthetic clusters and standardize them.
input, actual_labels = make_blobs(n_samples=n, n_features=d, centers=k, cluster_std=0.6, random_state=42)
input = (input - np.mean(input, axis=0, keepdims=True))/np.std(input, axis=0, keepdims=True)

"""
Initialize parameters
"""
H_0_ini = np.random.uniform(low=0.0, high=1.0, size=(d, d_0))
H_1_ini = np.random.uniform(low=0.0, high=1.0, size=(d_0, d_1))

inp.set_value(input)

optim = AdamOptim(NNContext.num_params, learning_rate=learning_rate)
param_values = [H_0_ini, H_1_ini]
z_0 = None

increasing_losses_count = 0
prev_loss = float("Inf")

"""
Pre-Training
"""
# Pre-train only the autoencoder network till the loss stabilize over time.
for epoch in range(5000):
    NNContext.reset_cache()

    cost = recon.forward(param_values)
    print(epoch, cost)
    grads = recon.backward()[0]
    param_values = optim.optimize(param_values, grads)

    # Optimize loss till the loss starts to increase for 3 or more epochs.
    if cost > prev_loss:
        increasing_losses_count += 1
    else:
        increasing_losses_count = 0

    if increasing_losses_count >= 3:
        break

    prev_loss = cost


"""
Fine Tuning
"""
optim = AdamOptim(NNContext.num_params, learning_rate=learning_rate)
increasing_losses_count = 0
prev_loss = float("Inf")

# Joint optimization of autoencoder network + clustering network
for epoch in range(1000):
    NNContext.reset_cache()

    inp_h = L_02.forward(param_values)
    if z_0 is None:
        z_0 = get_initial_centroids(inp_h, k)
    z.set_value(z_0)

    # for the synthetic problem, evaluate quality of clusters using normalized mutual information.
    distances = L_11.forward(param_values)
    pred_labels = np.argmin(distances, axis=-1)
    score = normalized_mutual_info_score(actual_labels, pred_labels)
    cost = cost_node.forward(param_values)
    print(epoch, cost, score)

    # backpropagation
    grads = cost_node.backward()[0]
    param_values = optim.optimize(param_values, grads)

    # re-compute the centroids
    f = (distances == distances.min(axis=1, keepdims=True)).astype(int)
    g = np.sum(f, axis=0, keepdims=True)
    z_0 = (f.T @ inp_h)/(g.T + 1e-10)

    # Optimize loss till the loss starts to increase for 3 or more epochs.
    if cost > prev_loss:
        increasing_losses_count += 1
    else:
        increasing_losses_count = 0

    if increasing_losses_count >= 3:
        break

    prev_loss = cost
```
<br/><br/>
One can experimentally verify that the reduced representations after pre-training alone is sub-optimal for clustering by computing the `normalized_mutual_info_score` after pre-training vs. after fine-tuning with the updated centroids. The above implementation can also be compared against the K-Means library in scikit-learn package with the same input vectors as the deep clustering network's encoder representations.
<br/><br/>
```python
from sklearn.cluster import KMeans

kmeans = KMeans(
    n_clusters=k,
    init="k-means++",
    n_init="auto",  # Runs algorithm multiple times to pick best centroids
    random_state=42,  # Ensures reproducible results
)

# get reduced representation for input
inp_h = L_02.forward(param_values)
y_pred = kmeans.fit_predict(inp_h)
score = normalized_mutual_info_score(actual_labels, y_pred)
print(score)
```
<br/><br/>
Based on the results from the K-Means library and the custom deep clustering network, the final `NMI` score seems to agree. One caveat to highlight is that the reduced representations has been optimized for clustering using euclidean distances and may not work well against other downstream objectives for e.g. classification using the reduced representations or using cosine similarities instead of euclidean distances. For that, we need to fine-tune network against multiple different objectives.
<br/><br/>
Thus, so far we have used our custom autograd framework to build a deep clustering network from scratch. Note that the scale of the problem shown here is pretty small as the autograd has not yet been optimized. Usually the deep clustering network is relevant for problems where the initial dimensions for the inputs are in several thousands or in millions. In the next few posts we will deep dive into performance engineering of ML systems.
<br/><br/>
We will conclude this post by implementing another problem related to clustering, from scratch that uses our autograd framework but a different distance metric other than the euclidean distances between points. The problem is more relevant for time series clustering.
<br/><br/>
Given different time series possibly of different lengths which are not time aligned, the problem is to find the similarities between each pair of series or cluster them. Given that they need not have same lengths, thus we cannot use euclidean distance or cosine similarities for comparing time series against each other or with centroids. Such problems exists for time series corresponding to voice recognition, wave patterns for searching similar songs, financial data for different stock markets etc. The distance metric used to solve such problems is known as `Dynamic Time Warping` or `DTW`.
<br/><br/>
The idea behind DTW is pretty simple and is similar to `Levenshtein Distance` algorithm for string similarity and is similarly solved using Dynamic Programming approach. Here is a simple Python implementation for DTW:
<br/><br/>
```python
def dtw_distance(ser_1:np.ndarray, ser_2:np.ndarray):
    """
    DTW distance between ser_1 and ser_2
    """
    n = ser_1.shape[0]
    m = ser_2.shape[0]

    d = np.ones((n+1, m+1))*float("Inf")
    d[0,0] = 0

    for i in range(1, n+1):
        for j in range(1, m+1):
            x, y = i-1, j-1
            g = (ser_1[x-1]-ser_2[y-1])**2
            d[i,j] = g + min(d[i-1,j-1], d[i-1,j], d[i,j-1])

    return d[n,m]

def get_ts(n):
    """
    Get synthetic time series
    """
    steps = np.random.normal(loc=0, scale=10.0, size=n)
    random_walk = np.cumsum(steps)
    ser = 1 / (1 + np.exp(-random_walk / 100))
    return ser

ser_1 = get_ts(n=1000)
ser_2 = get_ts(n=2000)

print(dtw_distance(ser_1, ser_2))
```
<br/><br/>
Hard minimum is not differentiable everywhere. The original DTW algorithm is thus modified to use a soft-minimum operator instead of hard-minimum as in the above code. This is a critical change required for learning cluster centers using a gradient descent algorithm. The algorithm is known as the `soft-DTW` algorithm.
<br/><br/>
![kmeans1](/docs/assets/kmeans11.png)
<br/><br/>
Apart from the change from hard minimum to soft-DTW for differentiability requirements, another important caveat of the above implementation is that currently if the two series/sequence are very long, then two events which are located very far away with respect to each other along the time axis can be matched. In order to avoid such a situation, usually a matching window `W` is implemented such that two points belonging to the two series cannot be matched if they are separated by more than `W` time-steps.
<br/><br/>
Updating the above Python implementation with `soft-DTW` and the matching window:
<br/><br/>
```python
def dtw_distance(ser_1:np.ndarray, ser_2:np.ndarray):
    """
    DTW distance between ser_1 and ser_2
    """

    # Low values for gamma converges towards hard-minimum while higher values leads to balanced distribution.
    gamma = 1e-5
    window = 5

    n = ser_1.shape[0]
    m = ser_2.shape[0]
    d = np.ones((n+1, m+1))*float("Inf")
    d[0,0] = 0

    for i in range(1, n+1):
        for j in range(max(1, i-window), min(m+1, i+window)):
            x, y = i-1, j-1
            g = (ser_1[x-1]-ser_2[y-1])**2

            h0 = np.exp(-d[i-1,j-1]/gamma)
            h1 = np.exp(-d[i,j-1]/gamma)
            h2 = np.exp(-d[i-1,j]/gamma)
            h3 = -gamma*np.log(h0 + h1 + h2 + 1e-10)

            d[i,j] = g + h3

    return d[min(n, m+window), min(m, n+window)]
```
<br/><br/>
Re-writing the above soft-DTW implementation in-terms of the custom autograd operations defined in our earlier posts, we have the following:
<br/><br/>
```python
def dtw_distance_node(ser_1:np.ndarray, ser_2:np.ndarray):
    """
    Soft-DTW implementation in terms of autograd operations
    """

    gamma = 1e-5
    window = 5

    n = ser_1.shape[0]
    m = ser_2.shape[0]
    d = np.array([[constant_node(1e100) for _ in range(m+1)] for _ in range(n+1)], dtype=np.object_)
    d[0,0] = constant_node(0.0)

    u = constant_node(-1.0/gamma)
    v = constant_node(-gamma)
    h = np.array([[constant_node(0.0) for _ in range(m+1)] for _ in range(n+1)], dtype=np.object_)
    h[0,0] = constant_node(1.0)

    for i in range(1, n+1):
        for j in range(max(1, i-window), min(m+1, i+window)):
            x, y = i-1, j-1
            g0 = sub_node(ser_1[x-1], ser_2[y-1])
            g1 = prod_node(g0, g0)

            h0 = sum_node(h[i-1,j-1], h[i-1,j])
            h1 = sum_node(h0, h[i,j-1])
            h2 = log_node(h1)
            h3 = prod_node(v, h2)
            d[i,j] = sum_node(g1, h3)
            h[i,j] = exp_node(prod_node(d[i,j], u))

    return d[min(n, m+window), min(m, n+window)]
```
<br/><br/>
After implementing the DTW distance for the distance metric, the updated cost function for the clustering problem now becomes:
<br/><br/>
![kmeans1](/docs/assets/kmeans12.png)
<br/><br/>
As before, the variables `f[i,k]` are the assignment indicators i.e. `f[i,k]=1` if point `i` belongs to cluster `k` else `f[i,k]=0`. The earlier K-Means++ implementation is also updated to use the DTW metric instead of the euclidean distance metric.
<br/><br/>
```python
def get_initial_centroids(inp:list[np.ndarray], k:int):
    """
    Get initial centroids using K-Means++
    """
    n = len(inp)
    centroid_indices = []

    # select 1st point randomly
    centroid_indices += [random.randint(0, n-1)]

    while len(centroid_indices) < k:
        # select next centroids from remaining points
        non_centroid_indices = list(set(list(range(n)))-set(centroid_indices))
        centroids = [inp[i] for i in centroid_indices]
        inp_h = [inp[i] for i in non_centroid_indices]

        p = len(inp_h)
        q = len(centroids)

        # find the minimum distance of each point to any cluster using soft-DTW distance.
        d = np.zeros((p, q))
        for i in range(p):
            for j in range(q):
                d[i,j] = dtw_distance(inp[i], centroids[j])

        min_distances = np.min(d, axis=1).reshape((d.shape[0],))
        sum_min_distances = np.sum(min_distances)
        min_distances = min_distances/sum_min_distances
        dc = np.cumsum(min_distances)

        # sample uniformly from the distribution of the distances. Higher min distances has higher probabilities of getting sampled.
        u = random.uniform(0.0, 1.0)
        l,r = 0, dc.shape[0]-1
        p = -1
        while l <= r:
            m = int((l+r)/2)
            if u <= dc[m]:
                p = m
                r = m-1
            else:
                l = m+1

        if p == -1:
            break

        centroid_indices += [non_centroid_indices[p]]

    return [inp[i] for i in centroid_indices]
```
<br/><br/>
Note that earlier the euclidean distance metric computation was `O(D)` where D was the dimension for each vector, whereas now the time complexity is `O(D^2)` where D is an average dimension for the time series vectors. Usually time series are longer in length (~`O(10^3)` to `O(10^4)`) than embedding vectors we had used for our earlier K-Means clustering example, which means that our approach is not very scalable for long and lots of such time series. Moreover, the calculation for DTW cannot be easily parallelised with multiple cores as its a recursion problem.
<br/><br/>
Introduction of the matching window W improves the run-time performance as the search happens over a shorter window. The updated time complexity for DTW with matching window is `O(D*W)`. Coming to implementing the training module for the above. The learning uses the custom autograd framework we wrote earlier.
<br/><br/>
```python
nn_context.init()
n = 100
k = 5

# generate random time series with variable lengths in [4,32]
inp = [get_ts(random.randint(4, 32)) for _ in range(n)]

# get initial centroids using K-Means++
z = get_initial_centroids(inp, k)

# input time series nodes
inp_nodes = [np.array([constant_node(inp[i][j]) for j in range(len(inp[i]))], dtype=np.object_) for i in range(n)]

# centroids to learn
z_nodes = [np.array([param_node() for _ in range(len(z[i]))], dtype=np.object_) for i in range(k)]

# assignments of time series to clusters
f_nodes = np.array([[constant_node(0.0) for _ in range(k)] for _ in range(n)], dtype=np.object_)

# distance nodes
distance_nodes = np.array([[None for _ in range(k)] for _ in range(n)], dtype=np.object_)

param_values = []
for i in range(k):
    for j in range(len(z[i])):
        param_values += [z[i][j]]

# compute the distance of each time series to the cluster centroids.
for i in range(n):
    for j in range(k):
        distance_nodes[i,j] = dtw_distance_node(inp_nodes[i], z_nodes[j])

# compute the cost of assignments of time series to clusters.
cost_node = constant_node(0.0)
for i in range(n):
    for j in range(k):
        cost_node = sum_node(cost_node, prod_node(f_nodes[i,j], distance_nodes[i,j]))

for iter in range(1000):
    nn_context.reset_cache()

    # compute the distances.
    dist = np.zeros((n, k), dtype=np.object_)
    for i in range(n):
        for j in range(k):
            dist[i,j] = distance_nodes[i,j].forward(param_values)

    # assign the cluster labels based on distances
    f = (dist == dist.min(axis=1, keepdims=True)).astype(int)
    for i in range(n):
        for j in range(k):
            f_nodes[i,j].value = f[i,j]

    # Run optimization to find the best centroids that minimizes the cost given same assignment.
    optim = AdamOptim(num_params=nn_context.num_params, learning_rate=1e-3)
    prev_loss = float("Inf")
    increasing_loss_counts = 0

    for iter_sub in range(1000):
        nn_context.reset_cache()

        loss = cost_node.forward(param_values)
        print(f"Loss at epoch={iter},{iter_sub} : {loss}")

        grads = cost_node.backward()[0]
        param_values = optim.optimize(param_values, grads)

        # break loop if either the loss increases more than 3 times in a row or the change of loss is less that 0.01%
        if loss > prev_loss:
            increasing_loss_counts += 1
        else:
            increasing_loss_counts = 0

        if increasing_loss_counts >= 3 or (iter_sub > 0 and abs(loss-prev_loss)/(abs(prev_loss) + 1e-10) < 0.0001):
            break

        prev_loss = loss
```
<br/><br/>
The training process first selects an initial set of centroids based on the K-Means++ algorithm using the soft-DTW distance metric. Then based on the distances of each time series to the nearest cluster centroids, compute the assignment matrix. Based on the assignment matrix, fine-tune the centroids such that the cost function is minimized. Once the fine-tuning has run its course, re-compute the assignment matrix and repeat the fine-tuning of cluster centroids until convergence or maximum number of iterations. Note, that the optimization and backpropagation only happens in the fine-tuning stage.
One could also use other methods to terminate the training process which I will not cover in details here.
