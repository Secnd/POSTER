import numpy as np
from scipy.linalg import svd
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from scipy import stats

# Dimensionality reduction using PCA
def pca_dim_reduction(point_cloud):
    """Reduce dimensionality of point cloud to 2D using PCA."""
    pca = PCA(n_components=2, random_state=0)
    reduced_data = pca.fit_transform(point_cloud)
    return reduced_data

# Visualization function for point clouds
def plot_point_clouds(A, B, A_aligned):
    """Plot original and aligned point clouds using PCA-reduced coordinates."""
    Areduced = pca_dim_reduction(A)
    Breduced = pca_dim_reduction(B)
    Aalignedreduced = pca_dim_reduction(A_aligned)
    
    plt.figure()
    plt.scatter(Areduced[:, 0], Areduced[:, 1], c='red', label='Original A', s=10, alpha=0.5)
    plt.scatter(Breduced[:, 0], Breduced[:, 1], c='blue', label='Original B', s=10, alpha=0.5)
    plt.scatter(Aalignedreduced[:, 0], Aalignedreduced[:, 1], c='green', label='Aligned A', s=10, alpha=0.5)
    plt.legend()
    plt.title('PCA Visualization of Point Clouds')
    plt.savefig('tsne_AB.png', format='png', dpi=300)
    plt.close()

def best_fit_transform(A, B):
    """
    Compute optimal rigid transformation (rotation + translation) aligning point set A to B.
    
    Args:
        A: Source point cloud (N x D)
        B: Target point cloud (N x D)
    
    Returns:
        A_aligned: Transformed source points
        R: Rotation matrix (D x D)
        t: Translation vector (D,)
    """
    assert A.shape == B.shape

    # Compute centroids
    centroid_A = np.mean(A, axis=0)
    centroid_B = np.mean(B, axis=0)

    # Center the points
    A_centered = A - centroid_A
    B_centered = B - centroid_B

    # Compute covariance matrix
    H = A_centered.T @ B_centered

    # Singular Value Decomposition
    U, _, Vt = svd(H)

    # Compute rotation matrix (handle reflection case)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1,:] *= -1
        R = Vt.T @ U.T

    # Compute translation
    t = centroid_B - R @ centroid_A

    # Apply transformation
    A_aligned = (R @ A.T).T + t

    return A_aligned, R, t

def calculate_similarity(A, B, fix=True):
    """
    Compute similarity between point clouds using Root Mean Square Error (RMSE).
    
    Args:
        A: First point cloud
        B: Second point cloud
        fix: Whether to align A to B before comparison
    
    Returns:
        rmse: Root mean square error
        A_aligned: Aligned version of A (if fix=True)
        distances: Per-point Euclidean distances
    """
    if fix:
        A_aligned, _, _ = best_fit_transform(A, B)
    else:
        A_aligned = A
        
    # Compute per-point Euclidean distances
    distances = np.sqrt(np.sum((A_aligned - B)**2, axis=1))
    rmse = np.sqrt(np.mean(distances**2))  # Root mean square error
    return rmse, A_aligned, distances

def fit_min_radius_sphere(points):
    """
    Fit a minimal-radius hypersphere passing through all given points.
    
    Solves the system: ||x - c||^2 = r^2 for all x in points
    Which becomes: -2*c·x + (c·c - r^2) = -||x||^2
    
    Args:
        points: Input point cloud (N x D)
    
    Returns:
        center: Sphere center (D,)
        radius: Sphere radius (scalar)
    
    Raises:
        ValueError: If solution doesn't exist or center is origin
    """
    points = np.asarray(points, dtype=np.float64)
    n_points, dim = points.shape
    
    if n_points < 2:
        raise ValueError("At least 2 points required to define a sphere")
    
    # Construct linear system: B * [c; k] = b
    # Where k = c·c - r^2
    B = np.hstack([-2 * points, np.ones((n_points, 1))])
    b = -np.sum(points**2, axis=1)
    
    try:
        # Solve least squares system
        x, residuals, rank, _ = np.linalg.lstsq(B, b, rcond=None)
        
        if rank < B.shape[1]:
            raise np.linalg.LinAlgError("Rank-deficient coefficient matrix")
            
    except np.linalg.LinAlgError as e:
        raise ValueError("No valid solution found - points may be coplanar but not spherical") from e
    
    # Extract solution components
    center = x[:-1]
    k = x[-1]
    radius_sq = np.dot(center, center) - k
    
    if radius_sq < 0:
        raise ValueError("Negative radius squared - abnormal point distribution")
    
    radius = np.sqrt(radius_sq)
    
    # Validate center location
    if np.linalg.norm(center) < 1e-10:
        raise ValueError("Sphere center cannot be at origin")
    
    # Check solution accuracy
    max_residual = np.max(np.abs(B @ x - b))
    if max_residual > 1e-6:
        print(f"Warning: Max residual {max_residual:.2e} exceeds tolerance")
    
    return center, radius

def create_normalized_array(target_norm):
    """
    Generate random vector with specified norm.
    
    Args:
        target_norm: Desired vector magnitude
    
    Returns:
        Normalized vector (128 elements) scaled to target_norm
    """
    if target_norm == 0:
        return np.zeros(128)
    
    # Generate random Gaussian vector
    vec = np.random.randn(128)
    current_norm = np.linalg.norm(vec)
    
    # Scale to target norm
    return vec / current_norm * target_norm

task_desc = 'image' # for image task
# task_desc = 'text' # for text task
# Load embedding datasets from files
Victim = np.load("./"+task_desc+"/victim_model.npy").astype(np.float32)  # Embeddings from victim_model file
Clean1 = np.load("./"+task_desc+"/clean_model_1.npy").astype(np.float32)  # Embeddings from clean_model_1 file
Clean2 = np.load("./"+task_desc+"/clean_model_2.npy").astype(np.float32)  # Embeddings from clean_model_2 file
Clean3 = np.load("./"+task_desc+"/clean_model_3.npy").astype(np.float32)  # Embeddings from clean_model_3 file
Threat = np.load("./"+task_desc+"/threat_model.npy").astype(np.float32)    # Embeddings from threat_model file

print(f"Loaded {Victim.shape[0]} embeddings from all datasets")

# Define sample sizes for evaluation
sample_sizes = [100, 200, 500, 1000, 2000, 5000]
experiment_count = 0

# Pre-select random indices for consistent sampling across experiments
selected_indices = np.random.choice(Victim.shape[0], 5000, replace=False)

# Create subsets using selected indices
Sub_Victim = Victim[selected_indices]  # Subset from victim_model
Sub_Clean1 = Clean1[selected_indices]  # Subset from clean_model_1
Sub_Clean2 = Clean2[selected_indices]  # Subset from clean_model_2
Sub_Clean3 = Clean3[selected_indices]  # Subset from clean_model_3
Sub_Threat = Threat[selected_indices]  # Subset from threat_model

# Iterate through different sample sizes
for n in sample_sizes:
    print('############################')
    print(f"Processing sample size: {n}")
    experiment_count += 1
    
    # Create subsets of size n from pre-selected data
    Test_Sub_Victim = Sub_Victim[:n] # Subset from Sub_Victim
    Test_Sub_Clean1 = Sub_Clean1[:n] # Subset from Sub_Clean1
    Test_Sub_Clean2 = Sub_Clean2[:n] # Subset from Sub_Clean2
    Test_Sub_Clean3 = Sub_Clean3[:n] # Subset from Sub_Clean3
    Test_Sub_Threat = Sub_Threat[:n] # Subset from Sub_Threat

    # Generate random rotation matrix (orthogonal transformation)
    if task_desc == 'image': emb_dim = 128
    else: emb_dim = 1536
        
    rotation_matrix = np.random.randn(emb_dim, emb_dim)
    u, s, vh = svd(rotation_matrix)
    rotation_matrix = u @ vh  # Ensure orthogonality via SVD

    # Generate random translation vector
    translation_vector = np.random.randn(emb_dim)

    # Apply geometric transformations to threat_model data:
    # 1. Matrix multiplication by rotation matrix
    # 2. Multiply by scaling factor 1.5
    # 3. Add normalized array
    D = 1.5 * (D @ rotation_matrix) + create_normalized_array(5)

    # Normalize threat_model dataset to unit hypersphere
    try:
        # Fit minimal radius sphere to transformed points
        center, radius = fit_min_radius_sphere(D)
        # Normalize points to unit sphere
        D = D / radius
    except Exception as e:
        # Skip normalization if sphere fitting fails
        print(f"Normalization skipped: {str(e)}")
        pass

    # List of clean model embeddings
    clean_models = [Test_Sub_Clean1, Test_Sub_Clean2, Test_Sub_Clean3]  # [clean_model_1, clean_model_2, clean_model_3]
    baseline_similarities = []  # Store pairwise similarities
    
    # Compute pairwise similarities between clean model files
    num_models = len(clean_models)
    for i in range(num_models):
        # Calculate similarity with alignment (fix=True)
        similarity, _, _ = calculate_similarity(
            Test_Sub_Victim, 
            clean_models[i],
            fix=True
        )
        baseline_similarities.append(similarity)
    
    # Compute similarity between transformed threat_model and victim_model
    target_similarity, _, _ = calculate_similarity(Test_Sub_Threat, Test_Sub_Victim, fix=True)
    
    # Perform one-sample t-test:
    # H0: mimic_similarity comes from same distribution as baseline_similarities
    # H1: mimic_similarity differs significantly
    t_statistic, p_value = stats.ttest_1samp(baseline_similarities, target_similarity)
    
    # Set significance threshold
    significance_threshold = 1e-3
    
    # Print experiment results
    print(f"t-statistic: {t_statistic:.4f}, p-value: {p_value:.6f}")
    print(f"Statistically significant difference? {p_value < significance_threshold}")
    print(f"Valid detection: {p_value < significance_threshold}")
    