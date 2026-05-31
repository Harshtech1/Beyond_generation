import numpy as np
from sklearn.mixture import GaussianMixture

class StatisticalFirewall:
    def __init__(self, config):
        """Initializes the Gaussian Mixture Model based on YAML config settings."""
        self.n_components = config['model']['gmm_components']
        self.gmm = GaussianMixture(n_components=self.n_components, covariance_type='full', random_state=42)
        self.threshold = None

    def fit_and_calibrate(self, features_matrix, percentile=5):
        """
        Fits the GMM to the extracted real image features and sets a security
        threshold at the specified percentile to control false-alarm rates.
        """
        print(f"🧠 Fitting {self.n_components}-Component GMM to extracted features...")
        self.gmm.fit(features_matrix)
        
        print("🔒 Calibrating security threshold parameters...")
        scores = self.gmm.score_samples(features_matrix)
        
        # Calculate the boundary fence (e.g., 5th percentile)
        self.threshold = np.percentile(scores, percentile)
        print(f"🛑 Firewall Active! Perimeter Threshold Set At: [ {self.threshold:.2f} ]")
        
        return self.threshold

    def evaluate_sample(self, feature_vector):
        """
        Scores a brand new image's feature vector against the established GMM circles.
        Returns the raw score and a boolean True/False if it passes the firewall.
        """
        if self.threshold is None:
            raise ValueError("Firewall is not calibrated. Run fit_and_calibrate first.")
            
        score = self.gmm.score_samples(feature_vector)[0]
        is_authentic = score >= self.threshold
        return score, is_authentic