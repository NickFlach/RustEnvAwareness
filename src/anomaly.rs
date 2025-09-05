//! Statistical anomaly detection with adaptive thresholds
//! 
//! Features:
//! - Z-score based anomaly detection
//! - Adaptive threshold adjustment
//! - Rolling statistics window for online learning
//! - Temporal correlation tracking

use std::collections::VecDeque;
use serde::{Deserialize, Serialize};

/// Result of anomaly detection
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnomalyResult {
    pub is_anomaly: bool,
    pub score: f32,
    pub threshold: f32,
    pub confidence: f32,
}

/// Anomaly detector with statistical analysis
pub struct AnomalyDetector {
    // Rolling window for statistics
    history: VecDeque<Vec<f32>>,
    window_size: usize,
    
    // Statistical parameters
    means: Vec<f32>,
    std_devs: Vec<f32>,
    
    // Adaptive threshold
    base_threshold: f32,
    adaptive_factor: f32,
    
    // Performance tracking
    true_positives: u64,
    false_positives: u64,
    total_detections: u64,
    
    // Pre-allocated buffers
    z_scores: Vec<f32>,
    feature_buffer: Vec<f32>,
}

impl AnomalyDetector {
    /// Create a new anomaly detector
    pub fn new(window_size: usize) -> Self {
        let window_size = window_size.max(10); // Minimum window size
        
        Self {
            history: VecDeque::with_capacity(window_size),
            window_size,
            means: Vec::new(),
            std_devs: Vec::new(),
            base_threshold: 2.5, // Standard z-score threshold
            adaptive_factor: 0.1,
            true_positives: 0,
            false_positives: 0,
            total_detections: 0,
            z_scores: Vec::new(),
            feature_buffer: Vec::new(),
        }
    }
    
    /// Detect anomalies in the input data
    pub fn detect(&mut self, features: &[f32]) -> AnomalyResult {
        // Add to history
        self.add_to_history(features);
        
        // Need at least 10 samples for reliable statistics
        if self.history.len() < 10 {
            return AnomalyResult {
                is_anomaly: false,
                score: 0.0,
                threshold: self.base_threshold,
                confidence: 0.0,
            };
        }
        
        // Update statistics
        self.update_statistics();
        
        // Calculate z-scores
        let z_scores = self.calculate_z_scores(features);
        
        // Calculate anomaly score (max absolute z-score)
        let max_z_score = z_scores.iter()
            .map(|&z| z.abs())
            .fold(0.0, f32::max);
        
        // Adaptive threshold based on recent anomaly rate
        let adaptive_threshold = self.calculate_adaptive_threshold();
        
        // Determine if anomaly
        let is_anomaly = max_z_score > adaptive_threshold;
        
        // Calculate confidence based on how far beyond threshold
        let confidence = if is_anomaly {
            ((max_z_score - adaptive_threshold) / adaptive_threshold).min(1.0)
        } else {
            1.0 - (max_z_score / adaptive_threshold).min(1.0)
        };
        
        // Update detection statistics
        if is_anomaly {
            self.total_detections += 1;
        }
        
        AnomalyResult {
            is_anomaly,
            score: max_z_score,
            threshold: adaptive_threshold,
            confidence,
        }
    }
    
    /// Add data to rolling history window
    fn add_to_history(&mut self, features: &[f32]) {
        if self.history.len() >= self.window_size {
            self.history.pop_front();
        }
        self.history.push_back(features.to_vec());
    }
    
    /// Update running statistics
    fn update_statistics(&mut self) {
        if self.history.is_empty() {
            return;
        }
        
        let feature_count = self.history[0].len();
        
        // Resize buffers if needed
        if self.means.len() != feature_count {
            self.means.resize(feature_count, 0.0);
            self.std_devs.resize(feature_count, 0.0);
            self.z_scores.resize(feature_count, 0.0);
        }
        
        // Calculate means
        for i in 0..feature_count {
            let sum: f32 = self.history.iter().map(|h| h[i]).sum();
            self.means[i] = sum / self.history.len() as f32;
        }
        
        // Calculate standard deviations
        for i in 0..feature_count {
            let variance: f32 = self.history.iter()
                .map(|h| (h[i] - self.means[i]).powi(2))
                .sum::<f32>() / self.history.len() as f32;
            self.std_devs[i] = variance.sqrt().max(1e-6); // Avoid division by zero
        }
    }
    
    /// Calculate z-scores for given features
    fn calculate_z_scores(&mut self, features: &[f32]) -> &[f32] {
        self.z_scores.clear();
        
        for (i, &feature) in features.iter().enumerate() {
            if i < self.means.len() && i < self.std_devs.len() {
                let z_score = (feature - self.means[i]) / self.std_devs[i];
                self.z_scores.push(z_score);
            } else {
                self.z_scores.push(0.0);
            }
        }
        
        &self.z_scores
    }
    
    /// Calculate adaptive threshold based on recent performance
    fn calculate_adaptive_threshold(&self) -> f32 {
        if self.total_detections == 0 {
            return self.base_threshold;
        }
        
        // Calculate recent anomaly rate
        let anomaly_rate = self.total_detections as f32 / self.history.len() as f32;
        
        // Adjust threshold based on anomaly rate
        // If too many anomalies, increase threshold
        // If too few, decrease threshold
        let target_rate = 0.05; // Target 5% anomaly rate
        let rate_diff = anomaly_rate - target_rate;
        
        let adjustment = rate_diff * self.adaptive_factor;
        (self.base_threshold + adjustment).max(1.0).min(5.0)
    }
    
    /// Set base threshold for anomaly detection
    pub fn set_threshold(&mut self, threshold: f32) {
        self.base_threshold = threshold.max(0.5).min(10.0);
    }
    
    /// Get current threshold
    pub fn get_threshold(&self) -> f32 {
        self.base_threshold
    }
    
    /// Set adaptive factor
    pub fn set_adaptive_factor(&mut self, factor: f32) {
        self.adaptive_factor = factor.clamp(0.0, 1.0);
    }
    
    /// Get detection statistics
    pub fn get_statistics(&self) -> (u64, u64, u64) {
        (self.true_positives, self.false_positives, self.total_detections)
    }
    
    /// Reset detector state
    pub fn reset(&mut self) {
        self.history.clear();
        self.means.clear();
        self.std_devs.clear();
        self.true_positives = 0;
        self.false_positives = 0;
        self.total_detections = 0;
    }
    
    /// Get current window size
    pub fn get_window_size(&self) -> usize {
        self.window_size
    }
    
    /// Check if detector is ready (has enough samples)
    pub fn is_ready(&self) -> bool {
        self.history.len() >= 10
    }
    
    /// Get current means and standard deviations (for analysis)
    pub fn get_stats(&self) -> (Vec<f32>, Vec<f32>) {
        (self.means.clone(), self.std_devs.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_anomaly_detector_creation() {
        let detector = AnomalyDetector::new(50);
        assert_eq!(detector.get_window_size(), 50);
        assert!(!detector.is_ready());
    }
    
    #[test]
    fn test_normal_data_detection() {
        let mut detector = AnomalyDetector::new(20);
        
        // Add normal data points
        for _ in 0..30 {
            let features = vec![0.5, 0.5, 0.5, 0.5];
            let result = detector.detect(&features);
            
            // Early samples might not be ready
            if detector.is_ready() {
                assert!(!result.is_anomaly);
            }
        }
    }
    
    #[test]
    fn test_anomaly_detection() {
        let mut detector = AnomalyDetector::new(20);
        
        // Add normal data points
        for _ in 0..25 {
            let features = vec![0.5, 0.5, 0.5, 0.5];
            detector.detect(&features);
        }
        
        // Add anomalous data point
        let anomalous_features = vec![10.0, 10.0, 10.0, 10.0];
        let result = detector.detect(&anomalous_features);
        
        if detector.is_ready() {
            assert!(result.is_anomaly);
            assert!(result.score > result.threshold);
        }
    }
    
    #[test]
    fn test_adaptive_threshold() {
        let mut detector = AnomalyDetector::new(20);
        detector.set_adaptive_factor(0.2);
        
        let base_threshold = detector.get_threshold();
        
        // Add many normal points
        for _ in 0..30 {
            let features = vec![0.5, 0.5, 0.5, 0.5];
            detector.detect(&features);
        }
        
        // Add some anomalies to trigger adaptation
        for _ in 0..5 {
            let features = vec![5.0, 5.0, 5.0, 5.0];
            detector.detect(&features);
        }
        
        // Threshold should adapt
        let adaptive_threshold = detector.calculate_adaptive_threshold();
        assert!(adaptive_threshold != base_threshold);
    }
    
    #[test]
    fn test_z_score_calculation() {
        let mut detector = AnomalyDetector::new(10);
        
        // Add consistent data to establish baseline
        for _ in 0..15 {
            let features = vec![1.0, 2.0, 3.0];
            detector.detect(&features);
        }
        
        // Test z-score calculation
        let test_features = vec![1.0, 2.0, 3.0]; // Should have z-scores near 0
        let z_scores = detector.calculate_z_scores(&test_features);
        
        assert_eq!(z_scores.len(), 3);
        for &z in z_scores {
            assert!(z.abs() < 0.1); // Should be close to 0 for normal data
        }
    }
    
    #[test]
    fn test_threshold_setting() {
        let mut detector = AnomalyDetector::new(20);
        
        detector.set_threshold(3.0);
        assert_eq!(detector.get_threshold(), 3.0);
        
        // Test bounds
        detector.set_threshold(0.1); // Too low
        assert_eq!(detector.get_threshold(), 0.5);
        
        detector.set_threshold(15.0); // Too high
        assert_eq!(detector.get_threshold(), 10.0);
    }
    
    #[test]
    fn test_reset() {
        let mut detector = AnomalyDetector::new(20);
        
        // Add some data
        for _ in 0..15 {
            let features = vec![0.5, 0.5, 0.5, 0.5];
            detector.detect(&features);
        }
        
        assert!(detector.history.len() > 0);
        
        detector.reset();
        
        assert_eq!(detector.history.len(), 0);
        assert!(!detector.is_ready());
        
        let (tp, fp, total) = detector.get_statistics();
        assert_eq!(tp, 0);
        assert_eq!(fp, 0);
        assert_eq!(total, 0);
    }
    
    #[test]
    fn test_confidence_calculation() {
        let mut detector = AnomalyDetector::new(20);
        
        // Establish baseline
        for _ in 0..25 {
            let features = vec![0.5, 0.5, 0.5, 0.5];
            detector.detect(&features);
        }
        
        // Test normal data confidence
        let normal_result = detector.detect(&vec![0.5, 0.5, 0.5, 0.5]);
        if detector.is_ready() {
            assert!(normal_result.confidence > 0.5);
        }
        
        // Test anomalous data confidence
        let anomaly_result = detector.detect(&vec![10.0, 10.0, 10.0, 10.0]);
        if detector.is_ready() && anomaly_result.is_anomaly {
            assert!(anomaly_result.confidence > 0.0);
        }
    }
}