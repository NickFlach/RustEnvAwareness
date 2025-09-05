//! Predictive modeling with linear regression for time series prediction
//! 
//! Features:
//! - Linear regression with closed-form solution
//! - R-squared confidence calculation
//! - Configurable prediction horizon
//! - Efficient sliding window implementation

use std::collections::VecDeque;
use serde::{Deserialize, Serialize};

/// Prediction trend direction
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum Trend {
    Increasing,
    Decreasing,
    Stable,
}

/// Result of prediction analysis
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictionResult {
    pub trend: Trend,
    pub confidence: f32,
    pub slope: f32,
    pub predicted_value: f32,
    pub r_squared: f32,
}

/// Linear regression predictor for time series data
pub struct Predictor {
    // Historical data for trend analysis
    history: VecDeque<f32>,
    window_size: usize,
    
    // Regression parameters
    slope: f32,
    intercept: f32,
    r_squared: f32,
    
    // Prediction settings
    prediction_horizon: usize,
    stability_threshold: f32,
    
    // Pre-allocated buffers for performance
    x_values: Vec<f32>,
    y_values: Vec<f32>,
}

impl Predictor {
    /// Create a new predictor
    pub fn new(window_size: usize) -> Self {
        let window_size = window_size.max(5); // Minimum window size for regression
        
        Self {
            history: VecDeque::with_capacity(window_size),
            window_size,
            slope: 0.0,
            intercept: 0.0,
            r_squared: 0.0,
            prediction_horizon: 1,
            stability_threshold: 0.01, // 1% threshold for stability
            x_values: Vec::with_capacity(window_size),
            y_values: Vec::with_capacity(window_size),
        }
    }
    
    /// Predict trend based on input features
    pub fn predict(&mut self, features: &[f32]) -> PredictionResult {
        // Use first feature as primary signal for trend analysis
        let signal = features.first().copied().unwrap_or(0.0);
        
        // Add to history
        self.add_to_history(signal);
        
        // Need sufficient data for regression
        if self.history.len() < 3 {
            return PredictionResult {
                trend: Trend::Stable,
                confidence: 0.0,
                slope: 0.0,
                predicted_value: signal,
                r_squared: 0.0,
            };
        }
        
        // Perform linear regression
        self.update_regression();
        
        // Predict next value
        let next_x = self.history.len() as f32;
        let predicted_value = self.slope * next_x + self.intercept;
        
        // Determine trend
        let trend = self.determine_trend();
        
        // Calculate confidence based on R-squared and trend strength
        let trend_strength = self.slope.abs();
        let confidence = (self.r_squared * trend_strength).min(1.0);
        
        PredictionResult {
            trend,
            confidence,
            slope: self.slope,
            predicted_value,
            r_squared: self.r_squared,
        }
    }
    
    /// Add data point to history
    fn add_to_history(&mut self, value: f32) {
        if self.history.len() >= self.window_size {
            self.history.pop_front();
        }
        self.history.push_back(value);
    }
    
    /// Update linear regression parameters
    fn update_regression(&mut self) {
        let n = self.history.len();
        if n < 2 {
            return;
        }
        
        // Prepare data for regression
        self.x_values.clear();
        self.y_values.clear();
        
        for (i, &value) in self.history.iter().enumerate() {
            self.x_values.push(i as f32);
            self.y_values.push(value);
        }
        
        // Calculate means
        let x_mean = self.x_values.iter().sum::<f32>() / n as f32;
        let y_mean = self.y_values.iter().sum::<f32>() / n as f32;
        
        // Calculate slope and intercept using least squares
        let mut numerator = 0.0;
        let mut denominator = 0.0;
        
        for i in 0..n {
            let x_diff = self.x_values[i] - x_mean;
            let y_diff = self.y_values[i] - y_mean;
            numerator += x_diff * y_diff;
            denominator += x_diff * x_diff;
        }
        
        if denominator.abs() > 1e-10 {
            self.slope = numerator / denominator;
            self.intercept = y_mean - self.slope * x_mean;
        } else {
            self.slope = 0.0;
            self.intercept = y_mean;
        }
        
        // Calculate R-squared
        self.r_squared = self.calculate_r_squared();
    }
    
    /// Calculate R-squared (coefficient of determination)
    fn calculate_r_squared(&self) -> f32 {
        if self.y_values.len() < 2 {
            return 0.0;
        }
        
        let y_mean = self.y_values.iter().sum::<f32>() / self.y_values.len() as f32;
        
        let mut ss_res = 0.0; // Sum of squares of residuals
        let mut ss_tot = 0.0; // Total sum of squares
        
        for i in 0..self.y_values.len() {
            let x = self.x_values[i];
            let y_actual = self.y_values[i];
            let y_predicted = self.slope * x + self.intercept;
            
            ss_res += (y_actual - y_predicted).powi(2);
            ss_tot += (y_actual - y_mean).powi(2);
        }
        
        if ss_tot.abs() > 1e-10 {
            (1.0 - ss_res / ss_tot).max(0.0)
        } else {
            0.0
        }
    }
    
    /// Determine trend direction
    fn determine_trend(&self) -> Trend {
        if self.slope.abs() < self.stability_threshold {
            Trend::Stable
        } else if self.slope > 0.0 {
            Trend::Increasing
        } else {
            Trend::Decreasing
        }
    }
    
    /// Set prediction horizon
    pub fn set_prediction_horizon(&mut self, horizon: usize) {
        self.prediction_horizon = horizon.max(1);
    }
    
    /// Get prediction horizon
    pub fn get_prediction_horizon(&self) -> usize {
        self.prediction_horizon
    }
    
    /// Set stability threshold
    pub fn set_stability_threshold(&mut self, threshold: f32) {
        self.stability_threshold = threshold.abs();
    }
    
    /// Get current regression parameters
    pub fn get_regression_params(&self) -> (f32, f32, f32) {
        (self.slope, self.intercept, self.r_squared)
    }
    
    /// Predict multiple steps ahead
    pub fn predict_ahead(&self, steps: usize) -> Vec<f32> {
        let mut predictions = Vec::with_capacity(steps);
        let start_x = self.history.len() as f32;
        
        for i in 0..steps {
            let x = start_x + i as f32;
            let prediction = self.slope * x + self.intercept;
            predictions.push(prediction);
        }
        
        predictions
    }
    
    /// Reset predictor state
    pub fn reset(&mut self) {
        self.history.clear();
        self.slope = 0.0;
        self.intercept = 0.0;
        self.r_squared = 0.0;
    }
    
    /// Check if predictor has enough data
    pub fn is_ready(&self) -> bool {
        self.history.len() >= 3
    }
    
    /// Get current window size
    pub fn get_window_size(&self) -> usize {
        self.window_size
    }
    
    /// Get historical data (for analysis)
    pub fn get_history(&self) -> Vec<f32> {
        self.history.iter().copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_predictor_creation() {
        let predictor = Predictor::new(10);
        assert_eq!(predictor.get_window_size(), 10);
        assert!(!predictor.is_ready());
    }
    
    #[test]
    fn test_linear_trend_detection() {
        let mut predictor = Predictor::new(10);
        
        // Add increasing sequence
        for i in 0..8 {
            let features = vec![i as f32];
            predictor.predict(&features);
        }
        
        let result = predictor.predict(&vec![8.0]);
        if predictor.is_ready() {
            assert_eq!(result.trend, Trend::Increasing);
            assert!(result.slope > 0.0);
        }
    }
    
    #[test]
    fn test_decreasing_trend() {
        let mut predictor = Predictor::new(10);
        
        // Add decreasing sequence
        for i in 0..8 {
            let features = vec![10.0 - i as f32];
            predictor.predict(&features);
        }
        
        let result = predictor.predict(&vec![2.0]);
        if predictor.is_ready() {
            assert_eq!(result.trend, Trend::Decreasing);
            assert!(result.slope < 0.0);
        }
    }
    
    #[test]
    fn test_stable_trend() {
        let mut predictor = Predictor::new(10);
        predictor.set_stability_threshold(0.1);
        
        // Add stable sequence
        for _ in 0..8 {
            let features = vec![5.0];
            predictor.predict(&features);
        }
        
        let result = predictor.predict(&vec![5.0]);
        if predictor.is_ready() {
            assert_eq!(result.trend, Trend::Stable);
            assert!(result.slope.abs() < 0.1);
        }
    }
    
    #[test]
    fn test_r_squared_calculation() {
        let mut predictor = Predictor::new(10);
        
        // Perfect linear relationship
        for i in 0..6 {
            let features = vec![i as f32 * 2.0]; // y = 2x
            predictor.predict(&features);
        }
        
        let (_slope, _intercept, r_squared) = predictor.get_regression_params();
        
        // Should have high R-squared for perfect linear relationship
        if predictor.is_ready() {
            assert!(r_squared > 0.9);
        }
    }
    
    #[test]
    fn test_prediction_ahead() {
        let mut predictor = Predictor::new(10);
        
        // Add linear sequence
        for i in 0..5 {
            let features = vec![i as f32];
            predictor.predict(&features);
        }
        
        let predictions = predictor.predict_ahead(3);
        assert_eq!(predictions.len(), 3);
        
        // For linear sequence, predictions should continue the trend
        if predictor.is_ready() && predictions.len() >= 2 {
            assert!(predictions[1] > predictions[0]); // Should be increasing
        }
    }
    
    #[test]
    fn test_threshold_setting() {
        let mut predictor = Predictor::new(10);
        
        predictor.set_stability_threshold(0.05);
        assert_eq!(predictor.stability_threshold, 0.05);
        
        predictor.set_prediction_horizon(5);
        assert_eq!(predictor.get_prediction_horizon(), 5);
    }
    
    #[test]
    fn test_reset() {
        let mut predictor = Predictor::new(10);
        
        // Add some data
        for i in 0..5 {
            let features = vec![i as f32];
            predictor.predict(&features);
        }
        
        assert!(predictor.history.len() > 0);
        
        predictor.reset();
        
        assert_eq!(predictor.history.len(), 0);
        assert!(!predictor.is_ready());
        
        let (slope, intercept, r_squared) = predictor.get_regression_params();
        assert_eq!(slope, 0.0);
        assert_eq!(intercept, 0.0);
        assert_eq!(r_squared, 0.0);
    }
    
    #[test]
    fn test_confidence_calculation() {
        let mut predictor = Predictor::new(10);
        
        // Add noisy data
        let values = vec![1.0, 1.1, 0.9, 1.2, 0.8, 1.3];
        for value in values {
            let features = vec![value];
            predictor.predict(&features);
        }
        
        let result = predictor.predict(&vec![1.1]);
        
        // Noisy data should have lower confidence
        if predictor.is_ready() {
            assert!(result.confidence >= 0.0 && result.confidence <= 1.0);
        }
    }
    
    #[test]
    fn test_window_management() {
        let mut predictor = Predictor::new(5); // Small window
        
        // Add more data than window size
        for i in 0..10 {
            let features = vec![i as f32];
            predictor.predict(&features);
        }
        
        // Should not exceed window size
        assert!(predictor.history.len() <= 5);
        
        // Should contain most recent data
        let history = predictor.get_history();
        if !history.is_empty() {
            assert!(history.contains(&9.0)); // Most recent value
        }
    }
}