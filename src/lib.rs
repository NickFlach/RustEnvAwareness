//! Genesis Environmental Awareness System - High-Performance Rust Implementation
//! 
//! A blazing-fast system for real-time environmental awareness in embodied AI applications.
//! Features sensor fusion, spatial mapping, anomaly detection, and predictive modeling.

pub mod neural;
pub mod spatial;
pub mod sensors;
pub mod anomaly;
pub mod predictor;

use std::time::{Duration, Instant};
use std::collections::VecDeque;
use serde::{Deserialize, Serialize};

// Re-export main types
pub use neural::NeuralNetwork;
pub use spatial::{SpatialGraph, Point3D};
pub use sensors::{SensorData, SensorFusion};
pub use anomaly::{AnomalyDetector, AnomalyResult};
pub use predictor::{Predictor, PredictionResult, Trend};

/// Main processing result for each cycle
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessingResult {
    pub cycle: u64,
    pub confidence: f32,
    pub processing_us: u64,
    pub anomaly_detected: bool,
    pub anomaly_score: f32,
    pub prediction: Option<PredictionResult>,
    pub spatial_points: usize,
    pub memory_usage_mb: f64,
}

/// Performance metrics for the system
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerformanceMetrics {
    pub avg_processing_us: f64,
    pub p50_processing_us: u64,
    pub p95_processing_us: u64,
    pub p99_processing_us: u64,
    pub processing_rate_hz: f64,
    pub memory_usage_mb: f64,
    pub total_cycles: u64,
}

/// Main Environmental Awareness System
pub struct EnvironmentalAwarenessSystem {
    neural_network: NeuralNetwork,
    spatial_graph: SpatialGraph,
    sensor_fusion: SensorFusion,
    anomaly_detector: AnomalyDetector,
    predictor: Predictor,
    
    // Performance tracking
    cycle_count: u64,
    processing_times: VecDeque<u64>,
    last_update: Instant,
    
    // Configuration
    buffer_capacity: usize,
    processing_capacity: usize,
}

impl Default for EnvironmentalAwarenessSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl EnvironmentalAwarenessSystem {
    /// Create a new system with default capacity
    pub fn new() -> Self {
        Self::with_capacity(1000, 10000)
    }
    
    /// Create a new system with specified capacities
    pub fn with_capacity(buffer_capacity: usize, processing_capacity: usize) -> Self {
        Self {
            neural_network: NeuralNetwork::new(4, 8, 1),
            spatial_graph: SpatialGraph::with_capacity(processing_capacity),
            sensor_fusion: SensorFusion::new(),
            anomaly_detector: AnomalyDetector::new(buffer_capacity / 10),
            predictor: Predictor::new(buffer_capacity / 20),
            
            cycle_count: 0,
            processing_times: VecDeque::with_capacity(buffer_capacity),
            last_update: Instant::now(),
            
            buffer_capacity,
            processing_capacity,
        }
    }
    
    /// Warmup the system with specified iterations for consistent performance
    pub fn warmup(&mut self, iterations: usize) {
        for _ in 0..iterations {
            let _ = self.run_cycle();
        }
        // Clear warmup data
        self.cycle_count = 0;
        self.processing_times.clear();
        self.last_update = Instant::now();
    }
    
    /// Run a single processing cycle
    pub fn run_cycle(&mut self) -> ProcessingResult {
        let start = Instant::now();
        self.cycle_count += 1;
        
        // Generate or receive sensor data
        let sensor_data = self.sensor_fusion.generate_sensor_data();
        
        // Fuse sensor data
        let fused_data = self.sensor_fusion.fuse_data(&sensor_data);
        
        // Neural processing
        let neural_output = self.neural_network.forward(&fused_data);
        let confidence = neural_output[0];
        
        // Spatial processing
        let position = Point3D {
            x: fused_data[0] as f64,
            y: fused_data[1] as f64,
            z: fused_data[2] as f64,
        };
        self.spatial_graph.add_point(position);
        let neighbors = self.spatial_graph.find_neighbors(&position, 5);
        
        // Anomaly detection
        let anomaly_result = self.anomaly_detector.detect(&fused_data);
        
        // Prediction
        let prediction = if self.cycle_count % 10 == 0 {
            Some(self.predictor.predict(&fused_data))
        } else {
            None
        };
        
        // Record processing time
        let processing_time = start.elapsed().as_micros() as u64;
        self.processing_times.push_back(processing_time);
        if self.processing_times.len() > self.buffer_capacity {
            self.processing_times.pop_front();
        }
        
        // Estimate memory usage (simplified)
        let memory_usage_mb = self.estimate_memory_usage();
        
        ProcessingResult {
            cycle: self.cycle_count,
            confidence,
            processing_us: processing_time,
            anomaly_detected: anomaly_result.is_anomaly,
            anomaly_score: anomaly_result.score,
            prediction,
            spatial_points: neighbors.len(),
            memory_usage_mb,
        }
    }
    
    /// Get performance metrics
    pub fn get_metrics(&self) -> PerformanceMetrics {
        let times: Vec<u64> = self.processing_times.iter().cloned().collect();
        
        if times.is_empty() {
            return PerformanceMetrics {
                avg_processing_us: 0.0,
                p50_processing_us: 0,
                p95_processing_us: 0,
                p99_processing_us: 0,
                processing_rate_hz: 0.0,
                memory_usage_mb: 0.0,
                total_cycles: self.cycle_count,
            };
        }
        
        let mut sorted_times = times.clone();
        sorted_times.sort_unstable();
        
        let avg = times.iter().sum::<u64>() as f64 / times.len() as f64;
        let p50 = percentile(&sorted_times, 50);
        let p95 = percentile(&sorted_times, 95);
        let p99 = percentile(&sorted_times, 99);
        
        let elapsed = self.last_update.elapsed().as_secs_f64();
        let rate = if elapsed > 0.0 {
            self.cycle_count as f64 / elapsed
        } else {
            0.0
        };
        
        PerformanceMetrics {
            avg_processing_us: avg,
            p50_processing_us: p50,
            p95_processing_us: p95,
            p99_processing_us: p99,
            processing_rate_hz: rate,
            memory_usage_mb: self.estimate_memory_usage(),
            total_cycles: self.cycle_count,
        }
    }
    
    /// Estimate memory usage in MB
    fn estimate_memory_usage(&self) -> f64 {
        let base_size = std::mem::size_of::<Self>();
        let processing_times_size = self.processing_times.len() * std::mem::size_of::<u64>();
        let spatial_size = self.spatial_graph.estimate_size();
        let sensor_size = std::mem::size_of::<SensorFusion>();
        let neural_size = self.neural_network.estimate_size();
        
        (base_size + processing_times_size + spatial_size + sensor_size + neural_size) as f64 / (1024.0 * 1024.0)
    }
}

/// Calculate percentile from sorted data
fn percentile(sorted_data: &[u64], p: u8) -> u64 {
    if sorted_data.is_empty() {
        return 0;
    }
    
    let idx = ((p as f64 / 100.0) * (sorted_data.len() - 1) as f64) as usize;
    sorted_data[idx.min(sorted_data.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_system_creation() {
        let system = EnvironmentalAwarenessSystem::new();
        assert_eq!(system.cycle_count, 0);
    }
    
    #[test]
    fn test_run_cycle() {
        let mut system = EnvironmentalAwarenessSystem::new();
        let result = system.run_cycle();
        
        assert_eq!(result.cycle, 1);
        assert!(result.confidence >= 0.0 && result.confidence <= 1.0);
        assert!(result.processing_us > 0);
    }
    
    #[test]
    fn test_metrics() {
        let mut system = EnvironmentalAwarenessSystem::new();
        
        // Run several cycles
        for _ in 0..10 {
            system.run_cycle();
        }
        
        let metrics = system.get_metrics();
        assert_eq!(metrics.total_cycles, 10);
        assert!(metrics.avg_processing_us > 0.0);
    }
    
    #[test]
    fn test_percentile_calculation() {
        let data = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        assert_eq!(percentile(&data, 50), 5);
        assert_eq!(percentile(&data, 90), 9);
        assert_eq!(percentile(&data, 99), 10);
    }
}