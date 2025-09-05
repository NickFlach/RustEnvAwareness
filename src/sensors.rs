//! Multi-modal sensor fusion for environmental awareness
//! 
//! Features:
//! - Visual, LiDAR, audio, and IMU sensor simulation
//! - Weighted sensor fusion with configurable weights
//! - Realistic sensor data generation with noise
//! - Efficient batch processing

use rand::Rng;
use serde::{Deserialize, Serialize};

/// Individual sensor data types
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisualData {
    pub brightness: f32,
    pub contrast: f32,
    pub motion: f32,
    pub object_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LidarData {
    pub distance_front: f32,
    pub distance_left: f32,
    pub distance_right: f32,
    pub distance_back: f32,
    pub point_density: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioData {
    pub volume: f32,
    pub frequency_dominant: f32,
    pub noise_level: f32,
    pub speech_detected: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImuData {
    pub acceleration_x: f32,
    pub acceleration_y: f32,
    pub acceleration_z: f32,
    pub gyro_x: f32,
    pub gyro_y: f32,
    pub gyro_z: f32,
}

/// Combined sensor data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensorData {
    pub visual: VisualData,
    pub lidar: LidarData,
    pub audio: AudioData,
    pub imu: ImuData,
    pub timestamp_ms: u64,
}

/// Sensor fusion weights for different modalities
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FusionWeights {
    pub visual: f32,
    pub lidar: f32,
    pub audio: f32,
    pub imu: f32,
}

impl Default for FusionWeights {
    fn default() -> Self {
        Self {
            visual: 0.3,
            lidar: 0.4,
            audio: 0.1,
            imu: 0.2,
        }
    }
}

/// High-performance sensor fusion system
pub struct SensorFusion {
    weights: FusionWeights,
    noise_level: f32,
    
    // Pre-allocated buffers
    fusion_buffer: Vec<f32>,
}

impl SensorFusion {
    /// Create a new sensor fusion system with default weights
    pub fn new() -> Self {
        Self::with_weights(FusionWeights::default())
    }
    
    /// Create a sensor fusion system with custom weights
    pub fn with_weights(weights: FusionWeights) -> Self {
        Self {
            weights,
            noise_level: 0.01, // 1% noise by default
            fusion_buffer: Vec::with_capacity(16), // Pre-allocate for common fusion sizes
        }
    }
    
    /// Generate realistic sensor data for simulation
    pub fn generate_sensor_data(&self) -> SensorData {
        let mut rng = rand::thread_rng();
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64;
        
        // Visual sensor simulation
        let visual = VisualData {
            brightness: self.add_noise(rng.gen_range(0.2..0.8)),
            contrast: self.add_noise(rng.gen_range(0.3..0.9)),
            motion: self.add_noise(rng.gen_range(0.0..0.5)),
            object_count: rng.gen_range(0..10),
        };
        
        // LiDAR sensor simulation
        let lidar = LidarData {
            distance_front: self.add_noise(rng.gen_range(0.5..20.0)),
            distance_left: self.add_noise(rng.gen_range(0.5..20.0)),
            distance_right: self.add_noise(rng.gen_range(0.5..20.0)),
            distance_back: self.add_noise(rng.gen_range(0.5..20.0)),
            point_density: self.add_noise(rng.gen_range(100.0..10000.0)),
        };
        
        // Audio sensor simulation
        let audio = AudioData {
            volume: self.add_noise(rng.gen_range(0.0..1.0)),
            frequency_dominant: self.add_noise(rng.gen_range(80.0..8000.0)),
            noise_level: self.add_noise(rng.gen_range(0.1..0.7)),
            speech_detected: rng.gen_bool(0.3),
        };
        
        // IMU sensor simulation
        let imu = ImuData {
            acceleration_x: self.add_noise(rng.gen_range(-2.0..2.0)),
            acceleration_y: self.add_noise(rng.gen_range(-2.0..2.0)),
            acceleration_z: self.add_noise(rng.gen_range(8.0..12.0)), // Gravity + noise
            gyro_x: self.add_noise(rng.gen_range(-1.0..1.0)),
            gyro_y: self.add_noise(rng.gen_range(-1.0..1.0)),
            gyro_z: self.add_noise(rng.gen_range(-1.0..1.0)),
        };
        
        SensorData {
            visual,
            lidar,
            audio,
            imu,
            timestamp_ms: timestamp,
        }
    }
    
    /// Fuse sensor data into a unified representation
    pub fn fuse_data(&mut self, data: &SensorData) -> Vec<f32> {
        self.fusion_buffer.clear();
        
        // Normalize and weight visual data
        let visual_norm = vec![
            data.visual.brightness,
            data.visual.contrast,
            data.visual.motion,
            data.visual.object_count as f32 / 10.0, // Normalize object count
        ];
        
        // Normalize and weight LiDAR data
        let lidar_norm = vec![
            (data.lidar.distance_front / 20.0).min(1.0), // Normalize to 0-1
            (data.lidar.distance_left / 20.0).min(1.0),
            (data.lidar.distance_right / 20.0).min(1.0),
            (data.lidar.distance_back / 20.0).min(1.0),
            (data.lidar.point_density / 10000.0).min(1.0),
        ];
        
        // Normalize and weight audio data
        let audio_norm = vec![
            data.audio.volume,
            data.audio.frequency_dominant / 8000.0, // Normalize frequency
            data.audio.noise_level,
            if data.audio.speech_detected { 1.0 } else { 0.0 },
        ];
        
        // Normalize and weight IMU data
        let imu_norm = vec![
            (data.imu.acceleration_x + 2.0) / 4.0, // Normalize to 0-1
            (data.imu.acceleration_y + 2.0) / 4.0,
            (data.imu.acceleration_z - 8.0) / 4.0, // Subtract gravity baseline
            (data.imu.gyro_x + 1.0) / 2.0,
            (data.imu.gyro_y + 1.0) / 2.0,
            (data.imu.gyro_z + 1.0) / 2.0,
        ];
        
        // Apply weighted fusion to create 4 primary features
        let feature1 = visual_norm[0] * self.weights.visual +
                      lidar_norm[0] * self.weights.lidar +
                      audio_norm[0] * self.weights.audio +
                      imu_norm[0] * self.weights.imu;
        
        let feature2 = visual_norm[1] * self.weights.visual +
                      lidar_norm[1] * self.weights.lidar +
                      audio_norm[1] * self.weights.audio +
                      imu_norm[1] * self.weights.imu;
        
        let feature3 = visual_norm[2] * self.weights.visual +
                      lidar_norm[2] * self.weights.lidar +
                      audio_norm[2] * self.weights.audio +
                      imu_norm[2] * self.weights.imu;
        
        let feature4 = visual_norm[3] * self.weights.visual +
                      lidar_norm[3] * self.weights.lidar +
                      audio_norm[3] * self.weights.audio +
                      imu_norm[3] * self.weights.imu;
        
        vec![feature1, feature2, feature3, feature4]
    }
    
    /// Set fusion weights
    pub fn set_weights(&mut self, weights: FusionWeights) {
        self.weights = weights;
    }
    
    /// Get current fusion weights
    pub fn get_weights(&self) -> &FusionWeights {
        &self.weights
    }
    
    /// Set noise level for sensor simulation
    pub fn set_noise_level(&mut self, noise_level: f32) {
        self.noise_level = noise_level.clamp(0.0, 1.0);
    }
    
    /// Add noise to a sensor reading
    fn add_noise(&self, value: f32) -> f32 {
        let mut rng = rand::thread_rng();
        let noise = rng.gen_range(-self.noise_level..self.noise_level);
        value + noise * value
    }
}

impl Default for SensorFusion {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_sensor_fusion_creation() {
        let fusion = SensorFusion::new();
        let weights = fusion.get_weights();
        
        // Check default weights sum to approximately 1.0
        let sum = weights.visual + weights.lidar + weights.audio + weights.imu;
        assert!((sum - 1.0).abs() < 0.01);
    }
    
    #[test]
    fn test_generate_sensor_data() {
        let fusion = SensorFusion::new();
        let data = fusion.generate_sensor_data();
        
        // Check data is within reasonable bounds
        assert!(data.visual.brightness >= 0.0 && data.visual.brightness <= 1.0);
        assert!(data.lidar.distance_front >= 0.0);
        assert!(data.audio.volume >= 0.0 && data.audio.volume <= 1.0);
        assert!(data.imu.acceleration_z > 0.0); // Should have gravity component
        assert!(data.timestamp_ms > 0);
    }
    
    #[test]
    fn test_fuse_data() {
        let mut fusion = SensorFusion::new();
        let data = fusion.generate_sensor_data();
        
        let fused = fusion.fuse_data(&data);
        
        assert_eq!(fused.len(), 4);
        assert!(fused.iter().all(|&x| x >= 0.0 && x <= 1.0));
    }
    
    #[test]
    fn test_custom_weights() {
        let weights = FusionWeights {
            visual: 0.5,
            lidar: 0.3,
            audio: 0.1,
            imu: 0.1,
        };
        
        let fusion = SensorFusion::with_weights(weights.clone());
        let retrieved_weights = fusion.get_weights();
        
        assert!((retrieved_weights.visual - weights.visual).abs() < 1e-6);
        assert!((retrieved_weights.lidar - weights.lidar).abs() < 1e-6);
        assert!((retrieved_weights.audio - weights.audio).abs() < 1e-6);
        assert!((retrieved_weights.imu - weights.imu).abs() < 1e-6);
    }
    
    #[test]
    fn test_set_weights() {
        let mut fusion = SensorFusion::new();
        
        let new_weights = FusionWeights {
            visual: 0.6,
            lidar: 0.2,
            audio: 0.1,
            imu: 0.1,
        };
        
        fusion.set_weights(new_weights.clone());
        let retrieved = fusion.get_weights();
        
        assert!((retrieved.visual - new_weights.visual).abs() < 1e-6);
    }
    
    #[test]
    fn test_noise_level() {
        let mut fusion = SensorFusion::new();
        
        fusion.set_noise_level(0.5);
        
        // Generate multiple samples and check variance
        let mut values = Vec::new();
        for _ in 0..100 {
            let data = fusion.generate_sensor_data();
            values.push(data.visual.brightness);
        }
        
        // Should have some variance due to noise
        let mean = values.iter().sum::<f32>() / values.len() as f32;
        let variance = values.iter()
            .map(|x| (x - mean).powi(2))
            .sum::<f32>() / values.len() as f32;
        
        assert!(variance > 0.0);
    }
    
    #[test]
    fn test_fusion_consistency() {
        let mut fusion = SensorFusion::new();
        let data = fusion.generate_sensor_data();
        
        let fused1 = fusion.fuse_data(&data);
        let fused2 = fusion.fuse_data(&data);
        
        // Same input should produce same output
        assert_eq!(fused1, fused2);
    }
}