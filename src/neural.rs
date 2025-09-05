//! High-performance neural network implementation with fast sigmoid approximation
//! 
//! Features:
//! - 2-layer feed-forward network
//! - Fast sigmoid approximation for performance
//! - Xavier weight initialization
//! - Manual loop unrolling for optimization

use rand::Rng;
use serde::{Deserialize, Serialize};

/// Fast sigmoid approximation using polynomial approximation
/// More performant than standard sigmoid while maintaining accuracy
#[inline]
fn fast_sigmoid(x: f32) -> f32 {
    // Clamp input to prevent overflow
    let clamped = x.clamp(-10.0, 10.0);
    
    // Fast approximation: sigmoid(x) ≈ 0.5 * (x / (1 + |x|)) + 0.5
    0.5 * (clamped / (1.0 + clamped.abs())) + 0.5
}

/// High-performance neural network optimized for real-time processing
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NeuralNetwork {
    // Layer 1: input -> hidden
    weights1: Vec<Vec<f32>>,
    bias1: Vec<f32>,
    
    // Layer 2: hidden -> output
    weights2: Vec<Vec<f32>>,
    bias2: Vec<f32>,
    
    // Network dimensions
    input_size: usize,
    hidden_size: usize,
    output_size: usize,
    
    // Pre-allocated buffers for performance
    hidden_activations: Vec<f32>,
    output_activations: Vec<f32>,
}

impl NeuralNetwork {
    /// Create a new neural network with Xavier initialization
    pub fn new(input_size: usize, hidden_size: usize, output_size: usize) -> Self {
        let mut rng = rand::thread_rng();
        
        // Xavier initialization for better convergence
        let xavier_input = (6.0 / (input_size + hidden_size) as f32).sqrt();
        let xavier_hidden = (6.0 / (hidden_size + output_size) as f32).sqrt();
        
        // Initialize weights1 (input to hidden)
        let mut weights1 = Vec::with_capacity(input_size);
        for _ in 0..input_size {
            let mut row = Vec::with_capacity(hidden_size);
            for _ in 0..hidden_size {
                row.push(rng.gen_range(-xavier_input..xavier_input));
            }
            weights1.push(row);
        }
        
        // Initialize weights2 (hidden to output)
        let mut weights2 = Vec::with_capacity(hidden_size);
        for _ in 0..hidden_size {
            let mut row = Vec::with_capacity(output_size);
            for _ in 0..output_size {
                row.push(rng.gen_range(-xavier_hidden..xavier_hidden));
            }
            weights2.push(row);
        }
        
        // Initialize biases
        let bias1 = (0..hidden_size).map(|_| rng.gen_range(-0.1..0.1)).collect();
        let bias2 = (0..output_size).map(|_| rng.gen_range(-0.1..0.1)).collect();
        
        Self {
            weights1,
            bias1,
            weights2,
            bias2,
            input_size,
            hidden_size,
            output_size,
            hidden_activations: vec![0.0; hidden_size],
            output_activations: vec![0.0; output_size],
        }
    }
    
    /// Forward pass through the network
    pub fn forward(&mut self, inputs: &[f32]) -> &[f32] {
        debug_assert_eq!(inputs.len(), self.input_size, "Input size mismatch");
        
        // Clear previous activations
        self.hidden_activations.fill(0.0);
        self.output_activations.fill(0.0);
        
        // Layer 1: input -> hidden
        // Manual loop unrolling for 4-input optimization (common case)
        if self.input_size == 4 && inputs.len() == 4 {
            for h in 0..self.hidden_size {
                let sum = inputs[0] * self.weights1[0][h] +
                         inputs[1] * self.weights1[1][h] +
                         inputs[2] * self.weights1[2][h] +
                         inputs[3] * self.weights1[3][h] +
                         self.bias1[h];
                self.hidden_activations[h] = fast_sigmoid(sum);
            }
        } else {
            // General case
            for h in 0..self.hidden_size {
                let mut sum = self.bias1[h];
                for i in 0..self.input_size {
                    sum += inputs[i] * self.weights1[i][h];
                }
                self.hidden_activations[h] = fast_sigmoid(sum);
            }
        }
        
        // Layer 2: hidden -> output
        for o in 0..self.output_size {
            let mut sum = self.bias2[o];
            for h in 0..self.hidden_size {
                sum += self.hidden_activations[h] * self.weights2[h][o];
            }
            self.output_activations[o] = fast_sigmoid(sum);
        }
        
        &self.output_activations
    }
    
    /// Get network dimensions
    pub fn get_dimensions(&self) -> (usize, usize, usize) {
        (self.input_size, self.hidden_size, self.output_size)
    }
    
    /// Estimate memory usage in bytes
    pub fn estimate_size(&self) -> usize {
        let weights1_size = self.input_size * self.hidden_size * std::mem::size_of::<f32>();
        let weights2_size = self.hidden_size * self.output_size * std::mem::size_of::<f32>();
        let bias_size = (self.hidden_size + self.output_size) * std::mem::size_of::<f32>();
        let activations_size = (self.hidden_size + self.output_size) * std::mem::size_of::<f32>();
        let struct_size = std::mem::size_of::<Self>();
        
        weights1_size + weights2_size + bias_size + activations_size + struct_size
    }
    
    /// Reset network with new random weights
    pub fn reset(&mut self) {
        *self = Self::new(self.input_size, self.hidden_size, self.output_size);
    }
    
    /// Get a copy of the current weights (for analysis/debugging)
    pub fn get_weights(&self) -> (Vec<Vec<f32>>, Vec<f32>, Vec<Vec<f32>>, Vec<f32>) {
        (
            self.weights1.clone(),
            self.bias1.clone(),
            self.weights2.clone(),
            self.bias2.clone(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_fast_sigmoid() {
        // Test sigmoid properties
        assert!((fast_sigmoid(0.0) - 0.5).abs() < 0.01);
        assert!(fast_sigmoid(-10.0) < 0.1);
        assert!(fast_sigmoid(10.0) > 0.9);
        
        // Test monotonicity
        assert!(fast_sigmoid(-1.0) < fast_sigmoid(0.0));
        assert!(fast_sigmoid(0.0) < fast_sigmoid(1.0));
    }
    
    #[test]
    fn test_neural_network_creation() {
        let network = NeuralNetwork::new(4, 8, 1);
        let (input_size, hidden_size, output_size) = network.get_dimensions();
        
        assert_eq!(input_size, 4);
        assert_eq!(hidden_size, 8);
        assert_eq!(output_size, 1);
    }
    
    #[test]
    fn test_forward_pass() {
        let mut network = NeuralNetwork::new(4, 8, 1);
        let inputs = vec![0.1, 0.2, 0.3, 0.4];
        
        let outputs = network.forward(&inputs);
        
        assert_eq!(outputs.len(), 1);
        assert!(outputs[0] >= 0.0 && outputs[0] <= 1.0);
    }
    
    #[test]
    fn test_forward_pass_consistency() {
        let mut network = NeuralNetwork::new(4, 8, 1);
        let inputs = vec![0.5, -0.3, 0.8, -0.1];
        
        let output1 = network.forward(&inputs)[0];
        let output2 = network.forward(&inputs)[0];
        
        // Same inputs should produce same outputs
        assert!((output1 - output2).abs() < 1e-6);
    }
    
    #[test]
    fn test_different_input_sizes() {
        let mut network = NeuralNetwork::new(3, 5, 2);
        let inputs = vec![0.1, 0.2, 0.3];
        
        let outputs = network.forward(&inputs);
        
        assert_eq!(outputs.len(), 2);
        assert!(outputs.iter().all(|&x| x >= 0.0 && x <= 1.0));
    }
    
    #[test]
    fn test_memory_estimation() {
        let network = NeuralNetwork::new(4, 8, 1);
        let size = network.estimate_size();
        
        // Should be reasonable size (not zero, not too large)
        assert!(size > 100);
        assert!(size < 10000);
    }
    
    #[test]
    fn test_reset() {
        let mut network = NeuralNetwork::new(4, 8, 1);
        let inputs = vec![0.1, 0.2, 0.3, 0.4];
        
        let output1 = network.forward(&inputs)[0];
        network.reset();
        let output2 = network.forward(&inputs)[0];
        
        // After reset, outputs should be different (different random weights)
        assert!((output1 - output2).abs() > 1e-3);
    }
}

#[cfg(test)]
mod benchmarks {
    use super::*;
    use std::time::Instant;
    
    #[test]
    fn benchmark_forward_pass() {
        let mut network = NeuralNetwork::new(4, 8, 1);
        let inputs = vec![0.1, 0.2, 0.3, 0.4];
        
        // Warmup
        for _ in 0..1000 {
            network.forward(&inputs);
        }
        
        // Benchmark
        let start = Instant::now();
        let iterations = 10000;
        
        for _ in 0..iterations {
            network.forward(&inputs);
        }
        
        let elapsed = start.elapsed();
        let avg_ns = elapsed.as_nanos() / iterations;
        
        println!("Average forward pass time: {} ns", avg_ns);
        
        // Should be very fast (sub-microsecond)
        assert!(avg_ns < 1000); // Less than 1 microsecond
    }
}