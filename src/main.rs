//! Genesis Environmental Awareness System - Example and Benchmarking
//! 
//! This demonstrates the high-performance environmental awareness system
//! with real-time processing, benchmarking, and performance analysis.

use genesis_env_awareness::EnvironmentalAwarenessSystem;
use std::time::{Duration, Instant};
use chrono::Utc;

fn main() {
    println!("🚀 Genesis Environmental Awareness System v0.1.0");
    println!("High-Performance Rust Implementation for Embodied AI");
    println!("{}", "=".repeat(60));
    
    // Run demonstration
    demo_basic_usage();
    println!();
    
    // Run comprehensive benchmark
    run_comprehensive_benchmark();
    println!();
    
    // Run memory efficiency test
    test_memory_efficiency();
    println!();
    
    // Run real-time performance test
    test_realtime_performance();
}

/// Demonstrate basic system usage
fn demo_basic_usage() {
    println!("📊 Basic Usage Demonstration");
    println!("{}", "-".repeat(30));
    
    let mut system = EnvironmentalAwarenessSystem::new();
    
    // Warmup for consistent performance
    println!("🔥 Warming up system...");
    system.warmup(100);
    
    println!("🔄 Running processing cycles...");
    
    // Run several cycles and display results
    for cycle in 1..=10 {
        let result = system.run_cycle();
        
        println!("Cycle {}: confidence={:.3}, processing={}μs, anomaly={}, spatial_points={}",
            cycle,
            result.confidence,
            result.processing_us,
            if result.anomaly_detected { "YES" } else { "NO" },
            result.spatial_points
        );
        
        if let Some(prediction) = result.prediction {
            println!("  📈 Prediction: {:?} (confidence: {:.3})",
                prediction.trend,
                prediction.confidence
            );
        }
        
        if result.anomaly_detected {
            println!("  ⚠️  Anomaly detected! Score: {:.3}", result.anomaly_score);
        }
    }
    
    // Display final metrics
    let metrics = system.get_metrics();
    println!("\n📈 Performance Summary:");
    println!("  Average processing: {:.1}μs", metrics.avg_processing_us);
    println!("  P99 latency: {}μs", metrics.p99_processing_us);
    println!("  Processing rate: {:.0} Hz", metrics.processing_rate_hz);
    println!("  Memory usage: {:.1} MB", metrics.memory_usage_mb);
}

/// Run comprehensive performance benchmark
fn run_comprehensive_benchmark() {
    println!("⚡ Comprehensive Performance Benchmark");
    println!("{}", "-".repeat(40));
    
    let test_sizes = vec![1000, 5000, 10000, 50000];
    
    for &size in &test_sizes {
        println!("\n🧪 Testing with {} cycles...", size);
        
        let mut system = EnvironmentalAwarenessSystem::with_capacity(1000, size);
        system.warmup(100);
        
        let start = Instant::now();
        
        for _ in 0..size {
            system.run_cycle();
        }
        
        let elapsed = start.elapsed();
        let metrics = system.get_metrics();
        
        println!("  Total time: {:.2}ms", elapsed.as_millis());
        println!("  Average per cycle: {:.1}μs", metrics.avg_processing_us);
        println!("  P95 latency: {}μs", metrics.p95_processing_us);
        println!("  P99 latency: {}μs", metrics.p99_processing_us);
        println!("  Throughput: {:.0} Hz", size as f64 / elapsed.as_secs_f64());
        println!("  Memory: {:.1} MB", metrics.memory_usage_mb);
    }
}

/// Test memory efficiency and usage patterns
fn test_memory_efficiency() {
    println!("💾 Memory Efficiency Analysis");
    println!("{}", "-".repeat(30));
    
    // Test different system configurations
    let configs = vec![
        ("Small", 100, 1000),
        ("Medium", 500, 5000),
        ("Large", 1000, 10000),
        ("XLarge", 2000, 20000),
    ];
    
    for (name, buffer_size, capacity) in configs {
        let mut system = EnvironmentalAwarenessSystem::with_capacity(buffer_size, capacity);
        
        // Run cycles to fill buffers
        for _ in 0..buffer_size * 2 {
            system.run_cycle();
        }
        
        let metrics = system.get_metrics();
        println!("{} config: {:.1} MB (buffer: {}, capacity: {})",
            name, metrics.memory_usage_mb, buffer_size, capacity);
    }
}

/// Test real-time performance characteristics
fn test_realtime_performance() {
    println!("⏱️  Real-time Performance Analysis");
    println!("{}", "-".repeat(35));
    
    let mut system = EnvironmentalAwarenessSystem::new();
    system.warmup(100);
    
    let target_frequencies = vec![100, 500, 1000, 5000, 10000]; // Hz
    
    for target_hz in target_frequencies {
        let target_interval = Duration::from_nanos(1_000_000_000 / target_hz);
        let test_duration = Duration::from_secs(1);
        let expected_cycles = target_hz;
        
        println!("\n🎯 Target: {} Hz ({:.0}μs interval)", target_hz, target_interval.as_micros());
        
        let start_time = Instant::now();
        let mut cycles_completed = 0;
        let mut next_cycle_time = start_time;
        let mut max_latency = 0u64;
        let mut missed_deadlines = 0;
        
        while start_time.elapsed() < test_duration {
            let cycle_start = Instant::now();
            
            // Check if we're late
            if cycle_start > next_cycle_time {
                missed_deadlines += 1;
            }
            
            // Run cycle
            let result = system.run_cycle();
            let cycle_latency = result.processing_us;
            
            if cycle_latency > max_latency {
                max_latency = cycle_latency;
            }
            
            cycles_completed += 1;
            next_cycle_time += target_interval;
            
            // Sleep until next cycle (if we have time)
            let now = Instant::now();
            if now < next_cycle_time {
                std::thread::sleep(next_cycle_time - now);
            }
        }
        
        let actual_hz = cycles_completed;
        let success_rate = (actual_hz as f64 / expected_cycles as f64) * 100.0;
        
        println!("  Achieved: {} Hz ({:.1}% of target)", actual_hz, success_rate);
        println!("  Max latency: {}μs", max_latency);
        println!("  Missed deadlines: {}", missed_deadlines);
        
        if success_rate >= 95.0 {
            println!("  ✅ PASSED - Real-time capable");
        } else {
            println!("  ❌ FAILED - Not real-time capable");
        }
    }
}

/// Display system information
fn display_system_info() {
    println!("\n🔧 System Information");
    println!("{}", "-".repeat(20));
    
    println!("Timestamp: {}", Utc::now().format("%Y-%m-%d %H:%M:%S UTC"));
    println!("Rust version: {}", option_env!("RUSTC_VERSION").unwrap_or("Unknown"));
    println!("Target: {}", option_env!("TARGET").unwrap_or("Unknown"));
    println!("Optimization: {}", if cfg!(debug_assertions) { "Debug" } else { "Release" });
    
    // Performance characteristics
    println!("\n📋 Performance Characteristics:");
    println!("• Real-time sensor fusion at microsecond latencies");
    println!("• 3D spatial mapping with efficient k-NN search");
    println!("• Statistical anomaly detection with adaptive thresholds");
    println!("• Linear regression-based prediction with confidence scoring");
    println!("• Memory-efficient design with pre-allocated buffers");
    println!("• Zero-cost abstractions and SIMD-friendly operations");
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    
    #[test]
    fn test_integration_basic_workflow() {
        let mut system = EnvironmentalAwarenessSystem::new();
        system.warmup(10);
        
        // Run a small test
        for _ in 0..50 {
            let result = system.run_cycle();
            assert!(result.processing_us > 0);
            assert!(result.confidence >= 0.0 && result.confidence <= 1.0);
        }
        
        let metrics = system.get_metrics();
        assert!(metrics.avg_processing_us > 0.0);
        assert_eq!(metrics.total_cycles, 50);
    }
    
    #[test]
    fn test_performance_benchmarks() {
        let mut system = EnvironmentalAwarenessSystem::new();
        system.warmup(50);
        
        let start = Instant::now();
        
        for _ in 0..1000 {
            system.run_cycle();
        }
        
        let elapsed = start.elapsed();
        let avg_cycle_time = elapsed.as_micros() as f64 / 1000.0;
        
        // Should be fast (sub-millisecond per cycle)
        assert!(avg_cycle_time < 1000.0); // Less than 1ms per cycle
        
        println!("Average cycle time: {:.1}μs", avg_cycle_time);
    }
}