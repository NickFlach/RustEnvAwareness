//! High-performance spatial mapping with efficient k-NN search
//! 
//! Features:
//! - Efficient 3D spatial graph representation
//! - Fast k-NN search with partial sorting optimization
//! - Memory-efficient storage with AHashMap
//! - Pre-allocated capacity management

use ahash::AHashMap;
use serde::{Deserialize, Serialize};

/// 3D point representation
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point3D {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Point3D {
    /// Create a new 3D point
    pub fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
    
    /// Calculate squared distance to another point (avoids sqrt for performance)
    #[inline]
    pub fn distance_squared(&self, other: &Point3D) -> f64 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        let dz = self.z - other.z;
        dx * dx + dy * dy + dz * dz
    }
    
    /// Calculate Euclidean distance to another point
    #[inline]
    pub fn distance(&self, other: &Point3D) -> f64 {
        self.distance_squared(other).sqrt()
    }
    
    /// Calculate Manhattan distance to another point
    #[inline]
    pub fn manhattan_distance(&self, other: &Point3D) -> f64 {
        (self.x - other.x).abs() + (self.y - other.y).abs() + (self.z - other.z).abs()
    }
}

/// Neighbor result with distance information
#[derive(Debug, Clone)]
pub struct Neighbor {
    pub point: Point3D,
    pub distance_squared: f64,
    pub id: usize,
}

/// High-performance spatial graph for 3D points
pub struct SpatialGraph {
    points: Vec<Point3D>,
    point_map: AHashMap<usize, usize>, // id -> index mapping
    next_id: usize,
    capacity: usize,
    
    // Pre-allocated buffers for performance
    neighbor_buffer: Vec<Neighbor>,
}

impl SpatialGraph {
    /// Create a new spatial graph with default capacity
    pub fn new() -> Self {
        Self::with_capacity(10000)
    }
    
    /// Create a new spatial graph with specified capacity
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            points: Vec::with_capacity(capacity),
            point_map: AHashMap::with_capacity(capacity),
            next_id: 0,
            capacity,
            neighbor_buffer: Vec::with_capacity(capacity),
        }
    }
    
    /// Add a point to the spatial graph
    pub fn add_point(&mut self, point: Point3D) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        
        // If at capacity, remove oldest point
        if self.points.len() >= self.capacity {
            self.remove_oldest_point();
        }
        
        let index = self.points.len();
        self.points.push(point);
        self.point_map.insert(id, index);
        
        id
    }
    
    /// Remove the oldest point (FIFO behavior)
    fn remove_oldest_point(&mut self) {
        if self.points.is_empty() {
            return;
        }
        
        // Remove first point and shift all others
        self.points.remove(0);
        
        // Update all indices in the map
        let mut to_remove = Vec::new();
        for (id, index) in self.point_map.iter_mut() {
            if *index == 0 {
                to_remove.push(*id);
            } else {
                *index -= 1;
            }
        }
        
        // Remove the deleted point from the map
        for id in to_remove {
            self.point_map.remove(&id);
        }
    }
    
    /// Find k nearest neighbors to a given point
    pub fn find_neighbors(&mut self, query_point: &Point3D, k: usize) -> Vec<Neighbor> {
        if self.points.is_empty() || k == 0 {
            return Vec::new();
        }
        
        // Clear and reuse neighbor buffer
        self.neighbor_buffer.clear();
        
        // Calculate distances to all points
        for (index, point) in self.points.iter().enumerate() {
            let distance_squared = query_point.distance_squared(point);
            self.neighbor_buffer.push(Neighbor {
                point: *point,
                distance_squared,
                id: self.find_id_by_index(index).unwrap_or(index),
            });
        }
        
        // Use partial sort for better performance when k << n
        let k_actual = k.min(self.neighbor_buffer.len());
        
        if k_actual == 1 {
            // Special case for k=1: find minimum
            let mut best = &self.neighbor_buffer[0];
            for neighbor in &self.neighbor_buffer[1..] {
                if neighbor.distance_squared < best.distance_squared {
                    best = neighbor;
                }
            }
            return vec![best.clone()];
        }
        
        // Partial sort: only sort the first k elements
        self.neighbor_buffer.select_nth_unstable_by(k_actual - 1, |a, b| {
            a.distance_squared.partial_cmp(&b.distance_squared).unwrap()
        });
        
        // Sort the first k elements
        self.neighbor_buffer[..k_actual].sort_unstable_by(|a, b| {
            a.distance_squared.partial_cmp(&b.distance_squared).unwrap()
        });
        
        self.neighbor_buffer[..k_actual].to_vec()
    }
    
    /// Find neighbors within a given radius
    pub fn find_neighbors_radius(&self, query_point: &Point3D, radius: f64) -> Vec<Neighbor> {
        let radius_squared = radius * radius;
        let mut neighbors = Vec::new();
        
        for (index, point) in self.points.iter().enumerate() {
            let distance_squared = query_point.distance_squared(point);
            if distance_squared <= radius_squared {
                neighbors.push(Neighbor {
                    point: *point,
                    distance_squared,
                    id: self.find_id_by_index(index).unwrap_or(index),
                });
            }
        }
        
        // Sort by distance
        neighbors.sort_unstable_by(|a, b| {
            a.distance_squared.partial_cmp(&b.distance_squared).unwrap()
        });
        
        neighbors
    }
    
    /// Get the number of points in the graph
    pub fn len(&self) -> usize {
        self.points.len()
    }
    
    /// Check if the graph is empty
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
    
    /// Get a point by its ID
    pub fn get_point(&self, id: usize) -> Option<Point3D> {
        self.point_map.get(&id)
            .and_then(|&index| self.points.get(index))
            .copied()
    }
    
    /// Clear all points
    pub fn clear(&mut self) {
        self.points.clear();
        self.point_map.clear();
        self.next_id = 0;
    }
    
    /// Get all points (for debugging/analysis)
    pub fn get_all_points(&self) -> &[Point3D] {
        &self.points
    }
    
    /// Estimate memory usage in bytes
    pub fn estimate_size(&self) -> usize {
        let points_size = self.points.len() * std::mem::size_of::<Point3D>();
        let map_size = self.point_map.len() * (std::mem::size_of::<usize>() * 2);
        let buffer_size = self.neighbor_buffer.capacity() * std::mem::size_of::<Neighbor>();
        let struct_size = std::mem::size_of::<Self>();
        
        points_size + map_size + buffer_size + struct_size
    }
    
    /// Find ID by index (reverse lookup)
    fn find_id_by_index(&self, target_index: usize) -> Option<usize> {
        for (&id, &index) in &self.point_map {
            if index == target_index {
                return Some(id);
            }
        }
        None
    }
}

impl Default for SpatialGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_point3d_distance() {
        let p1 = Point3D::new(0.0, 0.0, 0.0);
        let p2 = Point3D::new(3.0, 4.0, 0.0);
        
        assert!((p1.distance(&p2) - 5.0).abs() < 1e-10);
        assert!((p1.distance_squared(&p2) - 25.0).abs() < 1e-10);
        assert!((p1.manhattan_distance(&p2) - 7.0).abs() < 1e-10);
    }
    
    #[test]
    fn test_spatial_graph_creation() {
        let graph = SpatialGraph::new();
        assert_eq!(graph.len(), 0);
        assert!(graph.is_empty());
    }
    
    #[test]
    fn test_add_point() {
        let mut graph = SpatialGraph::new();
        let point = Point3D::new(1.0, 2.0, 3.0);
        
        let id = graph.add_point(point);
        assert_eq!(graph.len(), 1);
        assert_eq!(graph.get_point(id), Some(point));
    }
    
    #[test]
    fn test_find_neighbors() {
        let mut graph = SpatialGraph::new();
        
        // Add test points
        let points = vec![
            Point3D::new(0.0, 0.0, 0.0),
            Point3D::new(1.0, 0.0, 0.0),
            Point3D::new(0.0, 1.0, 0.0),
            Point3D::new(2.0, 0.0, 0.0),
            Point3D::new(0.0, 2.0, 0.0),
        ];
        
        for point in points {
            graph.add_point(point);
        }
        
        let query = Point3D::new(0.0, 0.0, 0.0);
        let neighbors = graph.find_neighbors(&query, 3);
        
        assert_eq!(neighbors.len(), 3);
        assert!(neighbors[0].distance_squared < neighbors[1].distance_squared);
        assert!(neighbors[1].distance_squared < neighbors[2].distance_squared);
    }
    
    #[test]
    fn test_find_neighbors_radius() {
        let mut graph = SpatialGraph::new();
        
        // Add test points
        graph.add_point(Point3D::new(0.0, 0.0, 0.0));
        graph.add_point(Point3D::new(1.0, 0.0, 0.0));
        graph.add_point(Point3D::new(0.0, 1.0, 0.0));
        graph.add_point(Point3D::new(5.0, 0.0, 0.0)); // Far point
        
        let query = Point3D::new(0.0, 0.0, 0.0);
        let neighbors = graph.find_neighbors_radius(&query, 2.0);
        
        // Should find 3 points within radius 2.0 (excluding the far point)
        assert_eq!(neighbors.len(), 3);
        assert!(neighbors.iter().all(|n| n.distance_squared <= 4.0));
    }
    
    #[test]
    fn test_capacity_limit() {
        let mut graph = SpatialGraph::with_capacity(3);
        
        // Add more points than capacity
        for i in 0..5 {
            graph.add_point(Point3D::new(i as f64, 0.0, 0.0));
        }
        
        // Should not exceed capacity
        assert_eq!(graph.len(), 3);
    }
    
    #[test]
    fn test_clear() {
        let mut graph = SpatialGraph::new();
        
        graph.add_point(Point3D::new(1.0, 2.0, 3.0));
        graph.add_point(Point3D::new(4.0, 5.0, 6.0));
        
        assert_eq!(graph.len(), 2);
        
        graph.clear();
        
        assert_eq!(graph.len(), 0);
        assert!(graph.is_empty());
    }
    
    #[test]
    fn test_memory_estimation() {
        let mut graph = SpatialGraph::new();
        
        for i in 0..100 {
            graph.add_point(Point3D::new(i as f64, 0.0, 0.0));
        }
        
        let size = graph.estimate_size();
        assert!(size > 1000); // Should have reasonable size
    }
}