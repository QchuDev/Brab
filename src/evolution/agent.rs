use nalgebra::DVector;

use crate::{
    evolution::mutator::Mutator,
    network::{config::NetworkConfig, neural_network::NeuralNetwork},
};
use std::cmp::Ordering;

#[derive(Clone)]
pub struct Agent {
    score: u32, // 'fitness'
    brain: NeuralNetwork,
}
impl Agent {
    pub fn new(base_config: NetworkConfig) -> Self {
        Self {
            score: 0,
            brain: NeuralNetwork::from_config(base_config),
        }
    }

    pub fn from_mutation(other: &Agent) -> Self {
        Agent {
            score: 0,
            brain: Mutator::mutate(other.get_brain(), 0.01, 0.5),
        }
    }

    pub fn add_score(&mut self, add: u32) {
        self.score += add;
    }

    pub fn get_score(&self) -> u32 {
        self.score
    }

    pub fn reset_score(&mut self) {
        self.score = 0;
    }

    pub fn get_brain(&self) -> NeuralNetwork {
        self.brain.clone()
    }

    pub fn get_action(&mut self, state_vector: DVector<f64>) -> DVector<f64> {
        let _ = self.brain.feed_forward(state_vector);
        self.brain.get_output().clone()
    }
}

// =============================                                            ===============================================================
// =============================       Ordering Implementations             ===============================================================
// =============================                                            ===============================================================
impl PartialOrd for Agent {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Agent {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score.cmp(&other.score)
    }
}

impl PartialEq for Agent {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score
    }
}

impl Eq for Agent {}
