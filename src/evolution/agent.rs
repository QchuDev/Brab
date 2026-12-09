use crate::{
    evolution::mutator::Mutator,
    network::{config::NetworkConfig, neural_network::NeuralNetwork},
};
use std::cmp::Ordering;

#[derive(Clone)]
pub struct Agent {
    id: usize,
    score: u32, // 'fitness'
    brain: NeuralNetwork,
}
impl Agent {
    pub fn new(new_id: usize, base_config: NetworkConfig) -> Self {
        Self {
            id: new_id,
            score: 0,
            brain: NeuralNetwork::from_config(base_config),
        }
    }

    pub fn from_mutation(new_id: usize, other: &Agent) -> Self {
        Agent {
            id: new_id,
            score: 0,
            brain: Mutator::mutate(other.get_brain(), 0.2, 1.5),
        }
    }

    pub fn get_brain(&self) -> NeuralNetwork {
        self.brain.clone()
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
