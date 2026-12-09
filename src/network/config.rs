use std::sync::Arc;

use crate::network::neural_functions::{ActivationFunction, CostFunction, CrossEntropy, Sigmoid};

#[derive(Clone)]
pub struct NetworkConfig {
    pub layers_sizes: Vec<usize>,
    pub new_act_fn: Arc<dyn ActivationFunction>,
    pub new_cst_fn: Arc<dyn CostFunction>,
    pub has_softmax: bool,
}
impl NetworkConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_shape(mut self, shape: &[usize]) -> Self {
        self.layers_sizes = shape.to_vec();
        self
    }

    pub fn with_activation<T: ActivationFunction + 'static>(mut self, activation: T) -> Self {
        self.new_act_fn = Arc::new(activation);
        self
    }

    pub fn with_cost<T: CostFunction + 'static>(mut self, cost: T) -> Self {
        self.new_cst_fn = Arc::new(cost);
        self
    }

    pub fn with_sofmax(mut self) -> Self {
        self.has_softmax = true;
        self
    }
}

impl Default for NetworkConfig {
    fn default() -> Self {
        NetworkConfig {
            layers_sizes: vec![4, 3, 2],
            new_act_fn: Arc::new(Sigmoid),
            new_cst_fn: Arc::new(CrossEntropy),
            has_softmax: true,
        }
    }
}
