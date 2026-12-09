use crate::network::neural_network::{NeuralNetwork, ParametersGradient};

/// This traits for those that update parameters inside the network
pub trait Optimizer {
    fn step(&self, network: &mut NeuralNetwork, gradient: &ParametersGradient);
}

// Stochastic Gradient Descent (Optimizer)
pub struct SGD {
    learning_rate: f64,
}
impl SGD {
    pub fn new(learning_rate: f64) -> Self {
        Self { learning_rate }
    }
}
impl Optimizer for SGD {
    fn step(&self, network: &mut NeuralNetwork, gradient: &ParametersGradient) {
        for i in 0..network.get_size() - 1 {
            let new_w = network.get_weight(i) - self.learning_rate * &gradient.nabla_w[i];
            network.set_weight(i, new_w);
        }

        for i in 0..network.get_size() - 1 {
            let new_b = network.get_bias(i + 1) - self.learning_rate * &gradient.nabla_b[i];
            network.set_bias(i + 1, new_b);
        }
    }
}
