use crate::neural_functions::{CrossEntropy, Sigmoid, SoftMax};

// TODO:
// Check if its really needed to get this CONSTS as their types, if they are nerual functions.
// Then we should get them as so

pub static SOFTMAX: SoftMax = SoftMax::new();
pub static CROSS_ENTROPY: CrossEntropy = CrossEntropy::new();
pub static SIGMOID: Sigmoid = Sigmoid::new();
