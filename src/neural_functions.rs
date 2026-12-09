use nalgebra::DVector;
use std::sync::Arc;

// ==================================== DOMAIN =========================================||
pub struct NeuralFunctionContext {
    pub z: DVector<f64>,
    pub a: DVector<f64>,
    pub y: DVector<f64>,
    pub cost_fn: Arc<dyn CostFunction>,
    pub activ_fn: Arc<dyn ActivationFunction>,
}

pub trait ActivationFunction: Send + Sync {
    fn fun(&self, x: DVector<f64>) -> DVector<f64>;
    fn prime(&self, x: DVector<f64>) -> DVector<f64>;
    fn name(&self) -> String;
}

pub trait CostFunction: Send + Sync {
    /// Search it up, its used for the backpropagation algorithm
    fn delta(&self, context: NeuralFunctionContext) -> DVector<f64>;
    fn name(&self) -> String;
}

// ==================================== DEFAULT ACTIVATION FUNCTIONS ==========================================||
#[derive(Default)]
pub struct Sigmoid;
impl Sigmoid {
    pub const fn new() -> Sigmoid {
        Self
    }
}
impl ActivationFunction for Sigmoid {
    fn fun(&self, x: DVector<f64>) -> DVector<f64> {
        x.map(sigmoid)
    }
    fn prime(&self, x: DVector<f64>) -> DVector<f64> {
        x.map(sigmoid_prime)
    }
    fn name(&self) -> String {
        "sigmoid".to_string()
    }
}
fn sigmoid(x: f64) -> f64 {
    1f64 / (1f64 + (-x).exp())
}
fn sigmoid_prime(x: f64) -> f64 {
    sigmoid(x) * (1f64 - sigmoid(x))
}

#[derive(Default)]
pub struct SoftMax;
impl SoftMax {
    pub const fn new() -> Self {
        Self {}
    }
}
impl ActivationFunction for SoftMax {
    fn fun(&self, x: DVector<f64>) -> DVector<f64> {
        x.map(|x_i| x_i.exp() / (x.map(|x_i| x_i.exp()).sum()))
    }
    fn prime(&self, x: DVector<f64>) -> DVector<f64> {
        self.fun(x.clone())
            .component_mul(&(DVector::repeat(x.nrows(), 1.0) - &self.fun(x)))
    }
    fn name(&self) -> String {
        "softmax".to_string()
    }
}

#[derive(Default)]
pub struct ReLu;
impl ReLu {
    pub fn new() -> Self {
        Self {}
    }
}
impl ActivationFunction for ReLu {
    fn fun(&self, x: DVector<f64>) -> DVector<f64> {
        x.map(|e| e.max(0.0))
    }
    fn prime(&self, x: DVector<f64>) -> DVector<f64> {
        x.map(|e| if e < 0.0 { 0.0 } else { 1.0 })
    }
    fn name(&self) -> String {
        "relu".to_string()
    }
}

// ==================================== DEFAULT COST FUNCTIONS ==========================================||
#[derive(Default)]
pub struct Mse;
impl Mse {
    pub const fn new() -> Mse {
        Self
    }
}
impl CostFunction for Mse {
    fn delta(&self, context: NeuralFunctionContext) -> DVector<f64> {
        let sigmap_z = context.activ_fn.prime(context.z.clone());
        (context.a - context.y).component_mul(&sigmap_z)
    }

    fn name(&self) -> String {
        "mean square error".to_string()
    }
}

#[derive(Default)]
pub struct CrossEntropy;
impl CrossEntropy {
    pub const fn new() -> Self {
        Self {}
    }
}
impl CostFunction for CrossEntropy {
    fn delta(&self, context: NeuralFunctionContext) -> DVector<f64> {
        context.a - context.y
    }

    fn name(&self) -> String {
        "cross entropy".to_string()
    }
}
