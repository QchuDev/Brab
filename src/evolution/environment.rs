use nalgebra::DVector;

use crate::evolution::state::State;

/// The environment should interpret the requested action from a Agent.
/// Implementations of
/// - action: nalgebra vector with f64 values
pub trait BrabEnvironment {
    /// Here you should update your environment and react to the Agent's Action
    fn step(&mut self, action: DVector<f64>) -> EnvStep;

    /// Return to the original state
    fn reset(&mut self) -> EnvReset;
}

/// Return type for the Environment Actions
#[derive(Debug)]
pub enum EnvStep {
    EnvOk(State, u32, bool), // 0: State, 1: reward, 2: finished?
    EnvError(String),        // 0: lovely message telling how you ****** **
}

pub struct EnvReset(pub State); // 0: state
