use nalgebra::DVector;

use crate::evolution::state::BrabState;

/// The environment should interpret the requested action from a Agent.
/// Implementations of
/// - action: nalgebra vector with f64 values
pub trait BrabEnvironment<T: BrabState> {
    /// Called at the start of the simulation
    fn setup(&mut self);

    /// Here you should update your environment and react to the Agent's Action
    fn step(&mut self, action: DVector<f64>) -> EnvStep<T>;

    /// Return to the original state
    fn reset(&mut self) -> EnvReset<T>;
}

/// Return type for the Environment Actions
pub enum EnvStep<T: BrabState> {
    EnvOk(T, u32, bool), // 0: State, 1: reward, 2: finished?
    EnvError(String),    // 0: lovely message telling how you ****** **
}

pub struct EnvReset<T: BrabState>(pub T); // 0: state
