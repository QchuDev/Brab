use nalgebra::DVector;

use crate::evolution::state::BrabState;

/// The environment should interpret the requested action from a Agent.
/// Implementations of
/// - action: nalgebra vector with f64 values
pub trait BrabEnvironment<T: BrabState> {
    /// Here you should update your environment and react to the Agent's Action
    fn step(action: DVector<f64>) -> EnvResult<T>;

    /// Return to the original state
    fn reset() -> EnvResult<T>;
}

/// Return type for the Environment Actions
pub enum EnvResult<T: BrabState> {
    EnvStep(T, f64, bool), // 0: State, 1: reward, 2: finished?
    EnvReset(T),           // 0: state
    EnvError(String),      // 0: lovely message telling how you ****** **
}
