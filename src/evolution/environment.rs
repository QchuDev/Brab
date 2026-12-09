use nalgebra::DVector;

use crate::evolution::state::State;

/// The environment should interpret the requested action from a Agent.
/// Implementations of
/// - action: nalgebra vector with f64 values
trait Environment<T: State> {
    fn step(action: DVector<f64>) -> EnvResult<T>;
    fn reset() -> EnvResult<T>;
}

pub enum EnvResult<T: State> {
    EnvStep(T, f64, bool), // 0: State, 1: reward, 2: finished?
    EnvReset(T),
    EnvError(String),
}
