use nalgebra::DVector;

pub trait BrabState {
    fn get_sense(&self) -> &DVector<f64>;
}
