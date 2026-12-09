use nalgebra::DVector;

pub trait State {
    fn get_sense(&self) -> &DVector<f64>;
}
