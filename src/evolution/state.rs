use nalgebra::DVector;

#[derive(Clone)]
pub struct State(pub DVector<f64>);
// pub struct State<T: Num>(DVector<T>);
// for a future, I should mae te dev decide the type of data in use

