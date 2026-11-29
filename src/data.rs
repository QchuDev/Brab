use nalgebra::DVector;

// TODO: DataProvider could have the transformations from different native forms of data to Vec<TrainData>

pub trait DataProvider {
    fn get_data(&self) -> Vec<TrainData>;
}

#[derive(Clone, Debug)]
pub struct TrainData {
    pub input: DVector<f64>,
    pub expected: DVector<f64>,
}
