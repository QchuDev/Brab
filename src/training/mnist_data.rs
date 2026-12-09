use mnist_reader::MnistReader;
use nalgebra::DVector;

use crate::training::data::{DataProvider, TrainData};

pub struct MnistProvider {
    reader: MnistReader,
}
impl MnistProvider {
    pub fn get_raw_data(&self) -> &Vec<Vec<f32>> {
        &self.reader.train_data
    }
    pub fn get_labels(&self) -> &Vec<u8> {
        &self.reader.train_labels
    }
}

impl DataProvider for MnistProvider {
    fn get_data(&self) -> Vec<TrainData> {
        self.get_raw_data()
            .iter()
            .zip(self.get_labels())
            .map(|(data, label)| TrainData {
                expected: DVector::from_fn(10, |i, _j| -> f64 {
                    if *label == (i as u8) { 1.0 } else { 0.0 }
                }),
                input: DVector::from(data.clone()).cast::<f64>(),
            })
            .collect()
    }
}

impl Default for MnistProvider {
    fn default() -> Self {
        let mut mnist = MnistReader::new("mnist-data");
        mnist.load().unwrap();

        Self { reader: mnist }
    }
}
