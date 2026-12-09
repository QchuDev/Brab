use brab::{
    config::NetworkConfig,
    network::NeuralNetwork,
    neural_functions::{CrossEntropy, Sigmoid},
    persistence::NetworkPersistence,
    training::EpochResult,
};
use nalgebra::DVector;

include!("mnist_data.rs");

fn main() {
    let load_res = NetworkPersistence::load(
        "models/test_001",
        NetworkConfig::default().with_shape(&[2, 2, 3]),
    );
    match load_res {
        Ok(net) => {
            println!("Corrctly loaded");
        }
        Err(msg) => {
            println!("{msg}");
        }
    }
}
