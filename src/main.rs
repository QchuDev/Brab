use brab::{config::NetworkConfig, evolution::mutator::Mutator, persistence::NetworkPersistence};
use nalgebra::DVector;

include!("mnist_data.rs");

fn main() {
    let load_res = NetworkPersistence::load("models/test_001", NetworkConfig::default());
    match load_res {
        Ok(nn) => {
            println!("Correctly loaded");

            Mutator::mutate(nn, 0.2, 1.2);
        }
        Err(msg) => {
            println!("{msg}");
        }
    }
}
