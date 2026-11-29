use brab::{
    config::NetworkConfig, network::NeuralNetwork, neural_functions::FunctionsRegistry,
    training::EpochResult,
};
use nalgebra::DVector;

include!("mnist_data.rs");

fn main() {
    let registry = FunctionsRegistry::default();
    let sigmoid = registry.get_activation("sigmoid").unwrap();
    let cross_entropy = registry.get_cost("cross entropy").unwrap();

    let mut network = NeuralNetwork::from_config(
        NetworkConfig::new()
            .with_shape(&[784, 16, 8, 4, 10])
            .with_activation(sigmoid)
            .with_cost(cross_entropy)
            .with_sofmax() // last layer uses softmax
            .build(),
    );
    println!("{}", network.get_weight(0));
}

pub fn print_results(results: Vec<EpochResult>) {
    results
        .iter()
        .enumerate()
        .for_each(|(i, e_res)| println!("Results of epoch {}: \n{}", (i + 1), e_res));
}
