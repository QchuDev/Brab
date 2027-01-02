use crate::network::neural_network::NeuralNetwork;
pub struct Mutator;
impl Mutator {
    /// Hand it a NeuralNetwork, a mutation rate and how much does the mutation change a value
    pub fn mutate(nn: NeuralNetwork, rate: f64, deviation: f64) -> NeuralNetwork {
        let mut new_nn = nn.clone();
        for l in 0..nn.get_size() {
            //
            if l >= nn.get_size() - 1 {
                continue;
            }
            let weight = new_nn.get_weight(l);
            //println!("Original: {weight}");

            let mut new_weight = weight.clone();
            for (i, w) in weight.iter().enumerate() {
                let sample = rand::random::<f64>();
                if sample > rate {
                    continue;
                }
                let sign = if sample < (rate / 2.0) { -1.0 } else { 1.0 };
                new_weight[i] = w + sign * deviation;
            }

            new_nn.set_weight(l, new_weight.clone());
            //println!("New: {new_weight}");

            //println!();
        }
        new_nn
    }
}
