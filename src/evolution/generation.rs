use crate::{evolution::agent::Agent, network::config::NetworkConfig};
use sorted_vec::SortedVec;

pub struct Generation {
    nns: SortedVec<Agent>,
}
impl Generation {
    pub fn new(base_config: NetworkConfig, n: usize) -> Self {
        let mut new_nns = SortedVec::new();
        for i in 0..n {
            new_nns.push(Agent::new(i, base_config.clone()));
        }

        Self { nns: new_nns }
    }

    pub fn get_best(&self, n: usize) -> Box<Vec<&Agent>> {
        let best = Vec::from_iter(self.nns.iter().take(n));
        Box::new(best)
    }
}
