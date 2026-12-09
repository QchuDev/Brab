// Training Data module for the API
pub mod data;

// Structure and basic Neural Network
pub mod network;

// Cost and activation functions
pub mod neural_functions;

// Saving and loading Neural network
pub mod persistence;

// Utilities to train the model
pub mod training;

// Builder module for Neural Network creation
pub mod config;

// Optimizers (these change somehow the parameters of a NeuralNetwork)
pub mod optimizer;

// Neural Evolution module
pub mod evolution;
