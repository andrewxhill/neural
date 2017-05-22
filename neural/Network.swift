//
//  Network.swift
//  neural
//
//  Created by Carson Farmer on 5/20/17.
//  Copyright © 2015 Jorden Hill. All rights reserved.
//  Copyright © 2016 Laura Graesser. All rights reserved.
//  Copyright © 2017 Set. All rights reserved.
//

import Upsurge

/// Basic neural network class
public class NeuralNetwork {
  var numLayers: Int
  var sizes: [Int]
  var biases = [[Float]]()
  var weights = [[Float]]()
  var useMetal: Bool
  var activations: String
  var cost: String
  var GPU: MetalDevice!
  /// For now these are hard-coded...
  var hiddenActivation = SigmoidActivation()
  var outputActivation = SigmoidActivation()
  var costFunction: String

  /// Initialize neural network
  ///
  /// - Parameters:
  ///   - sizes: List of integers specifying the number of nodes per layer.
  ///     Includes input and output layers. e.g.[100, 50, 10] is a three
  ///     layer network with 1 input, 1 hidden and 1 output layer.
  ///   - cost: Cost function for the network. Should be an instance of one of
  ///     the cost function classes.
  ///   - activations: Activation functions for all of the hidden nodes.
  ///     Should be an instance of one of the activation function classes
  public init?(sizes: [Int], cost: String, activations: String,
               useMetal: Bool = false) {
    // Set initialization values.
    self.numLayers = sizes.count
    self.sizes = sizes
    self.useMetal = false
    // TODO: Change these (and the function signature) to match the documented version
    self.activations = activations
    self.cost = cost

    // Ensure we have at least 1 hidden layer
    guard sizes.count > 2 else {
      return nil
    }

    // WARNING: Minimal error checking and argument validation!

    // Construct Metal Device if using Metal
    if (false) {  // Currently ignored
      GPU = MetalDevice()
    }
  }

  public func initialize(normed: Bool = false) {
    srand48(1)
    // Initialize the biases
    // NOTE: For now we're working with a 'flattened' version of the matrices
    for y in sizes[sizes.indices.suffix(from: 1)] {
      let bias: [Float] = (1...y).map() { _ in uniform() }
      biases.append(bias)
    }

    // Initialize the weights
    var weight = [Float]()
    for (x, y) in zip(sizes[0..<sizes.endIndex - 1],
                      sizes[sizes.indices.suffix(from: 1)]) {
                        if normed {
                          /// Normalized initialization proposed by Glorot and Bengio, 2010
                          /// Suggested for deep networks. Does not appear to be better than
                          /// the unnormalized version for networks with 3 layers...
                          weight = (1...x*y).map{_ in uniform()*sqrtf(6.0)/sqrtf(Float(x + y))}
                        } else {
                          weight = (1...x*y).map{_ in initRand(x)}
                        }
                        weights.append(weight)
    }
  }

  // MARK: Getters

  /// Return the weights of the network.
  ///
  /// - Returns: An array of the network's weight values.
  open func getWeights() -> [[Float]] {
    return weights
  }

  /// Return the biases of the network.
  ///
  /// - Returns: An array of the network's bias values.
  open func getBiases() -> [[Float]] {
    return biases
  }

  /// Get the number of layers in the network.
  ///
  /// - Returns: The number of layers in the network.
  open func getNetworkSize() -> Int {
    return numLayers
  }

  /// Perform forward propagation on network using given input.
  ///
  /// - Parameters
  /// - input: Batch of input data, 2D matrix, example X features.
  ///   Assumes data is structured as an m x n numpy array, examples x features
  /// - Returns: An array of the activations at each layer of the network.
  public func feedforward(_ input: [[Float]]) -> [[Float]] {
    let last = sizes.endIndex - 1
    var output = [[Float]]()
    for row in input {
      var z = row
      var layer = 1
      for (w, b) in zip(weights[0..<last], biases[0..<last]) {
        let m = sizes[layer]
        let n = sizes[layer - 1]
        z = hiddenActivation.fun(add(mvMul(w, m: m, n: n, x: z), y: b))
        layer += 1
      }
      let w = weights[last+1]
      let b = biases[last+1]
      let m = sizes[last+1]
      let n = sizes[last]
      output.append(outputActivation.fun(add(mvMul(w, m: m, n: n, x: z), y: b)))
    }
    return output
  }
}
