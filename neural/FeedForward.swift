//
//  FeedForwardNeuralNetwork.swift
//  Birdbrain
//  A standard, simple feedforward neural network. Can use accelerate functions or metal GPU
//  functions.
//  Created by Jorden Hill on 9/29/15.
//  Copyright © 2015 Jorden Hill. All rights reserved.
//

///A Feedforward Neural Network class.
public class FeedfowardNeuralNetwork {
  var numLayers: Int
  var sizes: [Int]
  var biases = [[Float]]()
  var weights = [[Float]]()
  var useMetal: Bool
  var activationFunction: String
  var GPU: MetalDevice!
  
  /**Constructor for Feedforward Neural Network.
   - Parameter sizes: The number of layers and size of each layer in the network.
   - Parameter useMetal: Indicate whether to use Metal functions or not.
   - Parameter activationFunction: Activation function to use
   (sigmoid, tangent, or relu).
   */
  public init (size: [Int], activateFunction: String) {
    //Set initialization values.
    numLayers = size.count
    self.sizes = size
    self.useMetal = false
    self.activationFunction = activateFunction
    
    // Check if size and activationFunction are correct, if not, handle.
    if (sizes.count < 2) {
      print("Network must be at least two layers. Adding 100 neiron output layer.")
      sizes.append(100)
    }
    
    if ((activateFunction != "sigmoid") && (activateFunction != "tangent") &&
      (activateFunction != "relu")) {
      activationFunction = "sigmoid"
    }
    
    //Construct Metal Device if using Metal
    if (useMetal) {
      GPU = MetalDevice()
    }
    
    //Initialize the biases
    for y in sizes[sizes.indices.suffix(from: 1)] {
      let bias: [Float] = (1...y).map() { _ in 0.0 }
      biases.append(bias)
    }
    
    //Initialize the weights
    for (x, y) in zip(sizes[0..<sizes.endIndex - 1], sizes[sizes.indices.suffix(from: 1)]) {
      let weight: [Float] = (1...x * y).map() { _ in initRand(x)}
      weights.append(weight)
    }
  }
  
  // MARK: Getters
  
  /**Return the weights of the network.
   - Returns: An array of the network's weight values.
   */
  open func getWeights() -> [[Float]] {
    return weights
  }
  
  /**Return the biases of the network.
   - Returns: An array of the network's bias values.
   */
  open func getBiases() -> [[Float]] {
    return biases
  }
  
  /**Get the number of layers in the network.
   - Returns: The number of layers in the network.
   */
  open func getNetworkSize() -> Int {
    return numLayers
  }
  
  // MARK: Setters
  
  /** Assign weights to the network. Number of weights must be fit shape of weight matrix.
   */
  private func setWeights(_ newWeights: [[Float]]) {
    weights = newWeights
  }

  private func setBiases(_ newBiases: [[Float]]) {
    biases = newBiases
  }

  open func updateNetwork(biases newBiases: [[Float]], weights newWeights: [[Float]]) -> Bool {
    
    var canAssign = true
    for (weight, newWeight) in zip(weights, newWeights) {
      if weight.count != newWeight.count {
        canAssign = false
      }
    }

    guard canAssign else {
      return false
    }

    // If it checks out assign the weights
    setWeights(newWeights)
    setBiases(newBiases)
    return true
  }
  
  //MARK: Forward pass
  
  /**Perform a forward propagation on the network using the given input.
   - Parameter input: The input to the network.
   - Returns: An array of the activations at each layer of the network.
   */
  open func feedforward(_ input: [Float]) -> [[Float]] {
    if (useMetal) { //Use Metal GPU functions
      return GPUFeedforward(input)
    }
    else { //Use Accelerate CPU functions.
      return CPUFeedforward(input)
    }
  }
  
  
  /**Use Metal GPU functions to perform a forward pass.
   - Parameter input: The input to the network.
   - Returns: An array of the activations at each layer of the network.
   */
  fileprivate func GPUFeedforward(_ input: [Float]) -> [[Float]] {
    var activations = [[Float]]()
    var inputLayer = input
    var layer = 1
    
    for (b,w) in zip(biases,weights) {
      let n = sizes[layer]
      let m = sizes[layer - 1]
      
      switch activationFunction {
      case "sigmoid":
        activations.append(GPU.sigmoid(GPU.add(GPU.mvMul(w, m: m, n: n, vector: inputLayer), y: b)))
      case "tangent":
        activations.append(GPU.tanh(GPU.add(GPU.mvMul(w, m: m, n: n, vector: inputLayer), y: b)))
      case "relu":
        activations.append(GPU.relu(GPU.add(GPU.mvMul(w, m: m, n: n, vector: inputLayer), y: b)))
      default:
        print("Net somehow acquired inccorect function name, using sigmoid by default.")
        activationFunction = "sigmoid"
        activations.append(GPU.sigmoid(GPU.add(GPU.mvMul(w, m: m, n: n, vector: inputLayer), y: b)))
      }
      
      layer += 1
      inputLayer = activations[activations.endIndex - 1]
    }
    
    return activations
  }
  
  /**Use CPU functions to perform a forward pass.
   - Parameter input: The input to the network.
   - Returns: An array of the activations at each layer of the network.
   */
  fileprivate func CPUFeedforward(_ input: [Float]) -> [[Float]] {
    var activations = [[Float]]()
    var inputLayer = input
    var layer = 1
    
    for (b,w) in zip(biases,weights) {
      let n = sizes[layer - 1]
      let m = sizes[layer]
      
      switch activationFunction {
      case "sigmoid":
        activations.append(sigmoid(add(mvMul(w, m: m, n: n, x: inputLayer), y: b)))
      case "tangent":
        activations.append(tanh(add(mvMul(w, m: m, n: n, x: inputLayer), y: b)))
      case "relu":
        activations.append(relu(add(mvMul(w, m: m, n: n, x: inputLayer), y: b)))
      default:
        print("Net somehow acquired inccorect function name, using sigmoid by default.")
        activationFunction = "sigmoid"
        activations.append(sigmoid(add(mvMul(w, m: m, n: n, x: inputLayer), y: b)))
      }
      
      layer += 1
      
      // Get input from last layer.
      inputLayer = activations[activations.endIndex - 1]
    }
    
    return activations
  }
  
  //MARK: Backward pass
  
  /**Perform a backward propagation on the network.
   - Parameter input: The input to the network.
   - Parameter target: Target output of the network.
   - Parameter learningRate: The learning rate of the network.
   */
  open func backpropagate(_ input: [Float], target: [Float], learningRate: Float) {
    var nablaB = [[Float]]()
    var nablaW = [[Float]]()
    
    if (useMetal) {
      (nablaB, nablaW) = gpuBackprop(input, target: target)
    } else {
      (nablaB, nablaW) = backprop(input, target: target)
    }
    
    for l in 0..<numLayers - 1 {
      weights[l] = sub(weights[l], y: mul(nablaW[l], c: learningRate))
      biases[l] = sub(biases[l], y: mul(nablaB[l], c: learningRate))
    }
  }
  
  /**Backpropagation helper function.
   - Parameter input: Input to neural network.
   - Parameter target: Target output of the network.
   - Returns: The changes in the weights and biases of the network.
   */
  fileprivate func backprop(_ input: [Float], target: [Float]) -> ([[Float]], [[Float]]){
    //Build namblaW and namblaB
    var nablaW = [[Float]]()
    var nablaB = [[Float]]()
    var delta = [Float]()
    var layer = 1
    var m: Int
    var n: Int
    var zVals = [[Float]]()
    var activations: [[Float]] = [input]
    var layerInput = input
    
    for w in weights {
      nablaW.append([Float](repeating: 0.0, count: w.count))
    }
    
    for b in biases {
      nablaB.append([Float](repeating: 0.0, count: b.count))
    }
    
    //Compute a forward pass, hold z values and activations
    for (b, w) in zip(biases, weights) {
      m = sizes[layer]
      n = sizes[layer - 1]
      let z = add(mvMul(w, m: m, n: n, x: layerInput), y: b)
      
      zVals.append(z)
      
      switch activationFunction {
      case "sigmoid":
        layerInput = sigmoid(z)
      case "tangent":
        layerInput = tanh(z)
      case "relu":
        layerInput = relu(z)
      default:
        print("Net somehow acquired inccorect function name, using sigmoid by default")
        activationFunction = "sigmoid"
        layerInput = sigmoid(z)
      }
      
      switch activationFunction {
      case "sigmoid":
        layerInput = sigmoid(z)
      case "tangent":
        layerInput = tanh(z)
      case "relu":
        layerInput = relu(z)
      default:
        print("Net somehow acquired inccorect function name, using sigmoid by default.")
        activationFunction = "sigmoid"
        layerInput = sigmoid(z)
      }
      
      layer += 1
      
      activations.append(layerInput)
    }
    
    //Create delta for last layer based on output, do a backward pass
    switch activationFunction {
    case "sigmoid":
      delta = mul(sub(activations[activations.endIndex - 1], y: target),
                  y: sigmoidPrime(zVals[zVals.endIndex - 1]))
    case "tangent":
      delta = mul(sub(activations[activations.endIndex - 1], y: target),
                  y: tanhPrime(zVals[zVals.endIndex - 1]))
    case "relu":
      delta = mul(sub(activations[activations.endIndex - 1], y: target),
                  y: reluPrime(zVals[zVals.endIndex - 1]))
    default:
      print("Net somehow acquired inccorect function name, using sigmoid by default.")
      activationFunction = "sigmoid"
      delta = mul(sub(activations[activations.endIndex - 1], y: target),
                  y: sigmoidPrime(zVals[zVals.endIndex - 1]))
    }
    
    nablaB[nablaB.endIndex - 1] = delta
    nablaW[nablaW.endIndex - 1] = outer(activations[activations.endIndex - 2], y: delta)
    
    for l in 2 ..< numLayers {
      let z = zVals[zVals.endIndex - l]
      let partialDelta = mvMul(weights[weights.endIndex - l + 1], m: sizes[sizes.endIndex - l],
                               n: sizes[sizes.endIndex - l + 1], x: delta)
      
      switch activationFunction {
      case "sigmoid":
        delta = mul(partialDelta, y: sigmoidPrime(z))
      case "tangent":
        delta = mul(partialDelta, y: tanhPrime(z))
      case "relu":
        delta = mul(partialDelta, y: reluPrime(z))
      default:
        print("Net somehow acquired inccorect function name, using sigmoid by default.")
        activationFunction = "sigmoid"
        delta = mul(partialDelta, y: sigmoidPrime(z))
      }
      
      nablaB[nablaB.endIndex - l] = delta
      nablaW[nablaW.endIndex - l] = outer(delta, y: activations[activations.endIndex - l - 1])
    }
    
    return (nablaB, nablaW)
  }
  
  /**Metal version of backpropagation helper function.
   - Parameter input: Input to neural network.
   - Parameter target: Target output of the network.
   - Returns: The changes in the weights and biases of the network.
   */
  fileprivate func gpuBackprop(_ input: [Float], target: [Float]) -> ([[Float]], [[Float]]){
    //Build namblaW and namblaB
    var nablaW = [[Float]]()
    var nablaB = [[Float]]()
    var delta = [Float]()
    var layer = 1
    var m: Int
    var n: Int
    var zVals = [[Float]]()
    var layerInput = input
    var activations = [[Float]]()
    
    for w in weights {
      nablaW.append([Float](repeating: 0.0, count: w.count))
    }
    
    for b in biases {
      nablaB.append([Float](repeating: 0.0, count: b.count))
    }
    
    for (b, w) in zip(biases, weights) {
      m = sizes[layer]
      n = sizes[layer - 1]
      let z = GPU.add(GPU.mvMul(w, m: m, n: n, vector: layerInput), y: b)
      
      zVals.append(z)
      
      switch activationFunction {
      case "sigmoid":
        layerInput = GPU.sigmoid(z)
      case "tangent":
        layerInput = GPU.tanh(z)
      case "relu":
        layerInput = GPU.relu(z)
      default:
        print("Net somehow acquired inccorect function name, using sigmoid by default.")
        activationFunction = "sigmoid"
        layerInput = GPU.sigmoid(z)
      }
      
      layer += 1
      
      activations.append(layerInput)
    }
    
    //Create delta for last layer based on output, do a backward pass
    switch activationFunction {
    case "sigmoid":
      delta = GPU.mul(sub(activations[activations.endIndex - 1], y: target),
                      y: GPU.sigmoidPrime(zVals[zVals.endIndex - 1]))
    case "tangent":
      delta = GPU.mul(sub(activations[activations.endIndex - 1], y: target),
                      y: GPU.tanhPrime(zVals[zVals.endIndex - 1]))
    case "relu":
      delta = GPU.mul(sub(activations[activations.endIndex - 1], y: target),
                      y: GPU.reluPrime(zVals[zVals.endIndex - 1]))
    default:
      print("Net somehow acquired inccorect function name, using sigmoid by default.")
      activationFunction = "sigmoid"
      delta = GPU.mul(sub(activations[activations.endIndex - 1], y: target),
                      y: GPU.sigmoidPrime(zVals[zVals.endIndex - 1]))
    }
    
    nablaB[nablaB.endIndex - 1] = delta
    nablaW[nablaW.endIndex - 1] = outer(activations[activations.endIndex - 2], y: delta)
    
    nablaB[nablaB.endIndex - 1] = delta
    nablaW[nablaW.endIndex - 1] = outer(activations[activations.endIndex - 2], y: delta)
    
    for l in 2 ..< numLayers {
      let z = zVals[zVals.endIndex - l]
      let partialDelta = GPU.mvMul(weights[weights.endIndex - l + 1], m: sizes[sizes.endIndex - l],
                                   n: sizes[sizes.endIndex - l + 1], vector: delta)
      
      switch activationFunction {
      case "sigmoid":
        delta = GPU.mul(partialDelta, y: GPU.sigmoidPrime(z))
      case "tangent":
        delta = GPU.mul(partialDelta, y: GPU.tanhPrime(z))
      case "relu":
        delta = GPU.mul(partialDelta, y: GPU.reluPrime(z))
      default:
        print("Net somehow acquired inccorect function name, using sigmoid by default.")
        activationFunction = "sigmoid"
        delta = GPU.mul(partialDelta, y: GPU.sigmoidPrime(z))
      }
      
      nablaB[nablaB.endIndex - l] = delta
      nablaW[nablaW.endIndex - l] = outer(delta, y: activations[activations.endIndex - l - 1])
    }
    
    return (nablaB, nablaW)
  }
  
  /** Calculate the loss of the network using mean-squared error loss function.
   - Parameter input: Input to the network.
   - Parameter target: Target output from the network.
   - Returns: The loss of the network after the given output.
   */
  open func getMSELoss(_ input: [Float], target: [Float]) -> Float {
    let activations = feedforward(input)
    let output = activations[activations.endIndex - 1]
    return sum(square(sub(target, y: output))) / Float(target.count)
  }
  
  /** Calculate the loss of the network using cross-entropy loss function.
   - Parameter input: Input to the network.
   - Parameter target: Target output from the network.
   - Returns: The loss of the network after the given output.
   */
  open func getCrossEntropyLoss(_ input: [Float], target: [Float]) -> Float {
    let activations = feedforward(input)
    let output = activations[activations.endIndex - 1]
    let ones = [Float](repeating: 1.0, count: target.count)
    let part = add(mul(target, y: log(output)), y: mul(sub(ones, y: target), y: log(sub(ones, y: output))))
    return -(sum(part) / Float(target.count))
  }
  
  /**Combine and average weights in two neural nets.
   - Parameter otherNet: Another feedfowrd neural network.
   */
  open func combine(_ otherNet: FeedfowardNeuralNetwork) {
    precondition((numLayers == otherNet.numLayers) && (sizes == otherNet.sizes),
                 "Nets must have the same size.")
    
    var newWeights = [[Float]]()
    
    for (weight1, weight2) in zip(weights, otherNet.weights) {
      newWeights.append(div(add(weight1, y: weight2), c: 2.0))
    }
    
    weights = newWeights
  }
}
