//
//  Copyright © 2015 Jorden Hill. All rights reserved.
//  Modified work Copyright © 2017 We are Set, Inc. All rights reserved.

public extension FeedfowardNeuralNetwork {
  /**Use Metal GPU functions to perform a forward pass.
   - Parameter input: The input to the network.
   - Returns: An array of the activations at each layer of the network.
   */
  func GPUFeedforward(_ input: [Float]) -> [[Float]] {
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

  /**Metal version of backpropagation helper function.
   - Parameter input: Input to neural network.
   - Parameter target: Target output of the network.
   - Returns: The changes in the weights and biases of the network.
   */
  func gpuBackprop(_ input: [Float], target: [Float]) -> ([[Float]], [[Float]]){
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

}
