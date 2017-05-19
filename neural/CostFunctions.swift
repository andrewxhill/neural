//  Copyright © 2017 We are Set, Inc. All rights reserved.

extension FeedfowardNeuralNetwork {
  func QuadraticError(_ activations: [[Float]], _ target: [Float], _ zVals: [[Float]]) -> [Float] {
    var delta = [Float]()
    //Create delta for last layer based on output, do a backward pass
    switch activationFunction {
    case "sigmoid":
      delta = mul(sub(activations[activations.endIndex - 1], y: target), y: sigmoidPrime(zVals[zVals.endIndex - 1]))
    case "tangent":
      delta = mul(sub(activations[activations.endIndex - 1], y: target), y: tanhPrime(zVals[zVals.endIndex - 1]))
    case "relu":
      delta = mul(sub(activations[activations.endIndex - 1], y: target), y: reluPrime(zVals[zVals.endIndex - 1]))
    default:
      print("Net somehow acquired inccorect function name, using sigmoid by default.")
      activationFunction = "sigmoid"
      delta = mul(sub(
        activations[activations.endIndex - 1],
        y: target), y: sigmoidPrime(zVals[zVals.endIndex - 1]))
    }
    return delta
  }
}
