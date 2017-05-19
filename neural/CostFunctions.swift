//  Copyright © 2017 We are Set, Inc. All rights reserved.

extension FeedfowardNeuralNetwork {
  func QuadraticError(_ inputs: [[Float]], _ target: [Float],
                      _ z: [[Float]]) -> [Float] {
    var delta = [Float]()
    // Create delta for last layer based on output, prior to backward pass
    switch activationFunction {
    case "sigmoid":
      delta = mul(sub(inputs[inputs.endIndex - 1], y: target),
                  y: sigmoidPrime(z[z.endIndex - 1]))
    case "tangent":
      delta = mul(sub(inputs[inputs.endIndex - 1], y: target),
                  y: tanhPrime(z[z.endIndex - 1]))
    case "relu":
      delta = mul(sub(inputs[inputs.endIndex - 1], y: target),
                  y: reluPrime(z[z.endIndex - 1]))
    default:
      print("Net somehow acquired inccorect function name, using sigmoid.")
      activationFunction = "sigmoid"
      delta = mul(sub(inputs[inputs.endIndex - 1], y: target),
                  y: sigmoidPrime(z[z.endIndex - 1]))
    }
    return delta
  }

  func CrossEntropyError(_ inputs: [[Float]], _ target: [Float]) -> [Float] {
    /// Create delta for last layer based on output, prior to backward pass
    /// Reference: https://arxiv.org/abs/1702.05659
    let delta: [Float] = sub(inputs[inputs.endIndex - 1], y: target)
    return delta
  }

  func SquaredError(_ inputs: [[Float]], _ target: [Float]) -> [Float] {
    let output = inputs[inputs.endIndex - 1]
    return square(sub(target, y: output))
  }
}
