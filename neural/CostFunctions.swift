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

/// MARK: Cost Function Classes

/// Cost function comments:
/// Output is a 2D matrix containing the predicted output of a neural network
/// for a batch of training data
/// y is 2D matrix containing the correct output for a batch of training data
/// Each row corresponds to a data example, each column to an output node/feaure
/// Element wise multiplication instead of a dot product is used to ensure that
/// relevant values are squared when there are multiple examples and multiple
/// output features


/// Quadratic Cost Class
public class QuadraticCost {

  let name: String = "quadratic"
  var lambda: Float = 1.0

  /// Initialize the cost function class
  ///
  /// - Parameters:
  ///   - lambda: Scalar regularization value.
  public init(lambda: Float = 1.0) {
    self.lambda = lambda
  }

  /// Cost function cost
  ///
  /// Cost = 1 / 2n sum_x || y - output ||^ 2
  /// Can be used with any activation function in the output layer, however
  /// sigmoid is preferred
  ///
  /// - Parameters:
  ///   - output: 2D matrix (array of arrays) containing predicted output.
  ///   - y: 2D matrix (array of arrays) containing correct (observed) output.
  ///   - weights: 2D matrix (array of arrays) of Network weights
  public func computeCost(output: [[Float]], y: [[Float]],
                          weights: [[Float]]) -> Float {
    let numPoints = Float(output.count)  // Size of 'batch'

    /// Compute error/difference between expected (output) and observed (y)
    let diff: [[Float]] = zip(y, output).map{sub($0, y: $1)}

    /// Regularization cost
    var sumWeights: Float = 0.0
    var regularization: Float = 0.0
    for w in weights {
      sumWeights += sum(mul(w, y: w))
      regularization = (lambda * sumWeights) / (numPoints * 2.0)
    }
    let right: Float = (2.0 * numPoints) + regularization
    let left = diff.reduce(0.0, {$0 + sum(mul($1, y: $1))})
    return left / right
  }

  /// Derivative of the quadratic cost function
  ///
  /// - Parameters:
  ///   - output: 2D matrix (array of arrays) containing predicted output.
  ///   - y: 2D matrix (array of arrays) containing correct (observed) output.
  public static func costPrime(output: [[Float]], y: [[Float]]) -> [[Float]] {
    return zip(output, y).map{sub($0, y: $1)}
  }
}
