//
//  ActivationFunctions.swift
//  neural
//
//  Created by Carson Farmer on 5/20/17.
//  Copyright © 2017 Set. All rights reserved.
//
// References: https://en.wikipedia.org/wiki/Activation_function
//             https://keras.io/activations/
//             https://arxiv.org/pdf/1603.00391.pdf - noisy activation functions

import Upsurge

// Linear (identity) activation class
public class Activation {

  /// Linear (aka identity) activation function
  ///
  /// - Parameter x: 2D Matrix of input neurons to be activated
  /// - Returns: 2D Matrix of activated neurons
  public func fx(_ x: Matrix<Double>) -> Matrix<Double> {
    return x.copy()
  }

  /// Derivative of linear activation function
  ///
  /// - Parameter x: 2D Matrix of activated neurons
  /// - Returns: 2D Matrix of derivatives
  public func prime(_ x: Matrix<Double>) -> Matrix<Double> {
    let z: Matrix<Double> = Matrix(rows: x.rows, columns: x.columns,
                                   repeatedValue: 1.0)
    return z
  }
}

/// Linear (alias for base Activation)
public class LinearActivation: Activation {}

/// Sigmoid
public class SigmoidActivation: Activation {

  /// Sigmoid activation function
  /// Also known as logistic and/or soft step activation
  ///
  /// - Parameter x: 2D Matrix of input neurons to be activated
  /// - Returns: 2D Matrix of activated neurons
  public override func fx(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = rec(exp(neg(x.elements)) + 1.0)
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }

  /// Derivative of sigmoid function
  ///
  /// - Parameter x: 2D Matrix of activated neurons
  /// - Returns: 2D Matrix of derivatives
  public override func prime(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = fx(x).elements
    return Matrix<Double>(rows: x.rows, columns: x.columns,
                          elements: z*(neg(z) + 1.0))
  }
}

/// Rectified linear unit (ReLU)
public class ReluActivation: Activation {
  public var α: Double = 0.0

  /// Initialize rectified linear unit activation
  ///
  /// - Parameter α: Parameter to control 'leakiness' of linear unit. Setting
  ///   α = 0.0 gives a standard ReLU, whereas setting α > 0.0  gives a leaky
  ///   version of a Rectified Linear Unit. This allows a small gradient when
  ///   the unit is not active.
  public init(α: Double = 0.0) {
    self.α = α
  }

  /// Rectified linear unit (ReLU) activation function
  /// f(x) = α * x for x < 0, f(x) = x for x >= 0.
  ///
  /// - Parameter x: 2D Matrix of input neurons to be activated
  /// - Returns: 2D Matrix of activated neurons
  public override func fx(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = ValueArray(x.elements.map{$0 < 0.0 ? α*$0 : $0})
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }

  /// Derivative of ReLU function
  ///
  /// - Parameter x: 2D Matrix of activated neurons
  /// - Returns: 2D Matrix of derivatives
  public override func prime(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = ValueArray(x.elements.map{$0 < 0.0 ? α : 1.0})
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }
}

/// Softmax
public class  SoftmaxActivation: Activation {

  /// Softmax activation function
  ///
  /// References:
  /// http://eli.thegreenplace.net/2016/the-softmax-function-and-its-derivative/
  ///
  /// - Parameter x: 2D Matrix of input neurons to be activated
  /// - Returns: 2D Matrix of activated neurons
  public override func fx(_ x: Matrix<Double>) -> Matrix<Double> {
    /// NOTE: Exponentiation can be unstable in some cases (i.e., maximal
    /// representable Double in Swift is on the order of 10^308)...
    let shiftx = x.elements - max(x.elements)  // Here's how we deal with that!
    let z = exp(shiftx)
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z/sum(z))
  }

  /// Derivative of softmax function
  /// f(x)' = f(x)(δ - f(x)), or f(x)(1 - f(x)) for i = j and -f(x)^2 for i ≠ j
  ///
  /// - Parameter x: 2D Matrix of activated neurons
  /// - Returns: 2D Matrix of derivatives
  public override func prime(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = fx(x).elements
    let elements = z * (kronecker(rows: x.rows, columns: x.columns) - z)
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: elements)
  }
}

// Exponential linear unit (ELU)
public class ELUActivation: Activation {
  public var α: Double = 1.0

  /// Initialize rectified linear unit activation
  ///
  /// - Parameter α: Parameter to control 'leakiness' of linear unit.
  public init(α: Double = 1.0) {
    self.α = α
  }

  /// Exponential linear unit (ELU) activation function
  /// f(α, x) = α * (exp(x) - 1) for x < 0, f(x) = x for x >= 0
  ///
  /// References:
  /// https://arxiv.org/abs/1511.07289v3
  /// https://arxiv.org/abs/1511.07289v1
  ///
  /// - Parameter x: 2D Matrix of input neurons to be activated
  /// - Returns: 2D Matrix of activated neurons
  public override func fx(_ x: Matrix<Double>) -> Matrix<Double> {
    /// NOTE: Exponentiation can be unstable in some cases (i.e., maximal
    /// representable Double in Swift is on the order of 10^308)...
    let z = ValueArray(x.elements.map{$0 < 0.0 ? (exp($0) - 1.0)*α : $0})
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }

  /// Derivative of softmax exponential linear unit
  /// f(α, x)' = f(x) + α for x < 0, 1 for x ≥ 0
  ///
  /// - Parameter x: 2D Matrix of activated neurons
  /// - Returns: 2D Matrix of derivatives
  public override func prime(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = fx(x).elements
    let elements = z * (kronecker(rows: x.rows, columns: x.columns) - z)
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: elements)
  }
}

// SoftPlus
public class SoftplusActivation: Activation {

  /// SoftPlus activation function
  /// f(x) = ln(1 + exp(x))
  ///
  /// References:
  /// http://proceedings.mlr.press/v15/glorot11a/glorot11a.pdf
  ///
  /// - Parameter x: 2D Matrix of input neurons to be activated
  /// - Returns: 2D Matrix of activated neurons
  public override func fx(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = log(exp(x.elements) + 1)
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }

  /// Derivative of softplus activation function
  /// f(x)' = 1 / (1 + exp(-x))
  ///
  /// - Parameter x: 2D Matrix of activated neurons
  /// - Returns: 2D Matrix of derivatives
  public override func prime(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = rec(exp(neg(x.elements)) + 1)
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }
}

// Softsign
public class SoftsignActivation: Activation {

  /// Softsign activation function
  /// f(x) = x / (1 + |x|)
  ///
  /// References:
  /// http://jmlr.org/proceedings/papers/v9/glorot10a/glorot10a.pdf
  ///
  /// - Parameter x: 2D Matrix of input neurons to be activated
  /// - Returns: 2D Matrix of activated neurons
  public override func fx(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = x.elements / (abs(x.elements) + 1)
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }

  /// Derivative of softsign activation function
  /// f(x)' = 1 / (1 + |x|)^2
  ///
  /// - Parameter x: 2D Matrix of activated neurons
  /// - Returns: 2D Matrix of derivatives
  public override func prime(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = rec(pow(abs(x.elements), 2.0))
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }
}

// Hyperbolic Tangent (TanH)
public class TanHActivation: Activation {

  /// Hyperbolic tangent activation function
  /// f(x) = tanh(x) = 2 / (1 + exp(-2x)) - 1
  ///
  /// References:
  /// https://en.wikipedia.org/wiki/Hyperbolic_function#Hyperbolic_tangent
  ///
  /// - Parameter x: 2D Matrix of input neurons to be activated
  /// - Returns: 2D Matrix of activated neurons
  public override func fx(_ x: Matrix<Double>) -> Matrix<Double> {
    return Matrix<Double>(rows: x.rows, columns: x.columns,
                          elements: tanh(x.elements))
  }

  /// Derivative of hyperbolic tangent activation function
  /// f(x)' = 1 - f(x)^2
  ///
  /// - Parameter x: 2D Matrix of activated neurons
  /// - Returns: 2D Matrix of derivatives
  public override func prime(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = neg(pow(fx(x).elements, 2.0)) + 1.0
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }
}

/// Approximation of sigmoid (hard sigmoid)
public class HardSigmoidActivation: Activation {

  /// Approximation of sigmoid (hard sigmoid) activation function
  ///
  /// More approximate and faster than ultra fast sigmoid
  /// Approx in 3 parts: 0, scaled linear, 1.
  /// Removing the slope and shift does not make it faster.
  ///
  /// - Parameter x: 2D Matrix of input neurons to be activated
  /// - Returns: 2D Matrix of activated neurons
  public override func fx(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = clip(x.elements * 0.2 + 0.5, low: 0.0, high: 1.0)
//    let z = ValueArray(x.elements.map{min(1.0, max(0.0, 0.2 * $0 + 0.5))
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }

  /// Derivative of hard sigmoid function
  ///
  /// - Parameter x: 2D Matrix of activated neurons
  /// - Returns: 2D Matrix of derivatives
  public override func prime(_ x: Matrix<Double>) -> Matrix<Double> {
    let z = ValueArray(x.elements.map{el in el < -2.5 || el > 2.5 ? 0.0 : 0.2})
    return Matrix<Double>(rows: x.rows, columns: x.columns, elements: z)
  }
}


