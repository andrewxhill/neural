//
//  ActivationFunctions.swift
//  neural
//
//  Created by Carson Farmer on 5/20/17.
//  Copyright © 2016 Laura Graesser. All rights reserved.
//  Copyright © 2017 Set. All rights reserved.
//

/// Sigmoid activation class
public class SigmoidActivation {

  /// Sigmoid activation function
  ///
  /// - Parameter x: 2D array of input neurons to be activated.
  /// - Returns: 2D array of activated neurons.
  public func fun(_ x: [[Float]]) -> [[Float]] {
    let z: [[Float]] =  x.map{rec(add(exp(neg($0)), c: 1.0))}
    return z
  }

  /// Derivative of the sigmoid function
  ///
  /// - Parameter x: 2D array of activated neurons/weights.
  /// - Returns: 2D array
  public func prime(_ x: [[Float]]) -> [[Float]] {
    // TODO: Find better way to reference this class type...
    let p: [[Float]] = fun(x)
    let z: [[Float]] = p.map{mul($0, y: add(neg($0), c: 1.0))}
    return z
  }
}
