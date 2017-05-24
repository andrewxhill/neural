//
//  Matrix+Upsurge.swift
//  neural
//
//  Created by Carson Farmer on 5/22/17.
//  Copyright © 2017 Set. All rights reserved.
//

import Upsurge

// Compute `x^alpha` for each element of `x`, return a new `ValueArray` with the results
public func pow<M: LinearType>(_ x: M, _ y: Float) -> ValueArray<Float> where M.Element == Float {
  precondition(x.step == 1, "pow doesn't support step values other than 1")
  let z = ValueArray<Float>(count: x.count, repeatedValue: y)
  return pow(z, x as! ValueArray<Float>)
}

// Compute `x^alpha` for each element of `x`, return a new `ValueArray` with the results
public func pow<M: LinearType>(_ x: M, _ y: Double) -> ValueArray<Double> where M.Element == Double {
  precondition(x.step == 1, "pow doesn't support step values other than 1")
  let z = ValueArray<Double>(count: x.count, repeatedValue: y)
  return pow(z, x as! ValueArray<Double>)
}

