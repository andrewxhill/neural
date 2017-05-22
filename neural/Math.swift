//
//  Copyright © 2015 Jorden Hill. All rights reserved.
//  Modified work Copyright © 2017 We are Set, Inc. All rights reserved.
//

import Accelerate

var spare: Float = 0
var spareReady: Bool = false

//MARK: Vector Sum

/** Compute the vector sum of a vector.
 - Parameter x: Vector.
 - Returns: A single precision vector sum.
 */
public func sum(_ x: [Float]) -> Float {
  return cblas_sasum(Int32(x.count), x, 1)
}

//MARK: Addition

/** Add a vector to another vector.
 - Parameter x: Vector x.
 - Parameter y: Vector y.
 - Returns: A vector containing the sum of the two vectors.
 */
public func add(_ x: [Float], y: [Float]) -> [Float] {
  var result = [Float](y)
  cblas_saxpy(Int32(x.count), 1.0, x, 1, &result, 1)
  
  return result
}

/** Add a scalar elementwise to a vector (creates a vector of the scalar and then adds them).
 - Parameter x: Vector x.
 - Parameter c: scalar c.
 - Returns: A vector containing the sum of the vector and scalar.
 */
public func add(_ x: [Float], c: Float) -> [Float] {
  var result: [Float] = (1...x.count).map{_ in c}
  
  cblas_saxpy(Int32(x.count), 1.0, x, 1, &result, 1)
  
  return result
}

//MARK: Subtraction

/** Subtract a vector y from a vector x.
 - Parameter x: Vector x.
 - Parameter y: Vector y.
 - Returns: A vector containing the difference of x and y.
 */
public func sub(_ x: [Float], y: [Float]) -> [Float] {
  var result = [Float](x)
  
  vDSP_vsub(y, 1, x, 1, &result, 1, vDSP_Length(x.count))
  return result
}

/** Subtract a scalar c from a vector x.
 - Parameter x: Vector x.
 - Parameter c: Scalar c.
 - Returns: A vector containing the difference of the scalar and the vector.
 */
public func sub(_ x: [Float], c: Float) -> [Float] {
  var result = (1...x.count).map{_ in c}
  
  catlas_saxpby(Int32(x.count), 1.0, x, 1, -1.0, &result, 1)
  
  return result
}

//MARK: Multiplication

/** Multiply a vector x by a vector y.
 - Parameter x: Vector x.
 - Parameter y: Vector y.
 - Returns: The product of vector x and vector y.
 */
public func mul(_ x: [Float], y: [Float]) -> [Float] {
  var result = [Float](repeating: 0.0, count: x.count)
  
  vDSP_vmul(x, 1, y, 1, &result, 1, vDSP_Length(x.count))
  
  return result
}

/** Multiply a vector x by a scalar y.
 - Parameter x: Vector x.
 - Parameter c: scalar c.
 - Returns: The product of vector x multiplied elementwise by scalar c.
 */
public func mul(_ x: [Float], c: Float) -> [Float] {
  var result = [Float](x)
  
  cblas_sscal(Int32(x.count), c, &result, 1)
  
  return result
}

/**Multiply a matrix A by a vector x.
 - Parameters:
 - A: matrix A.
 - m: Number of rows in matrix A.
 - n: Number of columns in matrix A.
 - x: Vector x.
 - Returns: A vector product of matrix A and vector x.
 */
public func mvMul(_ A: [Float], m: Int, n: Int, x: [Float]) -> [Float] {
  var results: [Float] = (1...Int(m)).map{_ in 0.0}
  
  cblas_sgemv(CblasRowMajor, CblasNoTrans, Int32(m), Int32(n), 1, A, Int32(n), x, 1, 0, &results, 1)
  
  return results
}

public func tmvMul(_ A: [Float], m: Int, n: Int, x: [Float]) -> [Float] {
  var results: [Float] = (1...Int(n)).map{_ in 0.0}
  
  cblas_sgemv(CblasRowMajor, CblasTrans, Int32(m), Int32(n), 1, A, Int32(n), x, 1, 0, &results, 1)
  
  return results
}


//MARK: Division

/** Divide a vector x by a vector y.
 - Parameter x: Vector to be divided.
 - Parameter y: Divisor vector.
 - Returns: A vector result of x divided by y.
 */
public func div(_ x: [Float], y: [Float]) -> [Float] {
  var results = [Float](repeating: 0.0, count: x.count)
  
  vvdivf(&results, x, y, [Int32(x.count)])
  
  return results
}

/** Divide a vector x by a scalar y
 - Parameter x: Vector x.
 - Parameter c: Scalar c.
 - Returns: A vector containing x dvidided elementwise by vector c.
 */
public func div(_ x: [Float], c: Float) -> [Float] {
  let divisor = [Float](repeating: c, count: x.count)
  var result = [Float](repeating: 0.0, count: x.count)
  
  vvdivf(&result, x, divisor, [Int32(x.count)])
  
  return result
}

//MARK: Special elementwise functions

/** Perform an elementwise exponentiation on a vector.
 - Parameter x: Vector x.
 - Returns: A vector containing x exponentiated elementwise.
 */
public func exp(_ x: [Float]) -> [Float] {
  var results = [Float](repeating: 0.0, count: x.count)
  
  vvexpf(&results, x, [Int32(x.count)])
  
  return results
}

/** Square a vector elementwise.
 - Parameter x: Vector x.
 - Returns: A vector containing elementwise squares of vectir x.
 */
public func square(_ x: [Float]) -> [Float] {
  var results = [Float](repeating: 0.0, count: x.count)
  
  vDSP_vsq(x, 1, &results, 1, vDSP_Length(x.count))
  
  return results
}

/**Negate each element in a vector.
 - Parameter x: Vector x.
 - Returns: An elementwise negation of vector x.
 */
public func neg(_ x: [Float]) -> [Float] {
  var results = [Float](repeating: 0.0, count: x.count)
  
  vDSP_vneg(x, 1, &results, 1, vDSP_Length(x.count))
  
  return results
}

/** Compute the log of each element in a vector.
 - Parameter x: Vector x.
 - Returns: The elementwise log of vector x.
 */
public func log(_ x: [Float]) -> [Float] {
  var result = [Float](repeating: 0.0, count: x.count)
  
  vvlogf(&result, x, [Int32(x.count)])
  
  return result
}

/** Compute the reciprocal of each element in a vector.
 - Parameter x: Vector x.
 - Returns: The elementwise reciprocal of vector x.
 */
public func rec(_ x: [Float]) -> [Float] {
  var result = [Float](repeating: 0.0, count: x.count)
  
  vvrecf(&result, x, [Int32(x.count)])
  
  return result
}

//MARK: Matrix manipulations

/**Calculate outer product of two vectors.
 - Parameter x: Vector x
 - Parameter y: Vector y
 - Returns: A matrix of x.count rows and y.count columns.
 */
public func outer(_ x: [Float], y: [Float]) -> [Float] {
  var result = [Float](repeating: Float(), count: x.count * y.count)
  
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, Int32(x.count), Int32(y.count), Int32(1),
              1.0, x, Int32(1), y, Int32(y.count), 0.0, &result, Int32(y.count))
  
  return result
}

//MARK: RNGs

//Random gaussian
/**Random gaussian generator.
 - Returns: A random gaussian.
 */
public func rand_gauss() -> Float {
  if (spareReady) {
    spareReady = false;
    
    return spare;
  }
  else {
    var u: Float
    var v: Float
    var s: Float
    
    repeat {
      u = (Float)(2.0 * drand48() - 1.0);
      v = (Float)(2.0 * drand48() - 1.0);
      s = u * u + v * v;
    } while ( s >= 1.0 );
    
    let mul = (Float)(sqrt( (-2.0 * log(s)) / s));
    spare = v * mul
    spareReady = true
    
    return u * mul
  }
}

/**Uniform distribution random for initializing weights.
 - Parameter n: Number of connections from previous layer.
 - Returns: A uniform distribution between the interval [-1/sqrt(n), 1/sqrt(n)].
 */
func initRand(_ n: Int) -> Float {
  let ARC4RANDOM_MAX: Float = 0x100000000
  let b = sqrtf(Float(1 / (Float(n))))
  let range = b - (-b)

  return ((Float(arc4random()) / Float(ARC4RANDOM_MAX)) * range - b)
}

func uniform(_ lo: Float = -1, hi: Float = 1) -> Float {
  let ARC4RANDOM_MAX: Float = 0x100000000
  let range = hi - lo
  return ((Float(arc4random()) / Float(ARC4RANDOM_MAX)) * range + lo)
}

//MARK: Activation Functions

/**A Rectified Linear Unit activation function.
 - Parameter x: A vector x.
 - Returns: A vector z = max(0,x).
 */
func relu(_ x: [Float]) -> [Float] {
  let z: [Float] = x.map({($0 < 0.0) ? 0.0 : $0})
  
  return z
}

/** A sigmoidal activation function.
 - Parameter x: A vector x.
 - Returns: A vector z = (1 / (1 + e^-x)).
 */
func sigmoid(_ x: [Float]) -> [Float] {
  let z: [Float] =  rec(add(exp(neg(x)), c: 1.0))
  
  return z
}

/** Hyperbolic tangent activation function.
 - Parameter x: A vector x.
 - Returns: A vector z = tanh(x).
 */
public func tanh(_ x: [Float]) -> [Float] {
  var results = [Float](repeating: 0.0, count: x.count)
  
  vvtanhf(&results, x, [Int32(x.count)])
  
  return results
}

//MARK: Activation function derivatives

/** Sigmoid prime function.
 - Parameter x: A vector x.
 - Returns: A vector y = (sigmoid(x) * (1 - sigmoid(x)).
 */
func sigmoidPrime(_ x: [Float]) -> [Float] {
  return mul(sigmoid(x), y: add(neg(sigmoid(x)), c: 1.0))
}

/** Hyperbolic tangent prime function.
 - Parameter x: A vector x.
 - Returns: A vector y = (1 - tanh(x)^2).
 */
func tanhPrime(_ x: [Float]) -> [Float] {
  return add(neg(square(tanh(x))), c: 1.0)
}

/** ReLU prime function.
 - Parameter x: A vector x.
 - Returns: A vector y = (x > 0 = 1, x <= 0 = 0).
 */
func reluPrime(_ x: [Float]) -> [Float] {
  let activation: [Float] = x.map({($0 <= 0.0) ? 0.0 : 1})
  
  return activation
}

//MARK: Softmax function

/** Softmax function.
 - Parameter z: A vector z.
 - Returns: A vector y = (e^z / sum(e^z))
 */
func softmax(_ z: [Float]) -> [Float] {
  let x = exp(sub(z, c: z.max()!))
  
  return div(x, c: sum(x))
}

/** Find max indices of each array in two-dimensional array.
 - Parameter a: Two-dimensional array.
 - Returns an array containing the index of the largest element in each array.
 */
func maxIndex(_ a: [[Float]]) -> [Int] {
  var maxes = [Int]()
  for b in a {
    maxes.append(Int(cblas_isamax(Int32(b.count), b, 1)))
  }
  return maxes
}
