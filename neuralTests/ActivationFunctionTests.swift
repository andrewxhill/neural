//
//  ActivationFunctionTests.swift
//  neural
//
//  Created by Carson Farmer on 5/22/17.
//  Copyright © 2017 Set. All rights reserved.
//

import XCTest
import Upsurge
@testable import neural

class activationFunctionTests: XCTestCase {

  // The activation functions tested here were compared with the equivalent
  // activation functions from TensorFlow via its Python interface:
  //
  // import tensorflow as tf
  // import numpy as np
  // # Same as input below
  // batch = np.array([[-4.0, -3.0, -2.0, -1.0],
  //                   [ 0.0,  1.0,  2.0,  3.5]])
  // x = tf.placeholder(tf.float32, shape=[None, 8])
  // # Here we're testing the softmax activation function
  // y = tf.nn.softmax(x)
  // init = tf.global_variables_initializer()
  // sess = tf.Session()
  // output = sess.run(y, feed_dict={x: batch})
  // output(6).tolist()


  let input = Matrix<Double>([[-4.0, -3.0, -2.0, -1.0],
                              [ 0.0,  1.0,  2.0,  3.5]])

  override func setUp() {
    super.setUp()
  }

  override func tearDown() {
    // Put teardown code here.
    // This method is called after invocation of each test method in class.
    super.tearDown()
  }

  func testLinearActivation() {  // Same as Activation
    // f(x) and f(x)' should both match previously computed Python versions
    let s = LinearActivation()
    let accuracy = 1e-6
    var expected = s.fx(input).elements
        assertAllEqual(expected, input.elements, with: accuracy)
    // Test derivative
    expected = s.prime(input).elements
    let actual = ValueArray(count: expected.count, repeatedValue: 1.0)
    assertAllEqual(expected, actual, with: accuracy)
  }

  func testSigmoidActivation() {
    // f(x) and f(x)' should both match previously computed Python versions
    let s = SigmoidActivation()
    let accuracy = 1e-6
    var expected = s.fx(input).elements
    var actual = ValueArray<Double>([0.017986, 0.047426, 0.119203, 0.268941,
                                     0.5, 0.731059, 0.880797, 0.970688])
    assertAllEqual(expected, actual, with: accuracy)
    // Test derivative
    expected = s.prime(input).elements
    actual = ValueArray<Double>([0.017663, 0.045177, 0.104994, 0.196612,
                                 0.25, 0.196612, 0.104994, 0.028453])
    assertAllEqual(expected, actual, with: accuracy)
  }

  func testReluActivation() {
    // f(x) and f(x)' should both match previously computed Python versions
    let s = ReluActivation()
    var expected = s.fx(input).elements
    var actual = ValueArray<Double>([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.5])
    assertAllEqual(expected, actual, with: 0.0)
    // Test derivative
    expected = s.prime(input).elements
    actual = ValueArray<Double>([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    assertAllEqual(expected, actual, with: 0.0)
  }

  func testLeakyReluActivation() {
    // f(x) and f(x)' should both match previously computed Python versions
    let s = ReluActivation(α: 0.1)
    let accuracy = 1e-6
    var expected = s.fx(input).elements
    print(expected)
    var actual = ValueArray<Double>([-0.4, -0.3, -0.2, -0.1, 0.0, 1.0, 2.0, 3.5])
    assertAllEqual(expected, actual, with: accuracy) // Could do 1e-10
    // Test derivative
    expected = s.prime(input).elements
    actual = ValueArray<Double>([0.1, 0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 1.0])
    assertAllEqual(expected, actual, with: 0.0)
  }

  func testSoftmaxActivation() {
    // f(x) and f(x)' should both match previously computed Python versions
    let s = SoftmaxActivation()
    let accuracy = 1e-6
    var expected = s.fx(input).elements
    var actual = ValueArray<Double>([0.000409, 0.001111, 0.003021, 0.008213,
                                     0.022324, 0.060684, 0.164956, 0.739281])
    assertAllEqual(expected, actual, with: accuracy)
    // TODO: Add test for f(x)' (derivative of softmax)
  }

  func testELUActivation() {
    // f(x) and f(x)' should both match previously computed Python versions
    let s = ELUActivation()
    let accuracy = 1e-6
    var expected = s.fx(input).elements
    var actual = ValueArray<Double>([-0.981684, -0.950213, -0.864665,
                                     -0.632121, 0.0, 1.0, 2.0, 3.5])
    assertAllEqual(expected, actual, with: accuracy)
    // TODO: Add test for f(x)' (derivative of elu)
  }

  func testSoftplusActivation() {
    // f(x) and f(x)' should both match previously computed Python versions
    let s = SoftplusActivation()
    let accuracy = 1e-6
    var expected = s.fx(input).elements
    var actual = ValueArray<Double>([0.018149961, 0.04858733, 0.12692805,
                                      0.31326163, 0.69314718, 1.3132616,
                                      2.1269281, 3.5297503])
    assertAllEqual(expected, actual, with: accuracy)
    // TODO: Add test for f(x)' (derivative of elu)
  }

  func testSoftsignActivation() {
    // f(x) and f(x)' should both match previously computed Python versions
    let s = SoftsignActivation()
    let accuracy = 1e-6
    var expected = s.fx(input).elements
    var actual = ValueArray<Double>([-0.80000001, -0.75, -0.66666669, -0.5,
                                     0.0, 0.5, 0.66666669, 0.77777773])
    assertAllEqual(expected, actual, with: accuracy)
    // TODO: Add test for f(x)' (derivative of elu)
  }

  func testTanHActivation() {
    // f(x) and f(x)' should both match previously computed Python versions
    let s = TanHActivation()
    let accuracy = 1e-6
    var expected = s.fx(input).elements
    var actual = ValueArray<Double>([-0.99932921, -0.99505472, -0.96402758,
                                     -0.76159418, 0.0, 0.76159418, 0.96402758,
                                     0.99817795])
    assertAllEqual(expected, actual, with: accuracy)
    // TODO: Add test for f(x)' (derivative of tanh)
  }

  func testHardSigmoidActivation() {
    // f(x) and f(x)' should both match previously computed Python versions
    // This test requires more 'work' on the TensorFlow end:
    //
    // def hard_sigmoid(x):
    //     x = (0.2 * x) + 0.5
    //     zero = tf.convert_to_tensor(0., x.dtype.base_dtype)
    //     one = tf.convert_to_tensor(1., x.dtype.base_dtype)
    //     x = tf.clip_by_value(x, zero, one)
    //     return x
    let s = HardSigmoidActivation()
    let accuracy = 1e-6
    var expected = s.fx(input).elements
    var actual = ValueArray<Double>([0.0, 0.0, 0.099999987, 0.30000001,
                                     0.5, 0.69999999, 0.89999998, 1.0])
    assertAllEqual(expected, actual, with: accuracy)
    // TODO: Add test for f(x)' (derivative of elu)

  }
}

// MARK: LinearType assert functions

public func assertAllEqual<M: LinearType>(_ expected: M, _ actual: M, with accuracy: Double) where M.Element == Double {
  XCTAssert(expected.count == actual.count)
  for (i, _) in expected.enumerated() {
    XCTAssertEqualWithAccuracy(actual[i], expected[i], accuracy: accuracy)
  }
}

