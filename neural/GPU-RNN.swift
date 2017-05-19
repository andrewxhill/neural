//
//  Copyright © 2015 Jorden Hill. All rights reserved.
//  Modified work Copyright © 2017 We are Set, Inc. All rights reserved.

public extension RNN {

  //MARK: GPU Compute

  func GPUCompute(_ input: [[Float]]) -> ([[Float]], [[Float]]) {
    let start: [Float] = (1...hiddenDim).map{_ in 0.0}
    let T = input.count;
    var layers: [[Float]] = (1...T).map{_ in (1...hiddenDim).map{_ in 0.0}}

    layers[0] = GPU.add(GPU.mvMul(whx, m: hiddenDim, n: inputDim, vector: input[0]),
                        y: GPU.mvMul(whh, m: hiddenDim, n: hiddenDim, vector: start))

    for t in 1 ..< T {
      layers[t] = GPU.add(GPU.mvMul(whx, m: hiddenDim, n: inputDim, vector: input[t]),
                          y: GPU.mvMul(whh, m: hiddenDim, n: hiddenDim, vector: layers[t - 1]))
    }

    if (activationFunction == "tangent") {
      return GPUTanh(T, layers: layers)
    } else if (activationFunction == "relu") {
      return GPURelu(T, layers: layers)
    } else {
      return GPUSigmoid(T, layers: layers)
    }
  }

  //MARK: GPU Activation Function Computation

  func GPUSigmoid(_ T: Int, layers: [[Float]]) -> ([[Float]], [[Float]]) {
    var s: [[Float]] = (1...T).map{_ in (1...hiddenDim).map{_ in 0.0}}
    var o: [[Float]] = (1...T).map{_ in (1...inputDim).map{_ in 0.0}}

    for t in 0 ..< T {
      s[t] = GPU.sigmoid(layers[t])
      o[t] = softmax(GPU.mvMul(why, m: inputDim, n: hiddenDim, vector: s[t]))
    }

    return (s, o)
  }

  func GPUTanh(_ T: Int, layers: [[Float]]) -> ([[Float]], [[Float]]) {
    var s: [[Float]] = (1...T).map{_ in (1...hiddenDim).map{_ in 0.0}}
    var o: [[Float]] = (1...T).map{_ in (1...inputDim).map{_ in 0.0}}

    for t in 0 ..< T {
      s[t] = GPU.tanh(layers[t])
      o[t] = softmax(GPU.mvMul(why, m: inputDim, n: hiddenDim, vector: s[t]))
    }

    return (s, o)
  }

  func GPURelu(_ T: Int, layers: [[Float]]) -> ([[Float]], [[Float]]) {
    var s: [[Float]] = (1...T).map{_ in (1...hiddenDim).map{_ in 0.0}}
    var o: [[Float]] = (1...T).map{_ in (1...inputDim).map{_ in 0.0}}

    for t in 0 ..< T {
      s[t] = GPU.relu(layers[t])
      o[t] = softmax(GPU.mvMul(why, m: inputDim, n: hiddenDim, vector: s[t]))
      
    }
    
    return (s, o)
  }

}
