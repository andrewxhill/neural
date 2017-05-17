//
//  neuralTests.swift
//  neuralTests
//
//  Created by Andrew Hill on 5/17/17.
//  Copyright © 2017 We are Set, Inc. All rights reserved.
//

import XCTest
@testable import neural

class neuralTests: XCTestCase {

    override func setUp() {
        super.setUp()
        // Put setup code here. This method is called before the invocation of each test method in the class.
    }
    
    override func tearDown() {
        // Put teardown code here. This method is called after the invocation of each test method in the class.
        super.tearDown()
    }

  func testTrainFeedForward() {
    // Create a network with 3 inputs, one hidden layer of 6 neurons, and an output array with 1 value
    let inputDimension = [3]
    let outputDimension = [1]
    let hiddenLayerDimensions = [4, 5] // we aren't limited to a single hidden layer, this could be [6, 12, 9]

    // so our input dimensions will be [3, 4, 5, 1]
    let ourSizes = inputDimension + hiddenLayerDimensions + outputDimension

    let network: FeedfowardNeuralNetwork = FeedfowardNeuralNetwork(size: ourSizes, activateFunction: "sigmoid")

    // train the network for the input array of 3 values, 0 or 1. e.g. [0,1,0]
    // we train on a made up thing, where
    //    [1,0,0] = 0.0
    //    [0,1,0] = 0.5
    //    [0,0,1] = 1.0
    // we create 10,000 random variations with the above truth and train
    for _ in 0..<10000{
      var input: [Float] = [1, 0, 0]
      var target: Float = 0
      let r = drand48()
      if r > 1/3.0 {
        input = [0, 1, 0]
        target = 0.5
        if r > 2/3.0 {
          input = [0, 0, 1]
          target = 1.0
        }
      }
      network.backpropagate(input, target: [target], learningRate: 0.15)
    }
    // next we run predictions on inputs and see if they reasonable (with 0.2) match our expected result
    XCTAssert(network.feedforward([1,0,0]).last![0] < 0.2)
    XCTAssert(abs(network.feedforward([0,1,0]).last![0] - 0.5) < 0.2)
    XCTAssert(network.feedforward([0,0,1]).last![0] > 0.8)

    // we can also export the weights and biases of the trained network, which should match our expected
    // dimensions. 

    let biases = network.getBiases()
    let weights = network.getWeights()

    var previousLayerSize = inputDimension[0]

    for i in 0..<hiddenLayerDimensions.count {
      XCTAssert(biases[i].count == hiddenLayerDimensions[i])
      XCTAssert(weights[i].count == hiddenLayerDimensions[i] * previousLayerSize)
      previousLayerSize = hiddenLayerDimensions[i]
    }
    XCTAssert(weights.last!.count == previousLayerSize * outputDimension[0])
  }

  func testRestartFeedForward() {
    let ourSizes = [3, 4, 5, 1]
    let network: FeedfowardNeuralNetwork = FeedfowardNeuralNetwork(size: ourSizes, activateFunction: "sigmoid")
    // Here we define and set our pretrained network with same input, hidden and output dimensions
    let biases: [[Float]] =  [[-0.060537219, -0.0325939544, -0.0706986636, -0.171970233], [-0.240222678, 0.0241497252, -0.0107923876, 0.0741840526, 0.0804025233], [-0.672076523]]
    let weights: [[Float]] =  [[1.22002542, -0.0821922943, -0.658408225, -0.324558496, 0.127297118, 0.820811987, -0.831968009, -0.44268015, 0.991961479, -1.11727118, -0.240948081, 1.56941712], [-1.74953341, 0.372355491, 0.900343537, 1.21868217, 0.465192229, -0.538249135, -0.398644447, -0.400125861, 0.809097826, -0.446568459, 0.139477879, -0.560443223, -2.53332233, 0.0884524882, 0.558539629, 2.20682478, 1.66090322, -0.120801538, -0.563928485, -1.46452796], [2.15631652, -0.857669294, -1.16791141, 3.36884642, -2.46238208]]
    let updateSuccess = network.updateNetwork(biases: biases, weights: weights)

    XCTAssert(updateSuccess == true)

    // now, without any training our network should already be predictive
    XCTAssert(network.feedforward([1,0,0]).last![0] < 0.2)
    XCTAssert(abs(network.feedforward([0,1,0]).last![0] - 0.5) < 0.2)
    XCTAssert(network.feedforward([0,0,1]).last![0] > 0.8)

    // and since now new learning happened, our output weights/biases should equal our pretrained
    XCTAssert(biases.first!.count == network.getBiases().first!.count)
    XCTAssert(weights.first!.count == network.getWeights().first!
      .count)
  }
}
