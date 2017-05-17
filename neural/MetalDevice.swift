//  MetalDevice.swift
//  Birdbrain
//  A collection of swift functions that will send a message to perform the called metal function.

import Foundation
import Metal

public class MetalDevice {
  fileprivate var device: MTLDevice
  fileprivate var commandQueue: MTLCommandQueue
  fileprivate var pipelineState: MTLComputePipelineState!
  fileprivate var commandBuffer: MTLCommandBuffer!
  fileprivate var library: MTLLibrary!
  
  init() {
    device = MTLCreateSystemDefaultDevice()!
    commandQueue = device.makeCommandQueue()
    pipelineState = nil
    library = device.newDefaultLibrary()!
  }
  
  /** Perform a sigmoid nonlinearity function on the vector.
   - Parameter vector: The vector.
   - Returns: The result of applying the function to the vector.
   */
  func sigmoid(_ vector: [Float]) -> [Float] {
    let function = library.makeFunction(name: "sigmoid")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: vector.count)
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let inputBuffer = device.makeBuffer(bytes: vector, length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(inputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 1)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(vector.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: vector.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: vector.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Perform a hyperbolic tangent nonlinearity function on the vector.
   - Parameter vecotr: The vector.
   - Returns: The result of applying the function to the vector.
   */
  func tanh(_ vector: [Float]) -> [Float] {
    let function = library.makeFunction(name: "tanh")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: vector.count)
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let inputBuffer = device.makeBuffer(bytes: vector, length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(inputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 1)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(vector.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: vector.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: vector.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Perform a hyperbolic tangent nonlinearity function on the vector.
   - Parameter vector: The vector.
   - Returns: The result of applying the function to the vector.
   */
  func relu(_ vector: [Float]) -> [Float] {
    let function = library.makeFunction(name: "relu")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: vector.count)
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let inputBuffer = device.makeBuffer(bytes: vector, length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(inputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 1)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(vector.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: vector.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: vector.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Perform a sigmoid nonlinearity function on the vector.
   - Parameter vector: The vector.
   - Returns: The result of applying the function to the vector.
   */
  func sigmoidPrime(_ vector: [Float]) -> [Float] {
    let function = library.makeFunction(name: "sigmoid_prime")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: vector.count)
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let inputBuffer = device.makeBuffer(bytes: vector, length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(inputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 1)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(vector.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: vector.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: vector.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Perform a hyperbolic tangent nonlinearity function on the vector.
   - Parameter vecotr: The vector.
   - Returns: The result of applying the function to the vector.
   */
  func tanhPrime(_ vector: [Float]) -> [Float] {
    let function = library.makeFunction(name: "tanh_prime")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: vector.count)
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let inputBuffer = device.makeBuffer(bytes: vector, length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(inputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 1)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(vector.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: vector.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: vector.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Perform a hyperbolic tangent nonlinearity function on the vector.
   - Parameter vector: The vector.
   - Returns: The result of applying the function to the vector.
   */
  func reluPrime(_ vector: [Float]) -> [Float] {
    let function = library.makeFunction(name: "relu_prime")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: vector.count)
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let inputBuffer = device.makeBuffer(bytes: vector, length: vector.count * MemoryLayout<Float>.size,
                                        options: MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: vector.count * MemoryLayout<Float>.size,
                                         options: MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(inputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 1)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(vector.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: vector.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: vector.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Perform elementwise negation of the vector
   - Parameter x: The vector.
   - Returns: The vector with every element negated.
   */
  func neg(_ vector: [Float]) -> [Float] {
    let function = library.makeFunction(name: "neg")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: vector.count)
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let inputBuffer = device.makeBuffer(bytes: vector, length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(inputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 1)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(vector.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: vector.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: vector.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Perform elementwise exponentiation of the vector
   - Parameter x: The vector.
   - Returns: The vector with every element exponentiated.
   */
  func exp(_ vector: [Float]) -> [Float] {
    let function = library.makeFunction(name: "exp")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: vector.count)
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let inputBuffer = device.makeBuffer(bytes: vector, length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(inputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 1)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(vector.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: vector.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: vector.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Perform elementwise square of the vector
   - Parameter x: The vector.
   - Returns: The vector with every element squared.
   */
  func square(_ vector: [Float]) -> [Float] {
    let function = library.makeFunction(name: "square")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: vector.count)
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let inputBuffer = device.makeBuffer(bytes: vector, length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: vector.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(inputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 1)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(vector.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: vector.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: vector.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Add two vectors.
   - Parameter x: First vector.
   - Parameter y: Second vector.
   - Returns: The result of adding vectors x and y.
   */
  func add(_ x: [Float], y: [Float]) -> [Float] {
    let function = library.makeFunction(name: "add")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: x.count)
    let dim: [UInt16] = [UInt16(x.count)]
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let firstInputBuffer = device.makeBuffer(bytes: x, length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let secondInputBuffer = device.makeBuffer(bytes: y, length: y.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let dimBuffer = device.makeBuffer(bytes: dim, length: MemoryLayout<UInt16>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(firstInputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(secondInputBuffer, offset: 0, at: 1)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 2)
    commandEncoder.setBuffer(dimBuffer, offset: 0, at: 3)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(x.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: output.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: output.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Add a scalar value to a vector.
   - Parameter x: The vector.
   - Parameter c: The scalar.
   - Returns: The result of adding scalar c elementwise to vector x.
   */
  func scalAdd(_ x: [Float], c: Float) -> [Float] {
    let function = library.makeFunction(name: "scalar_add")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: x.count)
    let scalar: [Float] = [c]
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let firstInputBuffer = device.makeBuffer(bytes: x, length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let secondInputBuffer = device.makeBuffer(bytes: scalar, length: MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(firstInputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(secondInputBuffer, offset: 0, at: 1)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 2)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(x.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: output.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: output.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Subtract two vectors.
   - Parameter x: First vector.
   - Parameter y: Second vector.
   - Returns: The result of subtracting vector y from vector x.
   */
  func sub(_ x: [Float], y: [Float]) -> [Float] {
    let function = library.makeFunction(name: "subtract")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: x.count)
    let dim: [UInt16] = [UInt16(x.count)]
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let firstInputBuffer = device.makeBuffer(bytes: x, length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let secondInputBuffer = device.makeBuffer(bytes: y, length: y.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let dimBuffer = device.makeBuffer(bytes: dim, length: MemoryLayout<UInt16>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(firstInputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(secondInputBuffer, offset: 0, at: 1)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 2)
    commandEncoder.setBuffer(dimBuffer, offset: 0, at: 3)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(x.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: output.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: output.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Subtract a scalar value elementwise from a vector.
   - Parameter x: The vector.
   - Parameter c: The scalar.
   - Returns: The result of subtracting scalar c from vector x.
   */
  func scalSub(_ x: [Float], c: Float) -> [Float] {
    let function = library.makeFunction(name: "scalar_subtract")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: x.count)
    let scalar: [Float] = [c]
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let firstInputBuffer = device.makeBuffer(bytes: x, length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let secondInputBuffer = device.makeBuffer(bytes: scalar, length: MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(firstInputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(secondInputBuffer, offset: 0, at: 1)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 2)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(x.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: output.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: output.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Multiply two vectors
   - Parameter x: First vector.
   - Parameter y: Second vector.
   - Returns: The result of multiplying vectors x and y.
   */
  func mul(_ x: [Float], y: [Float]) -> [Float] {
    let function = library.makeFunction(name: "multiply")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: x.count)
    let dim: [UInt16] = [UInt16(x.count)]
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let firstInputBuffer = device.makeBuffer(bytes: x, length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let secondInputBuffer = device.makeBuffer(bytes: y, length: y.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let dimBuffer = device.makeBuffer(bytes: dim, length: MemoryLayout<UInt16>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(firstInputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(secondInputBuffer, offset: 0, at: 1)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 2)
    commandEncoder.setBuffer(dimBuffer, offset: 0, at: 3)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(x.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: output.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: output.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Multiply a scalar value elementwise to a vector.
   - Parameter x: The vector.
   - Parameter c: The scalar.
   - Returns: The result of multiplying a scalar c elementwise by vector x.
   */
  func scalMul(_ x: [Float], c: Float) -> [Float] {
    let function = library.makeFunction(name: "scalar_multiply")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: x.count)
    let scalar: [Float] = [c]
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let firstInputBuffer = device.makeBuffer(bytes: x, length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let secondInputBuffer = device.makeBuffer(bytes: scalar, length: MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(firstInputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(secondInputBuffer, offset: 0, at: 1)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 2)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(x.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: output.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: output.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Divide two vectors
   - Parameter x: First vector.
   - Parameter y: Second vector.
   - Returns: The result of dividing vectors x by vector y.
   */
  func div(_ x: [Float], y: [Float]) -> [Float] {
    let function = library.makeFunction(name: "divide")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: x.count)
    let dim: [UInt16] = [UInt16(x.count)]
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let firstInputBuffer = device.makeBuffer(bytes: x, length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let secondInputBuffer = device.makeBuffer(bytes: y, length: y.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let dimBuffer = device.makeBuffer(bytes: dim, length: MemoryLayout<UInt16>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(firstInputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(secondInputBuffer, offset: 0, at: 1)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 2)
    commandEncoder.setBuffer(dimBuffer, offset: 0, at: 3)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(x.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: output.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: output.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Divide a vector elementwise by a scalar value.
   - Parameter x: The vector.
   - Parameter c: The scalar.
   - Returns: The result of dividing vector x elementwise by scalar c.
   */
  func scalDiv(_ x: [Float], c: Float) -> [Float] {
    let function = library.makeFunction(name: "scalar_divide")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    var output = [Float](repeating: 0.0, count: x.count)
    let scalar: [Float] = [c]
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    
    let firstInputBuffer = device.makeBuffer(bytes: x, length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let secondInputBuffer = device.makeBuffer(bytes: scalar, length: MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    let outputBuffer = device.makeBuffer(length: x.count * MemoryLayout<Float>.size, options:
      MTLResourceOptions())
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(firstInputBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(secondInputBuffer, offset: 0, at: 1)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 2)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(x.count))
    threadGroups.width = pow
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: output.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: output.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Multiply a matrix by a vector
   - Parameter matrix: The matrix.
   - Parameter m: Number of rows in matrix.
   - Parameter n: Number of columns in matrix.
   - Parameter vector: The vector.
   - Returns: The result of dividing vectors x by vector y.
   */
  func mvMul(_ matrix: [Float], m: Int, n: Int, vector: [Float]) -> [Float] {
    let function = library.makeFunction(name: "matrixvector_multiply")
    var threadGroupSize: MTLSize
    var threadGroups: MTLSize
    let dims: [UInt32] = [UInt32(m), UInt32(n)]
    var output = [Float](repeating: 0.0, count: vector.count)
    commandBuffer = commandQueue.makeCommandBuffer()
    
    do {
      pipelineState = try device.makeComputePipelineState(function: function!)
    } catch {
      print("Caught error when trying to create computePipelineState!")
    }
    let matrixBuffer = device.makeBuffer(bytes: matrix, length: matrix.count * MemoryLayout<Float>.size,
                                         options: MTLResourceOptions.storageModeShared)
    //MTLResourceOptions.storageModeManaged)
    let vectorBuffer = device.makeBuffer(bytes: vector, length: vector.count * MemoryLayout<Float>.size,
                                         options: MTLResourceOptions.storageModeShared)
    let dimsBuffer = device.makeBuffer(bytes: dims, length: dims.count * MemoryLayout<UInt32>.size,
                                       options: MTLResourceOptions.storageModeShared)
    let outputBuffer = device.makeBuffer(length: vector.count * MemoryLayout<Float>.size,
                                         options:MTLResourceOptions.storageModeShared)
    
    threadGroupSize = MTLSizeMake(128, 1, 1)
    threadGroups = MTLSizeMake(0, 1, 1)
    
    let pow = Int(nearestPower2(m))
    threadGroups.width = pow
    
    let commandEncoder = commandBuffer.makeComputeCommandEncoder()
    commandEncoder.setBuffer(matrixBuffer, offset: 0, at: 0)
    commandEncoder.setBuffer(vectorBuffer, offset: 0, at: 1)
    commandEncoder.setBuffer(dimsBuffer, offset: 0, at: 2)
    commandEncoder.setBuffer(outputBuffer, offset: 0, at: 3)
    commandEncoder.setThreadgroupMemoryLength(vector.count * 16, at: 4)
    commandEncoder.setComputePipelineState(pipelineState!)
    
    commandEncoder.dispatchThreadgroups(threadGroups, threadsPerThreadgroup: threadGroupSize)
    commandEncoder.endEncoding()
    
    commandBuffer.commit()
    commandBuffer.waitUntilCompleted()
    
    let binded = UnsafeMutableRawPointer(outputBuffer.contents()).bindMemory(to: UInt8.self, capacity: 1)
    let data = Data(bytesNoCopy: binded, count: vector.count * MemoryLayout<Float>.size,
                    deallocator: .none)
    
    (data as NSData).getBytes(&output, length: vector.count * MemoryLayout<Float>.size)
    
    return output
  }
  
  /** Find the nearest power of 2 for a number
   - Parameter num: the number to find the nearest power 2 of.
   - Returns: The nearest power 2 of num (30 -> 32, 200 -> 256).
   */
  fileprivate func nearestPower2(_ num: Int) -> Int {
    var n: Int = num > 0 ? num - 1 : 0;
    
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n += 1
    
    return n
  }
}
