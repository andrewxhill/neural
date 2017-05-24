//
//  Utils.swift
//  neural
//
//  Created by Carson Farmer on 5/23/17.
//  Copyright © 2017 Set. All rights reserved.
//

import Upsurge

public func calculateIndex(columns: Int, y: Int, x: Int) -> Int {
  return y * columns + x
}

public func calculateCoordinates(_ index: Int, rows: Int, columns: Int) -> (Int, Int)! {
  for i in (0..<rows) {  // For each row
    // Check if the index parameter is in the row
    if (index < (columns * i) + columns && index >= columns * i) {
      return (i: i, j: index - columns * i)  // Return x, y
    }
  }
  return nil
}

public func kronecker(_ i: Int, _ j: Int) -> Double {
  return i == j ? 1.0 : 0.0
}

public func kronecker(rows: Int, columns: Int) -> ValueArray<Double> {
  let elements = ValueArray<Double>((0..<(rows*columns)).map{el in
    let coordinates = calculateCoordinates(el, rows: rows, columns: columns)
    return kronecker((coordinates?.0)!, (coordinates?.1)!)
  })
  return ValueArray<Double>(elements)
}
