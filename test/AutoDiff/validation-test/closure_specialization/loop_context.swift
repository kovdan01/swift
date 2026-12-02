// REQUIRES: executable_test || nonexecutable_test
// RUN: %if executable_test %{ %target-run-simple-swift(-parse-as-library -Xfrontend -sil-verify-all) %}
// RUN: %if executable_test %{ %target-run-simple-swift(-O -parse-as-library -Xfrontend -sil-verify-all) %}
// RUN: %target-swift-frontend -emit-sil -O -sil-verify-all -parse-as-library -module-name LoopCases %s -o %t.sil
// RUN: %FileCheck %s < %t.sil

import _Differentiation

// CHECK-LABEL: sil @$s9LoopCases12loopBranchesyS2f_SiS2btFTJrSUUUpSr :
// CHECK:       metatype $@thick (predecessor: [[EXIT:_AD__[^ ,]*_spec_[^ ,)]+]]).Type
// CHECK:       enum $_AD__{{[^ ,]+}}_bb3__Pred__src_0_wrt_0,
// CHECK:       metatype $@thick (predecessor: {{_AD__[^,]+}}, (Float) -> (Float, Float)).Type
// CHECK:       function_ref specialized pullback of loopBranches
// CHECK-LABEL: // specialized pullback of loopBranches
// CHECK:       pointer_to_address {{.*}} to [strict] $*(predecessor: [[EXIT]])
// CHECK:       switch_enum {{.*}}case #[[EXIT]].

@differentiable(reverse, wrt: x)
@inline(never)
public func loopBranches(_ x: Float, _ count: Int, _ before: Bool, _ after: Bool) -> Float {
  var y = before ? x * x : x + x
  var i = 0
  while i < count {
    if i & 1 == 0 { y = y * x }
    else { y = y + x }
    i += 1
  }
  return after ? y * y : y + y
}

@differentiable(reverse)
@inline(never)
func doubleAndRead(_ x: inout Float) -> Float {
  x += x
  return x
}

// CHECK-LABEL: sil @$s9LoopCases11rootSiblingyS2f_SfSbtFTJrSUUpSr :
// CHECK:       metatype $@thick (predecessor: [[EXIT2:_AD__[^ ,]*_spec_[^ ,)]+]], (Float) -> (Float, Float)).Type
// CHECK:       function_ref specialized pullback of rootSibling
// CHECK-LABEL: // specialized pullback of rootSibling
// CHECK:       pointer_to_address {{.*}} to [strict] $*(predecessor: [[EXIT2]], @callee_guaranteed (Float) -> (Float, Float))

@differentiable(reverse, wrt: x)
public func rootSibling(_ x: Float, _ limit: Float, _ flag: Bool) -> Float {
  var y = x
  while doubleAndRead(&y) < limit {
    y = y * x
  }
  let z = y * x
  let w = flag ? z * z : z + z
  return w * x
}

// CHECK-LABEL: sil @$s9LoopCases14nestedBranchesyS2f_S2iS2btFTJrSUUUUpSr :
// CHECK:       metatype $@thick (predecessor: {{_AD__[^ ,]*_spec_[^ ,)]+}}).Type
// CHECK:       builtin "autoDiffAllocateSubcontextWithType"
// CHECK:       function_ref specialized pullback of nestedBranches

@differentiable(reverse, wrt: x)
@inline(never)
public func nestedBranches(_ x: Float, _ outer: Int, _ inner: Int, _ before: Bool, _ after: Bool) -> Float {
  var y = before ? x * x : x + x
  for i in 0..<outer {
    if i & 1 == 0 { y += 0.125 }
    for j in 0..<inner {
      if (i + j) & 1 == 0 { y *= 1.03125 }
      else { y += 0.125 }
    }
  }
  return after ? y * y : y + y
}

// For each loop the first header holds the preceding branch BTE, and subsequent
// headers hold a raw pointer back to the body. The body's callback stays indirect.
// CHECK-LABEL: // reverse-mode derivative of sequential
// CHECK:       metatype $@thick (predecessor: [[EXIT3:_AD__[^ ,]*_spec_[^ ,)]+]]).Type
// CHECK:       metatype $@thick (predecessor: [[HEADER1:_AD__[^ ,]*_bb4__[^ ,]*_spec_[^ ,)]+]]).Type
// CHECK:       metatype $@thick (predecessor: [[HEADER2:_AD__[^ ,]*_bb10__[^ ,]*_spec_[^ ,)]+]]).Type
// CHECK-LABEL: // specialized pullback of sequential
// CHECK:       pointer_to_address {{.*}} to [strict] $*(predecessor: [[EXIT3]])
// CHECK:       switch_enum {{.*}}case #[[HEADER2]].
// CHECK:       switch_enum {{.*}}case #[[HEADER1]].
@differentiable(reverse, wrt: x)
@inline(never)
public func sequential(_ x: Float, _ n: Int, _ m: Int, _ a: Bool, _ b: Bool, _ c: Bool) -> Float {
  var y = a ? x * x : x + x
  for _ in 0..<n { y *= x }
  y = b ? y * y : y + y
  for _ in 0..<m { y *= x }
  return c ? y * y : y + y
}

func checkSequential(_ x: Float) {
  for (n, m) in [(0, 0), (0, 2), (3, 0), (1, 2)] {
    for flags in 0..<8 {
      let a = flags & 1 != 0, b = flags & 2 != 0, c = flags & 4 != 0
      var y = a ? x * x : x + x
      var dy = a ? 2 * x : 2
      for _ in 0..<n { dy = dy * x + y; y *= x }
      dy *= b ? 2 * y : 2
      y = b ? y * y : y + y
      for _ in 0..<m { dy = dy * x + y; y *= x }
      let result = valueWithPullback(at: x) { sequential($0, n, m, a, b, c) }
      let slope = dy * (c ? 2 * y : 2)
      precondition(result.value == (c ? y * y : y + y))
      precondition(result.pullback(1) == slope && result.pullback(-2) == -2 * slope)
    }
  }
}

public protocol Factor: AnyObject {
  var factor: Float { get }
}

@differentiable(reverse, wrt: x)
func scaled<T: Factor>(_ x: Float, by f: T) -> Float { x * f.factor }

@derivative(of: scaled, wrt: x)
@inline(__always)
func vjpScaled<T: Factor>(_ x: Float, by f: T) -> (value: Float, pullback: (Float) -> Float) {
  (x * f.factor, { $0 * f.factor })
}

// The root BTE of the generic definition stores the captured T in the scale
// branch and two Floats in the square branch.
// CHECK-LABEL: // reverse-mode derivative of genericLoop
// CHECK:       sil [[GVJP:@[^ ]+]] : $@convention(thin) <[[TYPE:[^ >]+]] where [[TYPE]] : Factor>
// CHECK:       metatype $@thick (predecessor: [[GEN:_AD__[^ ,<]*_spec_[^ ,<]+]]<[[TYPE]]>).Type
// CHECK-DAG:   tuple $(predecessor: {{[^,]+}}, (_: [[TYPE]]))
// CHECK-DAG:   tuple $(predecessor: {{[^,]+}}, (Float, Float))
// CHECK:       pointer_to_address {{.*}} to [strict] $*(predecessor: [[GEN]]<[[TYPE]]>)
// CHECK:       function_ref specialized pullback of genericLoop
// CHECK:       partial_apply {{.*}}<[[TYPE]]>
// CHECK:       pointer_to_address {{.*}} to [strict] $*(predecessor: [[GEN]]<[[TYPE]]>)
// CHECK:       switch_enum {{.*}}case #[[GEN]].

@differentiable(reverse, wrt: x)
@inline(never)
public func genericLoop<T: Factor>(_ x: Float, _ count: Int, _ square: Bool, _ f: T) -> Float {
  var y = x
  for _ in 0..<count { y += x }
  return square ? y * y : scaled(y, by: f)
}

final class Triple: Factor { let factor: Float = 3 }

@inline(never)
func checkGenericLoop(_ f: any Factor) {
  // The existential call executes the generic VJP for both branches.
  // CHECK:     [[CALLEE:%[0-9]+]] = function_ref [[GVJP]]
  // CHECK:     apply [[CALLEE]]<@opened(
  for square in [false, true] {
    let result = valueWithPullback(at: Float(2)) { genericLoop($0, 2, square, f) }
    let slope: Float = square ? 36 : 3 * f.factor
    precondition(result.value == (square ? 36 : 6 * f.factor))
    precondition(result.pullback(1) == slope && result.pullback(-2) == -2 * slope)
  }
}

@main
struct Check {
  static func main() {
    let x: Float = 2
    checkSequential(x)
    checkGenericLoop(Triple())
    for flag in [false, true] {
      for count in [0, 1, 3] {
        for after in [false, true] {
          var y = flag ? x * x : x + x
          var dy: Float = flag ? 2 * x : 2
          for i in 0..<count {
            if i & 1 == 0 { dy = dy * x + y; y *= x }
            else { dy += 1; y += x }
          }
          let result = valueWithPullback(at: x) { loopBranches($0, count, flag, after) }
          let derivative = after ? 2 * y * dy : 2 * dy
          precondition(result.value == (after ? y * y : y + y))
          for seed: Float in [1, 0, -2] {
            precondition(result.pullback(seed) == seed * derivative)
          }
        }
      }

      // Both entry branches yield 4 at x = 2, with slopes 4 and 2 respectively.
      let scale: Float = 1.03125
      for (outer, inner, y, factor): (Int, Int, Float, Float) in [
        (0, 2, 4, 1), (2, 0, 4.125, 1),
        (2, 2, (4.125 * scale + 0.25) * scale, scale * scale),
      ] {
        let dy = (flag ? 2 * x : 2) * factor
        let result = valueWithPullback(at: x) { nestedBranches($0, outer, inner, flag, flag) }
        let derivative = flag ? 2 * y * dy : 2 * dy
        precondition(result.value == (flag ? y * y : y + y))
        precondition(result.pullback(1) == derivative)
        precondition(result.pullback(-2) == -2 * derivative)
      }

      // Zero and two loop-body executions. The condition mutates y even on exit.
      for (limit, y, dy): (Float, Float, Float) in [(0, 4, 2), (32, 64, 96)] {
        let z = y * x
        let dz = dy * x + y
        let w = flag ? z * z : z + z
        let dw = flag ? 2 * z * dz : 2 * dz
        let result = valueWithPullback(at: x) { rootSibling($0, limit, flag) }
        precondition(result.value == w * x)
        precondition(result.pullback(1) == dw * x + w)
        precondition(result.pullback(-2) == -2 * (dw * x + w))
      }
    }
  }
}
