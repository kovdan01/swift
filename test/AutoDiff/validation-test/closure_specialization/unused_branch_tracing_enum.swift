// REQUIRES: executable_test
// RUN: %target-run-simple-swift(-Xfrontend -sil-verify-all)
// RUN: %target-run-simple-swift(-O -Xfrontend -sil-verify-all)
// RUN: %target-swift-frontend -emit-sil -O -sil-verify-all -module-name src %s | %FileCheck %s

import _Differentiation
import StdlibUnittest

var tests = TestSuite("UnusedBranchTracingEnum")

// MARK: - Trivial branch tracing enum elimination

// CHECK:           // reverse-mode derivative of tupleBranch(_:_:)
// CHECK-LABEL:     {{^}}sil @$s3src11tupleBranchySf_SftSf_SftFTJrSSpSSr :
// CHECK:             // function_ref specialized pullback of tupleBranch(_:_:)
// CHECK-NEXT:        %[[#PULLBACK:]] = function_ref @$s3src11tupleBranchySf_SftSf_SftFTJpSSpSSr00188_42$s3src11tupleBranchySf_SftSf_SftFTJrSSpSSr$s3src031_AD__$s3src11tupleBranchySf_Sfte1_f13F_bb7__Pred__A68_0_1_wrt_0_1_spec_bb5_1_2_3_bb2_1_2_906385a2f07bc77ab22f1a38e371b56aOD_DuDJAfgHfcfTf1nnb_nTf4nnd_n : $@convention(thin) (Float, Float) -> (Float, Float)
// CHECK-NEXT:        %[[#CLOSURE:]] = thin_to_thick_function %[[#PULLBACK]]
// CHECK-NEXT:        %[[#RESULT:]] = tuple (%[[#]], %[[#]], %[[#CLOSURE]])
// CHECK-NEXT:        return %[[#RESULT]]

// CHECK:           // specialized pullback of tupleBranch(_:_:)
// CHECK-LABEL:     {{^}}sil private [signature_optimized_thunk] [heuristic_always_inline] @$s3src11tupleBranchySf_SftSf_SftFTJpSSpSSr00188_42$s3src11tupleBranchySf_SftSf_SftFTJrSSpSSr$s3src031_AD__$s3src11tupleBranchySf_Sfte1_f13F_bb7__Pred__A68_0_1_wrt_0_1_spec_bb5_1_2_3_bb2_1_2_906385a2f07bc77ab22f1a38e371b56aOD_DuDJAfgHfcfTf1nnb_nTf4nnd_n : $@convention(thin) (Float, Float) -> (Float, Float) {
// CHECK-NOT:         release_value
// CHECK:           } // end sil function

// This tuple-result pullback only destroys its branch tracing enum. Replacing
// the stored closures with Float captures makes the enum trivial.
@differentiable(reverse)
public func tupleBranch(_ x: Float, _ y: Float) -> (Float, Float) {
  if x < 0 {
    if y > 0 { return (3 * y * y, 1) }
    return (0, 1)
  }
  if y > 0 { return (4 * y * y * y, 6) }
  return (0, 6)
}

@differentiable(reverse)
public func secondComponent(_ x: Float, _ y: Float) -> Float {
  tupleBranch(x, y).1
}

tests.test("TrivialBranchTracingEnum") {
  for (x, y, first, second): (Float, Float, Float, Float) in [
    (-1, 2, 12, 1), (-1, 0, 0, 1), (1, 2, 32, 6), (1, 0, 0, 6)
  ] {
    let result = tupleBranch(x, y)
    precondition(result.0 == first)
    precondition(result.1 == second)
    let (value, pullback) = valueWithPullback(at: x, y, of: secondComponent)
    let (dx, dy) = pullback(1)
    precondition(value == second)
    precondition(dx == 0 && dy == 0)
  }
}

runAllTests()
