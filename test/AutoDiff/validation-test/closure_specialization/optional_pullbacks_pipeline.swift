// RUN: %target-swift-frontend -O -sil-verify-all -emit-sil -module-name src %s -o - | %FileCheck %s

import _Differentiation

// MARK: - Eliminating a branch tracing enum the pullback only destroys

// CHECK:           {{^}}// specialized pullback of tupleBranch(_:_:)
// CHECK-LABEL:     {{^}}sil private [signature_optimized_thunk] [heuristic_always_inline] @$s3src11tupleBranchySf_SftSf_SftFTJpSSpSSr00188_42$s3src11tupleBranchySf_SftSf_SftFTJrSSpSSr$s3src031_AD__$s3src11tupleBranchySf_Sfte1_f13F_bb7__Pred__A68_0_1_wrt_0_1_spec_bb5_1_2_3_bb2_1_2_4a23946d921387d0bfd32026c4d9ca42OD_DuDJAfgHfcfTf1nnb_nTf4nnd_n : $@convention(thin) (Float, Float) -> (Float, Float) {
// CHECK-NOT:         destroy_value
// CHECK:             return
// CHECK-NEXT:      } // end sil function

// The second component's pullback only destroys its branch tracing enum.
// Replacing the saved functions with Float captures makes the enum trivial.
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

// This primal supplied the input for the isolated SIL test.
@differentiable(reverse, wrt: x)
public func multiplyOptional(_ x: Float, _ y: Float?) -> Float {
  if let y { return x * y }
  return x * x
}
