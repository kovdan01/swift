// RUN: %target-swift-frontend -parse-as-library -O -module-name LoopRecords -emit-silgen %s -o %t.sil
// RUN: %target-sil-opt -module-name LoopRecords -assert-conf-id=1 -enable-sil-verify-all \
// RUN:   -mandatory-allocbox-to-stack -access-enforcement-selection -simplify-cfg -differentiation \
// RUN:   -simplification -differentiability-witness-devirtualizer -performance-linker -sil-combine \
// RUN:   -early-inline -dead-object-elimination -jumpthread-simplify-cfg -serialize-sil \
// RUN:   -autodiff-closure-specialization %t.sil -o - | %FileCheck %s

// Generate the loop records in sil-opt: their labeled one-element tuple types
// do not round-trip through the SIL parser in enum declarations and metatypes.
import _Differentiation

@differentiable(reverse)
@inline(__always)
func square(_ x: Float) -> Float { x * x }

@derivative(of: square)
@inline(__always)
func vjpSquare(_ x: Float) -> (value: Float, pullback: (Float) -> Float) {
  (x * x, { 2 * x * $0 })
}

@differentiable(reverse, wrt: x)
@inline(never)
public func sparse(_ x: Float, _ flag: Bool, _ n: Int, _ m: Int, _ k: Int) -> Float {
  var y = x
  for _ in 0..<n { y = square(y) }
  y = flag ? square(y) : y
  for _ in 0..<m { y = square(y) }
  for _ in 0..<k { y = square(y) }
  return y
}

// Only the middle loop carries a callback-bearing entry BTE.
// CHECK: enum [[ENTRY:_AD__[^ ]*_bb6__[^ ]*_spec_[^ ]+]] {
// CHECK:   case bb4((predecessor: {{[^,]+}}, (_: Float)))
// CHECK: enum [[HEADER:_AD__[^ ]*_bb7__[^ ]*_spec_[^ ]+]] {
// CHECK:   case bb8(Builtin.RawPointer)
// CHECK:   case bb6((predecessor: [[ENTRY]]))
// CHECK-LABEL: // reverse-mode derivative of sparse
// CHECK-COUNT-2: metatype $@thick (predecessor: [[HEADER]]).Type
// CHECK-LABEL: // specialized pullback of sparse
// CHECK:       switch_enum {{.*}}case #{{[^ ]+}}_bb10__Pred__src_0_wrt_0.
// CHECK:       pointer_to_address {{.*}} to [strict] $*(predecessor: [[HEADER]])
// CHECK:       switch_enum {{.*}}case #[[HEADER]].
// CHECK:       pointer_to_address {{.*}} to [strict] $*(predecessor: [[HEADER]])
// CHECK:       switch_enum {{.*}}case #[[ENTRY]].
// CHECK:       switch_enum {{.*}}case #{{[^ ]+}}_bb1__Pred__src_0_wrt_0.
