// RUN: %target-swift-frontend -O -disable-sil-perf-optzns -parse-as-library -module-name LoopInline -emit-sil %s -o %t.sil
// RUN: %target-sil-opt -O -enable-sil-verify-all -assert-conf-id=1 -module-name LoopInline %t.sil -o - | %FileCheck %s

import _Differentiation

@differentiable(reverse, wrt: x)
func scaleBy(_ x: Float, _ coefficient: () -> Float) -> Float { coefficient() * x }

// The condition adds a callback to the loop header, so its record type
// round-trips through the SIL parser.
@differentiable(reverse)
@inline(never)
func doubleAndRead(_ x: inout Float) -> Float {
  x += x
  return x
}

// Mid-level inlining exposes the helper's two captures to the next ADCS pass.
// CHECK-LABEL: {{^}}// reverse-mode derivative of branch
// CHECK:       [[COEFF:%[0-9]+]] = apply {{.*}} : $@noescape @callee_guaranteed () -> Float
// CHECK:       [[CAPTURES:%[0-9]+]] = tuple ({{%[0-9]+}}, [[COEFF]])
// CHECK:       [[PAYLOAD:%[0-9]+]] = tuple $(predecessor: {{[^,]+}}, (Float, Float)) ({{%[0-9]+}}, [[CAPTURES]])
// CHECK:       enum {{.*}}!enumelt, [[PAYLOAD]]
@differentiable(reverse, wrt: x)
public func branch(_ x: Float, _ limit: Float, _ flag: Bool, _ coefficient: () -> Float) -> Float {
  var y = x
  while doubleAndRead(&y) < limit { y *= x }
  let z = y * x
  let w = flag ? scaleBy(z, coefficient) : z + z
  return w * x
}
