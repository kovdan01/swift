// Specialize branch tracing enums from another module. Both client primary files
// specialize importedBranch<Int>, so their synthesized enum metadata must link.

// Keep the SIL checks available in compile-only and interpreter test runs.
// REQUIRES: executable_test || nonexecutable_test
// RUN: %empty-directory(%t.lib)
// RUN: %target-swift-frontend -O -c -parse-as-library -module-name EnumLibrary -emit-module-path %t.lib/EnumLibrary.swiftmodule %S/../../Inputs/closure_specialization/enum_library.swift -o %t.lib/EnumLibrary.o
// RUN: %target-swift-emit-sil -O -sil-verify-all -module-name src -I %t.lib %S/Inputs/imported_branch_tracing_enum/main.swift -primary-file %s | %FileCheck %s
// RUN: %if executable_test && !interpret %{ %target-run-simple-swift(-O -Xfrontend -sil-verify-all -I %t.lib %S/Inputs/imported_branch_tracing_enum/main.swift %t.lib/EnumLibrary.o) %}

// Specialized branch-tracing enum for importedBranch<Int>.
// CHECK-LABEL:     {{^}}enum _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_55e3de2454f0cbd7a5ac1ccd58313208 {
// CHECK-NEXT:        case bb2((predecessor: _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb2__Pred__src_0_wrt_0_l<Int>, ()))
// CHECK:             case bb1((predecessor: _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb1__Pred__src_0_wrt_0_l<Int>, (Float, Float)))
// CHECK-LABEL:     {{^}}}

// Specialized branch-tracing enum for importedBranch<Double>.
// CHECK-LABEL:     {{^}}enum _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_b77153be70425e19e3f54d72f2de32bb {
// CHECK-NEXT:        case bb2((predecessor: _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb2__Pred__src_0_wrt_0_l<Double>, ()))
// CHECK:             case bb1((predecessor: _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb1__Pred__src_0_wrt_0_l<Double>, (Float, Float)))
// CHECK-LABEL:     {{^}}}

// CHECK:           {{^}}// reverse-mode derivative of clientInt(_:_:)
// CHECK-LABEL:     {{^}}sil @$s3src9clientIntyS2f_SbtFTJrSUpSr :
// CHECK:             = tuple $(predecessor: _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb1__Pred__src_0_wrt_0_l<Int>, (Float, Float))
// CHECK:           bb[[#]](%[[#VALUE:]] : $Float, %[[#BTE:]] : $_AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_55e3de2454f0cbd7a5ac1ccd58313208):
// CHECK:             // function_ref specialized pullback of clientInt(_:_:)
// CHECK-NEXT:        %[[#PULLBACK:]] = function_ref @$s3src9clientIntyS2f_SbtFTJpSUpSr066$s11EnumLibrary14importedBranchyS2f_xSbtlFlTJpSUUpSrSi_Tg500205_58defgh2_xij3TJrlmn18_Tg5$s3src059_AD__defgh2_xI97F_bb3__Pred__A60_0_wrt_0_l_spec_bb2_1_bb1_1_55e3de2454f0cbd7a5ac1ccd58313208OD_FIJFIfwngtfTf1nb_nAA01_r2__defgh2_xi2F_s2__t2__a3_0_v5_0_l_w1_x3_1_y5_1_55Z0OTf1nE_n :
// CHECK-NEXT:        %[[#BOUND:]] = partial_apply [callee_guaranteed] %[[#PULLBACK]](%[[#BTE]]) : $@convention(thin) (Float, _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_55e3de2454f0cbd7a5ac1ccd58313208) -> Float
// CHECK-NEXT:        %[[#RESULT:]] = tuple (%[[#VALUE]], %[[#BOUND]])
// CHECK-NEXT:        return %[[#RESULT]]

// CHECK:           {{^}}// specialized pullback of clientInt(_:_:)
// CHECK-LABEL:     {{^}}sil private @$s3src9clientIntyS2f_SbtFTJpSUpSr066$s11EnumLibrary14importedBranchyS2f_xSbtlFlTJpSUUpSrSi_Tg500205_58defgh2_xij3TJrlmn18_Tg5$s3src059_AD__defgh2_xI97F_bb3__Pred__A60_0_wrt_0_l_spec_bb2_1_bb1_1_55e3de2454f0cbd7a5ac1ccd58313208OD_FIJFIfwngtfTf1nb_nAA01_r2__defgh2_xi2F_s2__t2__a3_0_v5_0_l_w1_x3_1_y5_1_55Z0OTf1nE_n :
// CHECK:           bb0(%0 : $Float, %1 : $_AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_55e3de2454f0cbd7a5ac1ccd58313208):
// CHECK-NOT:         = apply {{.*}} : $@callee_guaranteed
// CHECK:             switch_enum %1, case #_AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_55e3de2454f0cbd7a5ac1ccd58313208.bb2!enumelt: bb[[#]], case #_AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_55e3de2454f0cbd7a5ac1ccd58313208.bb1!enumelt: bb[[#]]
// CHECK-NOT:         = apply {{.*}} : $@callee_guaranteed
// CHECK:           bb[[#]](%[[#]] : $(predecessor: _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb1__Pred__src_0_wrt_0_l<Int>, (Float, Float))):
// CHECK-NOT:         = apply {{.*}} : $@callee_guaranteed
// CHECK:           } // end sil function

// CHECK:           {{^}}// reverse-mode derivative of clientDouble(_:_:)
// CHECK-LABEL:     {{^}}sil @$s3src12clientDoubleyS2f_SbtFTJrSUpSr :
// CHECK:             = tuple $(predecessor: _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb1__Pred__src_0_wrt_0_l<Double>, (Float, Float))
// CHECK:           bb[[#]](%[[#VALUE:]] : $Float, %[[#BTE:]] : $_AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_b77153be70425e19e3f54d72f2de32bb):
// CHECK:             // function_ref specialized pullback of clientDouble(_:_:)
// CHECK-NEXT:        %[[#PULLBACK:]] = function_ref @$s3src12clientDoubleyS2f_SbtFTJpSUpSr066$s11EnumLibrary14importedBranchyS2f_xSbtlFlTJpSUUpSrSd_Tg500205_58defgh2_xij3TJrlmn18_Tg5$s3src059_AD__defgh2_xI97F_bb3__Pred__A60_0_wrt_0_l_spec_bb2_1_bb1_1_b77153be70425e19e3f54d72f2de32bbOD_FIJFIfwngtfTf1nb_nAA01_r2__defgh2_xi2F_s2__t2__a3_0_v5_0_l_w1_x3_1_y3_1_Z0OTf1nE_n :
// CHECK-NEXT:        %[[#BOUND:]] = partial_apply [callee_guaranteed] %[[#PULLBACK]](%[[#BTE]]) : $@convention(thin) (Float, _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_b77153be70425e19e3f54d72f2de32bb) -> Float
// CHECK-NEXT:        %[[#RESULT:]] = tuple (%[[#VALUE]], %[[#BOUND]])
// CHECK-NEXT:        return %[[#RESULT]]

// CHECK:           {{^}}// specialized pullback of clientDouble(_:_:)
// CHECK-LABEL:     {{^}}sil private @$s3src12clientDoubleyS2f_SbtFTJpSUpSr066$s11EnumLibrary14importedBranchyS2f_xSbtlFlTJpSUUpSrSd_Tg500205_58defgh2_xij3TJrlmn18_Tg5$s3src059_AD__defgh2_xI97F_bb3__Pred__A60_0_wrt_0_l_spec_bb2_1_bb1_1_b77153be70425e19e3f54d72f2de32bbOD_FIJFIfwngtfTf1nb_nAA01_r2__defgh2_xi2F_s2__t2__a3_0_v5_0_l_w1_x3_1_y3_1_Z0OTf1nE_n :
// CHECK:           bb0(%0 : $Float, %1 : $_AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_b77153be70425e19e3f54d72f2de32bb):
// CHECK-NOT:         = apply {{.*}} : $@callee_guaranteed
// CHECK:             switch_enum %1, case #_AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_b77153be70425e19e3f54d72f2de32bb.bb2!enumelt: bb[[#]], case #_AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb3__Pred__src_0_wrt_0_l_spec_bb2_1_bb1_1_b77153be70425e19e3f54d72f2de32bb.bb1!enumelt: bb[[#]]
// CHECK-NOT:         = apply {{.*}} : $@callee_guaranteed
// CHECK:           bb[[#]](%[[#]] : $(predecessor: _AD__$s11EnumLibrary14importedBranchyS2f_xSbtlF_bb1__Pred__src_0_wrt_0_l<Double>, (Float, Float))):
// CHECK-NOT:         = apply {{.*}} : $@callee_guaranteed
// CHECK:           } // end sil function

import _Differentiation
import EnumLibrary

@differentiable(reverse, wrt: x)
public func clientInt(_ x: Float, _ flag: Bool) -> Float {
  importedBranch(x, Int(1), flag)
}

@differentiable(reverse, wrt: x)
public func clientDouble(_ x: Float, _ flag: Bool) -> Float {
  importedBranch(x, Double(1), flag)
}
