//===--- AutoDiffBTEContext.swift -----------------------------------------===//
//
// This source file is part of the Swift.org open source project
//
// Copyright (c) 2026 Apple Inc. and the Swift project authors
// Licensed under Apache License v2.0 with Runtime Library Exception
//
// See https://swift.org/LICENSE.txt for license information
// See https://swift.org/CONTRIBUTORS.txt for the list of Swift project authors
//
//===----------------------------------------------------------------------===//

import AST
import SIL

/// A VJP with loops captures the context owner and stores the exit block's
/// pullback tuple in its top-level slot. Its first field is the predecessor BTE.
struct BTEContextRoot {
  private let owner: BuiltinInst
  private let store: StoreInst
  let storedTuple: TupleInst
  let loadedBTE: Value
  let captureIndex: Int
  private let formalType: CanonicalType

  var bteType: Type { storedTuple.type.tupleElements[0] }

  init?(in vjp: Function, capture: PartialApplyInst, pullback: Function) {
    // The allocator and the cloned pullback must interpret the slot in the
    // same generic environment, with the same types and conformances.
    guard capture.substitutionMap == vjp.forwardingSubstitutionMap,
          capture.substitutionMap == pullback.forwardingSubstitutionMap,
          let argument = capture.argumentOperands.singleElement,
          let captureIndex = capture.calleeArgumentIndex(of: argument),
          let owner = argument.value as? BuiltinInst, owner.id == .AutoDiffCreateLinearMapContextWithType,
          let metadata = owner.operands[0].value as? MetatypeInst else { return nil }

    // Account for every alias of the owner. Subcontext allocations use separate
    // storage; only the top-level projection may access the slot being retyped.
    var writePointer: BuiltinInst?
    for use in owner.uses where use != argument {
      guard let builtin = use.instruction as? BuiltinInst, use.index == 0 else { return nil }
      switch builtin.id {
      case .AutoDiffAllocateSubcontextWithType:
        continue
      case .AutoDiffProjectTopLevelSubcontext where writePointer == nil:
        writePointer = builtin
      default:
        return nil
      }
    }
    guard let writeAddress = writePointer?.uses.singleUse?.instruction as? PointerToAddressInst,
          writeAddress.alignment == nil,
          let store = writeAddress.uses.singleUse?.instruction as? StoreInst,
          store.destination == writeAddress, store.storeOwnership == .initialize,
          store.parentBlock == capture.parentBlock, store.strictlyDominatesInBlock(capture),
          let tuple = store.source as? TupleInst, tuple.uses.isSingleUse,
          let predecessor = tuple.operands.first,
          predecessor.value.type.isBranchTracingEnum(in: vjp),
          tuple.operands.dropFirst().allSatisfy({ !$0.value.type.isBranchTracingEnum(in: vjp) })
    else { return nil }
    let formalType = metadata.type.canonicalType.instanceTypeOfMetatype
    guard formalType.isTuple, !formalType.hasLocalArchetype, formalType.loweredType(in: vjp) == tuple.type else { return nil }

    let parameter = pullback.entryBlock.arguments[captureIndex]
    guard let readPointer = parameter.uses.singleUse?.instruction as? BuiltinInst,
          readPointer.id == .AutoDiffProjectTopLevelSubcontext,
          let readAddress = readPointer.uses.singleUse?.instruction as? PointerToAddressInst,
          readAddress.alignment == nil, readAddress.type == writeAddress.type,
          formalType.loweredType(in: pullback) == readAddress.type.objectType,
          let load = readAddress.uses.singleUse?.instruction as? LoadInst, load.loadOwnership == .copy,
          let destructure = load.uses.singleUse?.instruction as? DestructureTupleInst,
          destructure.parentBlock == pullback.entryBlock, let loadedBTE = destructure.results.first else { return nil }
    self.owner = owner
    self.store = store
    self.storedTuple = tuple
    self.loadedBTE = loadedBTE
    self.captureIndex = captureIndex
    self.formalType = formalType
  }

  private func tupleType(with newBTE: Type) -> CanonicalType {
    // The allocator needs the formal types of siblings, including Swift
    // function types whose SIL tuple fields have already been lowered.
    formalType.rawType.replacingTupleElementType(at: 0, with: newBTE.rawType).canonical
  }

  func rewriteStore(with newBTEType: Type, _ context: FunctionPassContext) {
    let type = tupleType(with: newBTEType)
    let oldMetadata = owner.operands[0].value as! MetatypeInst
    let metadata = Builder(before: owner, context).createMetatype(ofInstanceType: type, representation: .thick)
    owner.setOperand(at: 0, to: metadata, context)
    if oldMetadata.uses.isEmpty { context.erase(instruction: oldMetadata) }

    let newType = type.loweredType(in: owner.parentFunction)
    let address = store.destination as! PointerToAddressInst
    address.replace(with: Builder(before: address, context).createPointerToAddress(
      pointer: address.pointer, addressType: newType.addressType, isStrict: address.isStrict,
      isInvariant: address.isInvariant), context)
    storedTuple.replace(with: Builder(before: storedTuple, context).createTuple(
      type: newType, elements: Array(storedTuple.operands.values)), context)
    store.set(ownership: .init(for: newType, in: owner.parentFunction, initialize: true), context)
  }

  func rewriteLoad(with newBTEType: Type, using cloner: inout SIL.Cloner<FunctionPassContext>) -> Value {
    let context = cloner.context
    let function = cloner.targetFunction
    let newType = tupleType(with: remapType(type: newBTEType, function: function)).loweredType(in: function)
    let destructure = cloner.getClonedValue(of: loadedBTE).definingInstruction as! DestructureTupleInst
    let load = destructure.tuple as! LoadInst
    let address = load.address as! PointerToAddressInst
    address.replace(with: Builder(before: address, context).createPointerToAddress(
      pointer: address.pointer, addressType: newType.addressType, isStrict: address.isStrict,
      isInvariant: address.isInvariant), context)
    let newLoad = Builder(before: load, context).createLoad(
      fromAddress: load.address, ownership: newType.isTrivial(in: function) ? .trivial : .copy)
    load.replace(with: newLoad, context)
    let newDestructure = Builder(before: destructure, context).createDestructureTuple(tuple: newLoad)
    destructure.replace(with: newDestructure, context)
    return newDestructure.results[0]
  }
}
