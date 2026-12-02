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

/// The formal tuple type controls allocation and destruction. Its lowered type
/// is used by the pointer conversion and the initializing store.
private struct BTERecordWrite {
  let allocation: BuiltinInst
  let tuple: TupleInst
  let formalType: CanonicalType
  private let metadataOperand: Operand
  let store: StoreInst

  init?(allocation: BuiltinInst, address: PointerToAddressInst) {
    let metadataOperand = allocation.operands[allocation.id == .AutoDiffCreateLinearMapContextWithType ? 0 : 1]
    guard address.alignment == nil, let metadata = metadataOperand.value as? MetatypeInst,
          let store = address.uses.singleUse?.instruction as? StoreInst, store.destination == address,
          let tuple = store.source as? TupleInst, tuple.uses.isSingleUse,
          store.storeOwnership == .init(for: tuple.type, in: store.parentFunction, initialize: true)
    else { return nil }
    let formalType = metadata.type.canonicalType.instanceTypeOfMetatype
    guard formalType.isTuple, !formalType.hasLocalArchetype,
          formalType.loweredType(in: store.parentFunction) == tuple.type,
          address.type.objectType == tuple.type,
          let first = tuple.operands.first, first.value.type.isBranchTracingEnum(in: store.parentFunction),
          tuple.operands.dropFirst().allSatisfy({ !$0.value.type.isBranchTracingEnum(in: store.parentFunction) })
    else { return nil }
    self.allocation = allocation
    self.metadataOperand = metadataOperand
    self.tuple = tuple
    self.formalType = formalType
    self.store = store
  }

  func type(replacingBTE newType: Type) -> CanonicalType {
    formalType.rawType.replacingTupleElementType(at: 0, with: newType.rawType).canonical
  }

  func rewrite(with newBTEType: Type, _ context: FunctionPassContext) {
    let type = type(replacingBTE: newBTEType)
    let oldMetadata = metadataOperand.value as! MetatypeInst
    let metadata = Builder(before: allocation, context).createMetatype(ofInstanceType: type, representation: .thick)
    allocation.setOperand(at: metadataOperand.index, to: metadata, context)
    if oldMetadata.uses.isEmpty { context.erase(instruction: oldMetadata) }

    let newType = type.loweredType(in: allocation.parentFunction)
    let address = store.destination as! PointerToAddressInst
    address.replace(with: Builder(before: address, context).createPointerToAddress(
      pointer: address.pointer, addressType: newType.addressType, isStrict: address.isStrict,
      isInvariant: address.isInvariant), context)
    tuple.replace(with: Builder(before: tuple, context).createTuple(
      type: newType, elements: Array(tuple.operands.values)), context)
    store.set(ownership: .init(for: newType, in: allocation.parentFunction, initialize: true), context)
  }
}

private struct BTERecordRead {
  let load: LoadInst
  let predecessor: Value

  init?(pointer: Value, write: BTERecordWrite) {
    guard let address = pointer.uses.singleUse?.instruction as? PointerToAddressInst, address.alignment == nil,
          address.type == write.store.destination.type,
          write.formalType.loweredType(in: address.parentFunction) == address.type.objectType else { return nil }
    if let load = address.uses.singleUse?.instruction as? LoadInst, load.loadOwnership == .copy,
       let destructure = load.uses.singleUse?.instruction as? DestructureTupleInst,
       let predecessor = destructure.results.first {
      self.load = load
      self.predecessor = predecessor
    } else {
      // A trivial record containing just its predecessor may project that field directly.
      guard let field = address.uses.singleUse?.instruction as? TupleElementAddrInst, field.fieldIndex == 0,
            write.tuple.operands.count == 1, let load = field.uses.singleUse?.instruction as? LoadInst,
            load.loadOwnership == .trivial
      else { return nil }
      self.load = load
      self.predecessor = load
    }
  }

  func rewrite(with newType: Type, using cloner: inout SIL.Cloner<FunctionPassContext>) -> Value {
    let context = cloner.context
    let load = cloner.getClonedValue(of: self.load) as! LoadInst
    let field = load.address as? TupleElementAddrInst
    let address = (field?.tuple ?? load.address) as! PointerToAddressInst
    address.replace(with: Builder(before: address, context).createPointerToAddress(
      pointer: address.pointer, addressType: newType.addressType, isStrict: address.isStrict,
      isInvariant: address.isInvariant), context)
    if let field {
      field.replace(with: Builder(before: field, context).createTupleElementAddr(tupleAddress: field.tuple, elementIndex: 0), context)
    }
    let newLoad = Builder(before: load, context).createLoad(
      fromAddress: load.address, ownership: load.address.type.objectType.isTrivial(in: load.parentFunction) ? .trivial : .copy)
    load.replace(with: newLoad, context)
    if field != nil { return newLoad }
    let destructure = newLoad.uses.singleUse!.instruction as! DestructureTupleInst
    let newDestructure = Builder(before: destructure, context).createDestructureTuple(tuple: newLoad)
    destructure.replace(with: newDestructure, context)
    return newDestructure.results[0]
  }
}

/// A VJP with loops captures the context owner and stores the exit block's
/// pullback tuple in its top-level slot. Its first field is the predecessor BTE.
struct BTEContextRoot {
  private let write: BTERecordWrite
  private let read: BTERecordRead
  let captureIndex: Int
  var storedTuple: TupleInst { write.tuple }
  var loadedBTE: Value { read.predecessor }
  var bteType: Type { loadedBTE.type }

  init?(in vjp: Function, capture: PartialApplyInst, pullback: Function) {
    guard capture.substitutionMap == vjp.forwardingSubstitutionMap,
          capture.substitutionMap == pullback.forwardingSubstitutionMap,
          let argument = capture.argumentOperands.singleElement,
          let captureIndex = capture.calleeArgumentIndex(of: argument),
          let owner = argument.value as? BuiltinInst, owner.id == .AutoDiffCreateLinearMapContextWithType
    else { return nil }

    var writePointer: BuiltinInst?
    for use in owner.uses where use != argument {
      guard let builtin = use.instruction as? BuiltinInst, use.index == 0 else { return nil }
      switch builtin.id {
      case .AutoDiffAllocateSubcontextWithType: continue
      case .AutoDiffProjectTopLevelSubcontext where writePointer == nil: writePointer = builtin
      default: return nil
      }
    }
    guard let writeAddress = writePointer?.uses.singleUse?.instruction as? PointerToAddressInst,
          let write = BTERecordWrite(allocation: owner, address: writeAddress),
          write.store.parentBlock == capture.parentBlock, write.store.strictlyDominatesInBlock(capture),
          let pointer = pullback.entryBlock.arguments[captureIndex].uses.singleUse?.instruction as? BuiltinInst,
          pointer.id == .AutoDiffProjectTopLevelSubcontext,
          let read = BTERecordRead(pointer: pointer, write: write),
          read.predecessor.parentBlock == pullback.entryBlock else { return nil }
    self.write = write
    self.read = read
    self.captureIndex = captureIndex
  }

  func rewriteStore(with newBTEType: Type, _ context: FunctionPassContext) {
    write.rewrite(with: newBTEType, context)
  }

  func rewriteLoad(with newBTEType: Type, using cloner: inout SIL.Cloner<FunctionPassContext>) -> Value {
    let function = cloner.targetFunction
    let type = write.type(replacingBTE: remapType(type: newBTEType, function: function)).loweredType(in: function)
    return read.rewrite(with: type, using: &cloner)
  }
}

/// Both arms of a counted loop allocate a header record. Its first-visit
/// case carries the pre-loop BTE by value; its backedge case points to the body.
struct BTELoopRecord {
  fileprivate let writes: [BTERecordWrite]
  fileprivate let reads: [BTERecordRead]
  let pullbackArgument: Argument
  let rawPayloadBlock: BasicBlock

  var bteType: Type { pullbackArgument.type }
  var storedTuples: [TupleInst] { writes.map(\.tuple) }

  func rewriteStores(with newBTEType: Type, _ context: FunctionPassContext) {
    for write in writes { write.rewrite(with: newBTEType, context) }
  }

  func rewriteLoads(with newBTEType: Type, using cloner: inout SIL.Cloner<FunctionPassContext>) {
    let function = cloner.targetFunction
    let type = writes[0].type(replacingBTE: remapType(type: newBTEType, function: function)).loweredType(in: function)
    for read in reads { _ = read.rewrite(with: type, using: &cloner) }
  }
}

extension BTEContextRoot {
  func simpleLoopRecords(in vjp: Function, pullback: Function) -> [BTELoopRecord]? {
    let owner = write.allocation
    guard let capture = owner.uses.singleUser(ofType: PartialApplyInst.self) else { return nil }
    var writes = [BTECaseKey: BTERecordWrite]()
    var keysByPred = [Type: [BTECaseKey]]()
    var types = Set<Type>()
    // A raw case must always get exactly the address its matching reader
    // expects. Check every constructor, including cases in unchanged enums.
    for inst in vjp.instructions {
      for operand in inst.operands where operand.value.type.isBranchTracingEnum(in: vjp) {
        guard !(operand.value is Undef) else { return nil }
        types.insert(remapType(type: operand.value.type, function: vjp))
      }
      guard let constructor = inst as? EnumInst, constructor.type.isBranchTracingEnum(in: vjp),
            let pointer = constructor.payload, !pointer.type.isTuple else { continue }
      guard let allocation = pointer as? BuiltinInst, allocation.id == .AutoDiffAllocateSubcontextWithType,
            allocation.operands[0].value == owner, allocation.uses.dropFirst(2).isEmpty,
            let address = allocation.uses.singleUser(ofType: PointerToAddressInst.self),
            let record = BTERecordWrite(allocation: allocation, address: address),
            record.store.parentBlock == constructor.parentBlock, record.store.strictlyDominatesInBlock(constructor)
      else { return nil }
      let key = BTECaseKey(type: constructor.type, index: constructor.caseIndex)
      guard writes.updateValue(record, forKey: key) == nil else { return nil }
      keysByPred[record.tuple.type.tupleElements[0], default: []].append(key)
    }
    guard !writes.isEmpty, owner.uses.dropFirst(writes.count + 2).isEmpty,
          let payloads = findPayloadConsumers(in: vjp, bteTypes: types),
          payloads.keys.allSatisfy({ tuple in
            tuple.operands.dropFirst().allSatisfy { !$0.value.type.isBranchTracingEnum(in: vjp) }
          }),
          validateVJPBranchTracingEnumUses(paiOfPullback: capture, bteTypes: types,
            payloads: Set(payloads.keys).union([storedTuple]).union(writes.values.map(\.tuple))) else { return nil }

    var reads = [BTECaseKey: BTERecordRead]()
    func matchRead(_ pointer: Value, _ key: BTECaseKey) -> Bool {
      guard let write = writes[key], let read = BTERecordRead(pointer: pointer, write: write) else { return false }
      return reads.updateValue(read, forKey: key) == nil
    }
    var headers = [SwitchEnumInst]()
    for inst in pullback.instructions {
      if let data = inst as? UncheckedEnumDataInst, data.enum.type.isBranchTracingEnum(in: vjp), !data.type.isTuple {
        guard matchRead(data, BTECaseKey(type: data.enum.type, index: data.caseIndex)) else { return nil }
      }
      guard let dispatch = inst as? SwitchEnumInst, dispatch.enumOp.type.isBranchTracingEnum(in: vjp) else { continue }
      guard dispatch.getSuccessorForDefault() == nil else { return nil }
      for (index, block) in dispatch.cases {
        guard let arg = block.arguments.singleElement, block.singlePredecessor == dispatch.parentBlock else { return nil }
        if arg.type.isTuple { continue }
        guard matchRead(arg, BTECaseKey(type: dispatch.enumOp.type, index: index)) else { return nil }
        headers.append(dispatch)
      }
    }
    guard reads.count == writes.count,
          hasClosedPullbackUses(in: pullback, vjp: vjp, loads: Set(reads.values.map(\.load)).union([read.load]))
    else { return nil }

    // Each loop has three distinct links: the exit and body each point to a
    // header, and the header's backedge points to the body. Repeat per header.
    var result = [BTELoopRecord]()
    var used = Set<BTECaseKey>()
    for dispatch in headers {
      guard let argument = dispatch.enumOp as? Argument, argument.uses.isSingleUse,
            dispatch.numCases == 2, let phi = Phi(argument),
            phi.predecessors.allSatisfy({ $0.terminator is BranchInst }),
            let keys = keysByPred[argument.type], keys.count == 2,
            let (index, block) = dispatch.cases.first(where: { !$0.1.arguments[0].type.isTuple }) else { return nil }
      let bodyKey = BTECaseKey(type: argument.type, index: index)
      let body = writes[bodyKey]!
      let bodyPred = body.tuple.type.tupleElements[0]
      let headerWrites = keys.map { writes[$0]! }
      let headerReads = keys.map { reads[$0]! }
      guard keys.contains(where: { $0.type == bodyPred }),
            keys.allSatisfy({ $0.type.getEnumCases(in: vjp)?.singleElement != nil }),
            headerWrites.allSatisfy({ $0.tuple.operands.count == 1 && $0.formalType == headerWrites[0].formalType }),
            headerReads.allSatisfy({ read in
              guard let use = read.predecessor.uses.singleUse else { return false }
              return Phi(using: use)?.value == argument
            }), phi.predecessors.dropFirst(2).isEmpty,
            (keys + [bodyKey]).allSatisfy({ used.insert($0).inserted })
      else { return nil }
      result.append(BTELoopRecord(writes: headerWrites, reads: headerReads, pullbackArgument: argument, rawPayloadBlock: block))
    }
    return used.count == writes.count ? result : nil
  }

  // A raw address is also reachable through tuples/enums that keep their old
  // layout. Account for all sources and uses of those carriers in the pullback.
  private func hasClosedPullbackUses(in pullback: Function, vjp: Function, loads: Set<LoadInst>) -> Bool {
    func carriesRecord(_ value: Value) -> Bool {
      let type = value.type
      return type.isObject && (type.isBranchTracingEnum(in: vjp)
        || (type.isTuple && type.tupleElements.first?.isBranchTracingEnum(in: vjp) == true))
    }
    for block in pullback.blocks {
      for arg in block.arguments where carriesRecord(arg) {
        guard block != pullback.entryBlock, block.predecessors.allSatisfy({ pred in
          if pred.terminator is BranchInst { return true }
          guard let dispatch = pred.terminator as? SwitchEnumInst else { return false }
          return pred == block.singlePredecessor && carriesRecord(dispatch.enumOp)
        }) else { return false }
      }
      for inst in block.instructions {
        for result in inst.results where carriesRecord(result) {
          switch inst {
          case let load as LoadInst where loads.contains(load): break
          case let data as UncheckedEnumDataInst where carriesRecord(data.enum): break
          case let dt as DestructureTupleInst where result == dt.results[0] && carriesRecord(dt.tuple): break
          case let te as TupleExtractInst where te.fieldIndex == 0 && carriesRecord(te.tuple): break
          default: return false
          }
        }
        for operand in inst.operands where carriesRecord(operand.value) {
          guard !(operand.value is Undef) else { return false }
          switch inst {
          case is BranchInst, is SwitchEnumInst, is UncheckedEnumDataInst, is DestructureTupleInst,
               is TupleExtractInst, is DebugValueInst, is DestroyValueInst: break
          default: return false
          }
        }
      }
    }
    return true
  }
}
