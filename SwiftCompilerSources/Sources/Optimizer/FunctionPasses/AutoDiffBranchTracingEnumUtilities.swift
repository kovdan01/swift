import AST
import OptimizerBridging
import SIL

extension Type {
  func isBranchTracingEnum(in vjp: Function) -> Bool {
    return self.bridged.isAutodiffBranchTracingEnumInVJP(vjp.bridged)
  }
}

// Information required to specialize one closure stored in a payload tuple of a branch tracing enum case.
struct ClosureInBTE : Equatable {
  let closure: SingleValueInstruction
  // Ordered from the root closure to the stored closure.
  let adapters: [SingleValueInstruction]
  let optionalWrapper: EnumInst?
  let useInPayload: Operand
  let enumType: Type
  let enumCase: EnumCase

  var payloadTuple: TupleInst { useInPayload.instruction as! TupleInst }
  var indexInPayload: Int { useInPayload.index }

  func hasSameClosureReconstruction(as other: ClosureInBTE) -> Bool {
    // The .some and .none constructors share the recipe used on the .some edge.
    closure == other.closure && adapters == other.adapters && optionalWrapper?.type == other.optionalWrapper?.type
  }
}

private func getCapturedArgTypesTupleForClosure(
  closure: SingleValueInstruction, context: FunctionPassContext
) -> AST.`Type` {
  var capturedArgTypes = [AST.`Type`]()
  if let pai = closure as? PartialApplyInst {
    capturedArgTypes.append(contentsOf: pai.arguments.map{ $0.type.rawType })
  } else {
    assert(closure is ThinToThickFunctionInst)
  }
  return context.getTupleType(elements: capturedArgTypes)
}

// For a given branch tracing enum type, return an array of branch tracing enum types
// which are used for "predecessor" elements of payload tuples of the given branch tracing enum.
// For example, for the enum below, return [_AD__$xxx_bbB__Pred__xxx, _AD__$xxx_bbC__Pred__xxx].
// Note that the "predecessor" element in the payload tuple is optional and might be not present.
//
//   enum _AD__$xxx_bbA__Pred__xxx {
//     case bbB((predecessor: _AD__$xxx_bbB__Pred__xxx, /* closure types */))
//     case bbC((predecessor: _AD__$xxx_bbC__Pred__xxx, /* closure types */))
//   }
private func getBranchTracingEnumPreds(bteType: Type, in vjp: Function) -> [Type]? {
  guard let enumCases = bteType.getEnumCases(in: vjp) else {
    return nil
  }

  var btePreds = [Type]()
  for enumCase in enumCases {
    guard let payload = enumCase.payload, payload.isTuple else { return nil }
    guard let firstTupleElementType = payload.tupleElements.first else {
      continue
    }
    if firstTupleElementType.isBranchTracingEnum(in: vjp) {
      btePreds.append(firstTupleElementType)
    }
  }

  return btePreds
}

// Get branch tracing enum type queue for further specialization. The types in the queue
// are ordered from most nested ones (which contain no predecessor branch tracing enums in their
// case payloads) to least nested ones (which are not stored as predecessor elements in other
// branch tracing enums).
// Visit sibling predecessors in enum case order to keep declaration order deterministic.
//
// For the enums below, an example of the correct order might be:
// 1. _AD__$xxx_bbD__Pred__xxx
// 2. _AD__$xxx_bbB__Pred__xxx
// 3. _AD__$xxx_bbC__Pred__xxx
// 4. _AD__$xxx_bbA__Pred__xxx
//
//   enum _AD__$xxx_bbA__Pred__xxx {
//     case bbB((predecessor: _AD__$xxx_bbB__Pred__xxx, /* closure types */))
//     case bbC((predecessor: _AD__$xxx_bbC__Pred__xxx, /* closure types */))
//   }
//   enum _AD__$xxx_bbB__Pred__xxx {
//     case bbD((predecessor: _AD__$xxx_bbD__Pred__xxx, /* closure types */))
//   }
//   enum _AD__$xxx_bbC__Pred__xxx {
//     case bbD((predecessor: _AD__$xxx_bbD__Pred__xxx, /* closure types */))
//   }
//   enum _AD__$xxx_bbD__Pred__xxx {
//     case bbE((/* closure types */))
//   }
func getBranchTracingEnumSpecializationQueue(topBTEType: Type, in vjp: Function) -> [Type]? {
  var active = Set<Type>()
  var finished = Set<Type>()
  var bteSpecializationQueue = [Type]()

  func visit(_ type: Type) -> Bool {
    if finished.contains(type) { return true }
    guard active.insert(type).inserted,
          let predecessors = getBranchTracingEnumPreds(bteType: type, in: vjp)
    else { return false }

    for predecessor in predecessors {
      guard visit(predecessor) else { return false }
    }
    active.remove(type)
    finished.insert(type)
    bteSpecializationQueue.append(type)
    return true
  }

  return visit(topBTEType) ? bteSpecializationQueue : nil
}

// NOTE: this is adopted from lib/SILOptimizer/Differentiation/PullbackCloner.cpp.
// Remap any archetypes into the current function's context.
func remapType(type: Type, function: Function) -> Type {
  let astType =
    if type.rawType.hasArchetype { type.rawType.mapOutOfEnvironment() }
    else { type.rawType }
  var remappedCanType = astType.getReducedType(
    of: function.loweredFunctionType.substitutedGenericSignatureOfFunctionType.genericSignature)
  // Enter the function's generic environment before lowering the type.
  if !function.genericSignature.isEmpty {
    remappedCanType = function.mapTypeIntoEnvironment(remappedCanType.rawType).canonical
  }
  return remappedCanType.loweredTypeWithAbstractionPattern(in: function)
}

private func getBranchTracingEnumLoweredType(ed: EnumDecl, vjp: Function) -> Type {
  vjp.mapTypeIntoEnvironment(ed.declaredInterfaceType).canonical.loweredTypeWithAbstractionPattern(in: vjp)
}

private func getSourceFileFor(derivative: Function, context: FunctionPassContext) -> SourceFile {
  // Prefer the primary file so IRGen emits the specialized enum in this compilation unit.
  if let sourceFile = context.parentSourceFileOfAssociatedContext {
    return sourceFile
  }
  return derivative.bridged.getFilesForModule().withElements(ofType: FileUnit.self) {
    for fileUnit in $0 {
      if let sourceFile = fileUnit.asSourceFile {
        return sourceFile
      }
    }
    assert(false)
    return nil
  }!
}

private func cloneGenericParameters(
  canonicalGenericSig: CanonicalGenericSignature, astContext: ASTContext, declContext: DeclContext
) -> GenericParameterList {
  let params = canonicalGenericSig.genericSignature.genericParameters.map {
    assert($0.isGenericTypeParameter)
    return GenericTypeParamDecl.create(
      declContext: declContext,
      name: $0.nameOfGenericTypeParameter,
      depth: $0.depthOfGenericTypeParameter,
      index: $0.indexOfGenericTypeParameter,
      paramKind: $0.kindOfGenericTypeParameter)
  }

  return GenericParameterList.create(
    leftAngleLoc: nil, parameters: params,
    genericWhereClause: nil,
    rightAngleLoc: nil, astContext)
}

// Create specialized payload tuple type for a given enum case. Specialization implies replacing
// closures with tuples of arguments captured by these closures. Note that the last closure might be
// wrapped in an optional (this is used for supporting derivatives of throwing functions).
// Consider the enum case below:
//   case bbB((predecessor: _AD__$xxx_bbB__Pred__xxx, (Float) -> Float, Optional<() -> Float>))
//
// Assuming that the closure at index 1 is capturing one Float argument and the closure at index 2 is
// capturing two Float arguments, the specialized case would look like this:
//   case bbB((predecessor: _AD__$xxx_bbB__Pred__xxx_spec, (Float), Optional<(Float, Float)>))
private func getSpecializedParamDeclForEnumCase(
  enumCase: EnumCase,
  closuresInBTE: [ClosureInBTE],
  newEDName: inout String,
  newPayloadTypes: inout [AST.`Type`],
  specializedBTEDict: [Type: Type],
  context: FunctionPassContext
) -> ParamDecl {
  let oldPayloadTupleElementTypes = enumCase.payload!.tupleElements
  let closuresInBTEForCase = closuresInBTE.filter{ $0.enumCase.index == enumCase.index }

  var nameSuffix: String = ""
  var newPayloadTupleElementTypes = [(label: Identifier, type: AST.`Type`)]()

  for (elementIndex, oldElementType) in oldPayloadTupleElementTypes.enumerated() {
    var newElementType: AST.`Type`
    let closuresInBTEForCaseAndPayloadIndex = closuresInBTEForCase.filter({ $0.indexInPayload == elementIndex })
    if let closureInBTE = closuresInBTEForCaseAndPayloadIndex.first {
      assert(closuresInBTEForCaseAndPayloadIndex.allSatisfy { $0.hasSameClosureReconstruction(as: closureInBTE) })
      nameSuffix += "_\(elementIndex)"
      newElementType = getCapturedArgTypesTupleForClosure(
        closure: closureInBTE.closure, context: context)
      if oldElementType.isOptional {
        assert(elementIndex + 1 == oldPayloadTupleElementTypes.count)
        newElementType = newElementType.optionalType
      }
    } else {
      newElementType = oldElementType.rawType
      if elementIndex == 0, let predecessor = specializedBTEDict[oldElementType] {
        newElementType = predecessor.rawType
      }
    }
    newPayloadTupleElementTypes.append((label: oldPayloadTupleElementTypes.label(at: elementIndex), type: newElementType))
  }

  let enumElementDecl = enumCase.enumElementDecl

  if !nameSuffix.isEmpty {
    newEDName += "_\(enumElementDecl.name)\(nameSuffix)"
  }

  let newParamDecl = enumElementDecl.parameterList.singleElement!.cloneWithoutType()
  let newPayloadType = context.getTupleType(elements: newPayloadTupleElementTypes).mapOutOfEnvironment()
  newPayloadTypes.append(newPayloadType)
  newParamDecl.setInterfaceType(type: newPayloadType)

  return newParamDecl
}

// Create a specialized EnumDecl for a given branch tracing enum. See getSpecializedParamDeclForEnumCase
// for more info on how each enum case payload is specialized.
// The specialized enum type contains a suffix with info on what was specialized. Consider:
//   _AD__$xxx_bbA__Pred__xxx_spec_bbB_1_bbC_0_1_<schema digest>
// This means that for enum case bbB closure at index 1 in payload tuple was replaced with
// its captured arguments tuple, and for enum case bbC closures at indexes 0 and 1 were
// replaced the same way.
// The digest covers the schema and emitting file.
private func autodiffSpecializeBranchTracingEnum(
  bteType: Type, topVJP: Function,
  closuresInBTE: [ClosureInBTE],
  specializedBTEDict: [Type: Type],
  context: FunctionPassContext
) -> Type? {
  assert(specializedBTEDict[bteType] == nil)
  closuresInBTE.forEach { assert(remapType(type: $0.enumType, function: topVJP) == bteType) }

  let cases = bteType.getEnumCases(in: topVJP)!
  guard !closuresInBTE.isEmpty || cases.contains(where: { enumCase in
    guard let first = enumCase.payload!.tupleElements.first else { return false }
    return specializedBTEDict[first] != nil
  }) else { return nil }

  let oldED = bteType.nominal as! EnumDecl
  // An imported enum's specialization belongs to the current module.
  let sourceFile = getSourceFileFor(derivative: topVJP, context: context)
  let declContext = context.getOrCreateSynthesizedFileContext(for: sourceFile)
  let astContext = declContext.astContext

  var newEDName: String = oldED.name.string + "_spec"

  var newPayloadTypes = [AST.`Type`]()
  let newPLs = cases.map{
    ParameterList.create(
      leftParenLoc: nil,
      parameters: [
        getSpecializedParamDeclForEnumCase(
          enumCase: $0,
          closuresInBTE: closuresInBTE,
          newEDName: &newEDName,
          newPayloadTypes: &newPayloadTypes,
          specializedBTEDict: specializedBTEDict,
          context: context
        )
      ],
      rightParenLoc: nil, astContext
    )
  }

  let canonicalGenericSig = topVJP.genericSignature.canonicalSignature
  // Include the original instantiation even when its generic arguments do not
  // occur in a payload.
  let schema = context.getTupleType(elements:
    [bteType.rawType.mapOutOfEnvironment()] + newPayloadTypes)
  newEDName = context.mangleBranchTracingEnum(
    prefix: newEDName, schema: schema, in: topVJP, sourceFile: sourceFile)
  if let existingDecl = context.lookupUniqueModuleValue(newEDName) {
    let existing = existingDecl as! EnumDecl
    let existingType = getBranchTracingEnumLoweredType(ed: existing, vjp: topVJP)
    assert(existingType.getEnumCases(in: topVJP)!.map {
      $0.payload!.rawType.mapOutOfEnvironment().canonical
    } == newPayloadTypes.map { $0.canonical })
    return existingType
  }

  let genericParams =
    if canonicalGenericSig.isEmpty { GenericParameterList?(nil) }
    else { cloneGenericParameters(canonicalGenericSig: canonicalGenericSig, astContext: astContext, declContext: declContext) }

  let newED = EnumDecl.create(
    declContext: declContext,
    enumKeywordLoc: nil,
    name: newEDName,
    nameLoc: nil,
    genericParamList: genericParams,
    inheritedTypes: [],
    genericWhereClause: nil,
    braceRange: SourceRange(start: nil),
    astContext)

  newED.setImplicit()
  if !canonicalGenericSig.isEmpty {
    newED.setGenericSignature(canonicalGenericSig.genericSignature)
  }

  for (idx, enumCase) in cases.enumerated() {
    let newEED = EnumElementDecl.create(
      declContext: newED,
      name: enumCase.enumElementDecl.baseIdentifier, nameLoc: nil,
      parameterList: newPLs[idx],
      equalsLoc: nil, rawValue: nil, astContext)
    // BitwiseCopyable inference inspects case declarations for payload types.
    let caseDecl = BridgedPassContext.createAutoDiffBranchTracingEnumCase(newEED.bridged).getAs(EnumCaseDecl.self)
    newEED.setImplicit()
    newED.add(member: newEED)
    caseDecl.setImplicit()
    newED.add(member: caseDecl)
  }

  // Only nonserialized derivative bodies use the specialized enum.
  newED.setAccess(swift.AccessLevel.internal)
  sourceFile.addTopLevelDecl(newED.bridgedDecl)

  return getBranchTracingEnumLoweredType(ed: newED, vjp: topVJP)
}

// Specialize the branch tracing enums which store control-flow graph info in topVJP.
func autodiffSpecializeBranchTracingEnums(
  topVJP: Function, bteSpecializationQueue: [Type], closuresInBTE: [ClosureInBTE],
  context: FunctionPassContext
) -> [Type: Type] {
  var closuresInBTEByBTE = [Type: [ClosureInBTE]]()
  for closureInBTE in closuresInBTE {
    let enumType = remapType(type: closureInBTE.enumType, function: topVJP)
    closuresInBTEByBTE[enumType, default: []].append(closureInBTE)
  }

  var specializedBTEDict = [Type: Type]()
  for bteType in bteSpecializationQueue {
    specializedBTEDict[bteType] = autodiffSpecializeBranchTracingEnum(
      bteType: bteType, topVJP: topVJP,
      closuresInBTE: closuresInBTEByBTE[bteType] ?? [],
      specializedBTEDict: specializedBTEDict, context: context)
  }

  return specializedBTEDict
}
