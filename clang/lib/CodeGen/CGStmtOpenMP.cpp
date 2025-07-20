//===--- CGStmtOpenMP.cpp - Emit LLVM Code from Statements ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This contains code to emit OpenMP nodes as LLVM code.
//
//===----------------------------------------------------------------------===//

#include "CGCleanup.h"
#include "CGOpenMPRuntime.h"
#include "CodeGenFunction.h"
#include "CodeGenModule.h"
#include "TargetInfo.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/AST/DeclOpenMP.h"
#include "clang/AST/OpenMPClause.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtOpenMP.h"
#include "clang/AST/StmtVisitor.h"
#include "clang/Basic/OpenMPKinds.h"
#include "clang/Basic/PrettyStackTrace.h"
#include "clang/Basic/SourceManager.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/Frontend/OpenMP/OMPConstants.h"
#include "llvm/Frontend/OpenMP/OMPIRBuilder.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/Metadata.h"
#include "llvm/Support/AtomicOrdering.h"
#include "llvm/Support/Debug.h"
#include <optional>
#include <regex>
#undef LOG
#undef LOG_FATAL
#include <dlpack/dlpack.h>
#include <tvm/runtime/module.h>
#include <tvm/runtime/packed_func.h>
#include <tvm/runtime/registry.h>
#include <tvm/runtime/object.h> 
#include <tvm/tir/stmt.h>
#include <tvm/tir/op.h>
#include <tvm/tir/expr.h>
#include <tvm/tir/buffer.h>
#include <tvm/tir/function.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/expr_functor.h>
#include <tvm/runtime/logging.h> 
#include <tvm/ir/module.h>
#include <tvm/arith/analyzer.h> 

#include <tvm/tir/transform.h>
#include <tvm/ir/transform.h>


#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/StmtCXX.h"

using namespace clang;
using namespace CodeGen;
using namespace llvm::omp;

#define TTL_CODEGEN_TYPE "target-teams-loop-codegen"

static const VarDecl *getBaseDecl(const Expr *Ref);
static int EmitAutotuneOMPParallelDirectiveCallCount = 0;
namespace {
/// Lexical scope for OpenMP executable constructs, that handles correct codegen
/// for captured expressions.
class OMPLexicalScope : public CodeGenFunction::LexicalScope {
  void emitPreInitStmt(CodeGenFunction &CGF, const OMPExecutableDirective &S) {
    for (const auto *C : S.clauses()) {
      if (const auto *CPI = OMPClauseWithPreInit::get(C)) {
        if (const auto *PreInit =
                cast_or_null<DeclStmt>(CPI->getPreInitStmt())) {
          for (const auto *I : PreInit->decls()) {
            if (!I->hasAttr<OMPCaptureNoInitAttr>()) {
              CGF.EmitVarDecl(cast<VarDecl>(*I));
            } else {
              CodeGenFunction::AutoVarEmission Emission =
                  CGF.EmitAutoVarAlloca(cast<VarDecl>(*I));
              CGF.EmitAutoVarCleanups(Emission);
            }
          }
        }
      }
    }
  }
  CodeGenFunction::OMPPrivateScope InlinedShareds;

  static bool isCapturedVar(CodeGenFunction &CGF, const VarDecl *VD) {
    return CGF.LambdaCaptureFields.lookup(VD) ||
           (CGF.CapturedStmtInfo && CGF.CapturedStmtInfo->lookup(VD)) ||
           (CGF.CurCodeDecl && isa<BlockDecl>(CGF.CurCodeDecl) &&
            cast<BlockDecl>(CGF.CurCodeDecl)->capturesVariable(VD));
  }

public:
  OMPLexicalScope(
      CodeGenFunction &CGF, const OMPExecutableDirective &S,
      const std::optional<OpenMPDirectiveKind> CapturedRegion = std::nullopt,
      const bool EmitPreInitStmt = true)
      : CodeGenFunction::LexicalScope(CGF, S.getSourceRange()),
        InlinedShareds(CGF) {
    if (EmitPreInitStmt)
      emitPreInitStmt(CGF, S);
    if (!CapturedRegion)
      return;
    assert(S.hasAssociatedStmt() &&
           "Expected associated statement for inlined directive.");
    const CapturedStmt *CS = S.getCapturedStmt(*CapturedRegion);
    for (const auto &C : CS->captures()) {
      if (C.capturesVariable() || C.capturesVariableByCopy()) {
        auto *VD = C.getCapturedVar();
        assert(VD == VD->getCanonicalDecl() &&
               "Canonical decl must be captured.");
        DeclRefExpr DRE(
            CGF.getContext(), const_cast<VarDecl *>(VD),
            isCapturedVar(CGF, VD) || (CGF.CapturedStmtInfo &&
                                       InlinedShareds.isGlobalVarCaptured(VD)),
            VD->getType().getNonReferenceType(), VK_LValue, C.getLocation());
        InlinedShareds.addPrivate(VD, CGF.EmitLValue(&DRE).getAddress());
      }
    }
    (void)InlinedShareds.Privatize();
  }
};

/// Lexical scope for OpenMP parallel construct, that handles correct codegen
/// for captured expressions.
class OMPParallelScope final : public OMPLexicalScope {
  bool EmitPreInitStmt(const OMPExecutableDirective &S) {
    OpenMPDirectiveKind Kind = S.getDirectiveKind();
    return !(isOpenMPTargetExecutionDirective(Kind) ||
             isOpenMPLoopBoundSharingDirective(Kind)) &&
           isOpenMPParallelDirective(Kind);
  }

public:
  OMPParallelScope(CodeGenFunction &CGF, const OMPExecutableDirective &S)
      : OMPLexicalScope(CGF, S, /*CapturedRegion=*/std::nullopt,
                        EmitPreInitStmt(S)) {}
};

/// Lexical scope for OpenMP teams construct, that handles correct codegen
/// for captured expressions.
class OMPTeamsScope final : public OMPLexicalScope {
  bool EmitPreInitStmt(const OMPExecutableDirective &S) {
    OpenMPDirectiveKind Kind = S.getDirectiveKind();
    return !isOpenMPTargetExecutionDirective(Kind) &&
           isOpenMPTeamsDirective(Kind);
  }

public:
  OMPTeamsScope(CodeGenFunction &CGF, const OMPExecutableDirective &S)
      : OMPLexicalScope(CGF, S, /*CapturedRegion=*/std::nullopt,
                        EmitPreInitStmt(S)) {}
};

/// Private scope for OpenMP loop-based directives, that supports capturing
/// of used expression from loop statement.
class OMPLoopScope : public CodeGenFunction::RunCleanupsScope {
  void emitPreInitStmt(CodeGenFunction &CGF, const OMPLoopBasedDirective &S) {
    const Stmt *PreInits;
    CodeGenFunction::OMPMapVars PreCondVars;
    if (auto *LD = dyn_cast<OMPLoopDirective>(&S)) {
      llvm::DenseSet<const VarDecl *> EmittedAsPrivate;
      for (const auto *E : LD->counters()) {
        const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl());
        EmittedAsPrivate.insert(VD->getCanonicalDecl());
        (void)PreCondVars.setVarAddr(
            CGF, VD, CGF.CreateMemTemp(VD->getType().getNonReferenceType()));
      }
      // Mark private vars as undefs.
      for (const auto *C : LD->getClausesOfKind<OMPPrivateClause>()) {
        for (const Expr *IRef : C->varlists()) {
          const auto *OrigVD =
              cast<VarDecl>(cast<DeclRefExpr>(IRef)->getDecl());
          if (EmittedAsPrivate.insert(OrigVD->getCanonicalDecl()).second) {
            QualType OrigVDTy = OrigVD->getType().getNonReferenceType();
            (void)PreCondVars.setVarAddr(
                CGF, OrigVD,
                Address(llvm::UndefValue::get(CGF.ConvertTypeForMem(
                            CGF.getContext().getPointerType(OrigVDTy))),
                        CGF.ConvertTypeForMem(OrigVDTy),
                        CGF.getContext().getDeclAlign(OrigVD)));
          }
        }
      }
      (void)PreCondVars.apply(CGF);
      // Emit init, __range and __end variables for C++ range loops.
      (void)OMPLoopBasedDirective::doForAllLoops(
          LD->getInnermostCapturedStmt()->getCapturedStmt(),
          /*TryImperfectlyNestedLoops=*/true, LD->getLoopsNumber(),
          [&CGF](unsigned Cnt, const Stmt *CurStmt) {
            if (const auto *CXXFor = dyn_cast<CXXForRangeStmt>(CurStmt)) {
              if (const Stmt *Init = CXXFor->getInit())
                CGF.EmitStmt(Init);
              CGF.EmitStmt(CXXFor->getRangeStmt());
              CGF.EmitStmt(CXXFor->getEndStmt());
            }
            return false;
          });
      PreInits = LD->getPreInits();
    } else if (const auto *Tile = dyn_cast<OMPTileDirective>(&S)) {
      PreInits = Tile->getPreInits();
    } else if (const auto *Unroll = dyn_cast<OMPUnrollDirective>(&S)) {
      PreInits = Unroll->getPreInits();
    } else {
      llvm_unreachable("Unknown loop-based directive kind.");
    }
    if (PreInits) {
      // CompoundStmts and DeclStmts are used as lists of PreInit statements and
      // declarations. Since declarations must be visible in the the following
      // that they initialize, unpack the ComboundStmt they are nested in.
      SmallVector<const Stmt *> PreInitStmts;
      if (auto *PreInitCompound = dyn_cast<CompoundStmt>(PreInits))
        llvm::append_range(PreInitStmts, PreInitCompound->body());
      else
        PreInitStmts.push_back(PreInits);

      for (const Stmt *S : PreInitStmts) {
        // EmitStmt skips any OMPCapturedExprDecls, but needs to be emitted
        // here.
        if (auto *PreInitDecl = dyn_cast<DeclStmt>(S)) {
          for (Decl *I : PreInitDecl->decls())
            CGF.EmitVarDecl(cast<VarDecl>(*I));
          continue;
        }
        CGF.EmitStmt(S);
      }
    }
    PreCondVars.restore(CGF);
  }

public:
  OMPLoopScope(CodeGenFunction &CGF, const OMPLoopBasedDirective &S)
      : CodeGenFunction::RunCleanupsScope(CGF) {
    emitPreInitStmt(CGF, S);
  }
};

class OMPSimdLexicalScope : public CodeGenFunction::LexicalScope {
  CodeGenFunction::OMPPrivateScope InlinedShareds;

  static bool isCapturedVar(CodeGenFunction &CGF, const VarDecl *VD) {
    return CGF.LambdaCaptureFields.lookup(VD) ||
           (CGF.CapturedStmtInfo && CGF.CapturedStmtInfo->lookup(VD)) ||
           (CGF.CurCodeDecl && isa<BlockDecl>(CGF.CurCodeDecl) &&
            cast<BlockDecl>(CGF.CurCodeDecl)->capturesVariable(VD));
  }

public:
  OMPSimdLexicalScope(CodeGenFunction &CGF, const OMPExecutableDirective &S)
      : CodeGenFunction::LexicalScope(CGF, S.getSourceRange()),
        InlinedShareds(CGF) {
    for (const auto *C : S.clauses()) {
      if (const auto *CPI = OMPClauseWithPreInit::get(C)) {
        if (const auto *PreInit =
                cast_or_null<DeclStmt>(CPI->getPreInitStmt())) {
          for (const auto *I : PreInit->decls()) {
            if (!I->hasAttr<OMPCaptureNoInitAttr>()) {
              CGF.EmitVarDecl(cast<VarDecl>(*I));
            } else {
              CodeGenFunction::AutoVarEmission Emission =
                  CGF.EmitAutoVarAlloca(cast<VarDecl>(*I));
              CGF.EmitAutoVarCleanups(Emission);
            }
          }
        }
      } else if (const auto *UDP = dyn_cast<OMPUseDevicePtrClause>(C)) {
        for (const Expr *E : UDP->varlists()) {
          const Decl *D = cast<DeclRefExpr>(E)->getDecl();
          if (const auto *OED = dyn_cast<OMPCapturedExprDecl>(D))
            CGF.EmitVarDecl(*OED);
        }
      } else if (const auto *UDP = dyn_cast<OMPUseDeviceAddrClause>(C)) {
        for (const Expr *E : UDP->varlists()) {
          const Decl *D = getBaseDecl(E);
          if (const auto *OED = dyn_cast<OMPCapturedExprDecl>(D))
            CGF.EmitVarDecl(*OED);
        }
      }
    }
    if (!isOpenMPSimdDirective(S.getDirectiveKind()))
      CGF.EmitOMPPrivateClause(S, InlinedShareds);
    if (const auto *TG = dyn_cast<OMPTaskgroupDirective>(&S)) {
      if (const Expr *E = TG->getReductionRef())
        CGF.EmitVarDecl(*cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl()));
    }
    // Temp copy arrays for inscan reductions should not be emitted as they are
    // not used in simd only mode.
    llvm::DenseSet<CanonicalDeclPtr<const Decl>> CopyArrayTemps;
    for (const auto *C : S.getClausesOfKind<OMPReductionClause>()) {
      if (C->getModifier() != OMPC_REDUCTION_inscan)
        continue;
      for (const Expr *E : C->copy_array_temps())
        CopyArrayTemps.insert(cast<DeclRefExpr>(E)->getDecl());
    }
    const auto *CS = cast_or_null<CapturedStmt>(S.getAssociatedStmt());
    while (CS) {
      for (auto &C : CS->captures()) {
        if (C.capturesVariable() || C.capturesVariableByCopy()) {
          auto *VD = C.getCapturedVar();
          if (CopyArrayTemps.contains(VD))
            continue;
          assert(VD == VD->getCanonicalDecl() &&
                 "Canonical decl must be captured.");
          DeclRefExpr DRE(CGF.getContext(), const_cast<VarDecl *>(VD),
                          isCapturedVar(CGF, VD) ||
                              (CGF.CapturedStmtInfo &&
                               InlinedShareds.isGlobalVarCaptured(VD)),
                          VD->getType().getNonReferenceType(), VK_LValue,
                          C.getLocation());
          InlinedShareds.addPrivate(VD, CGF.EmitLValue(&DRE).getAddress());
        }
      }
      CS = dyn_cast<CapturedStmt>(CS->getCapturedStmt());
    }
    (void)InlinedShareds.Privatize();
  }
};

} // namespace

static void emitCommonOMPTargetDirective(CodeGenFunction &CGF,
                                         const OMPExecutableDirective &S,
                                         const RegionCodeGenTy &CodeGen);

LValue CodeGenFunction::EmitOMPSharedLValue(const Expr *E) {
  if (const auto *OrigDRE = dyn_cast<DeclRefExpr>(E)) {
    if (const auto *OrigVD = dyn_cast<VarDecl>(OrigDRE->getDecl())) {
      OrigVD = OrigVD->getCanonicalDecl();
      bool IsCaptured =
          LambdaCaptureFields.lookup(OrigVD) ||
          (CapturedStmtInfo && CapturedStmtInfo->lookup(OrigVD)) ||
          (CurCodeDecl && isa<BlockDecl>(CurCodeDecl));
      DeclRefExpr DRE(getContext(), const_cast<VarDecl *>(OrigVD), IsCaptured,
                      OrigDRE->getType(), VK_LValue, OrigDRE->getExprLoc());
      return EmitLValue(&DRE);
    }
  }
  return EmitLValue(E);
}

llvm::Value *CodeGenFunction::getTypeSize(QualType Ty) {
  ASTContext &C = getContext();
  llvm::Value *Size = nullptr;
  auto SizeInChars = C.getTypeSizeInChars(Ty);
  if (SizeInChars.isZero()) {
    // getTypeSizeInChars() returns 0 for a VLA.
    while (const VariableArrayType *VAT = C.getAsVariableArrayType(Ty)) {
      VlaSizePair VlaSize = getVLASize(VAT);
      Ty = VlaSize.Type;
      Size =
          Size ? Builder.CreateNUWMul(Size, VlaSize.NumElts) : VlaSize.NumElts;
    }
    SizeInChars = C.getTypeSizeInChars(Ty);
    if (SizeInChars.isZero())
      return llvm::ConstantInt::get(SizeTy, /*V=*/0);
    return Builder.CreateNUWMul(Size, CGM.getSize(SizeInChars));
  }
  return CGM.getSize(SizeInChars);
}

void CodeGenFunction::GenerateOpenMPCapturedVars(
    const CapturedStmt &S, SmallVectorImpl<llvm::Value *> &CapturedVars) {
  const RecordDecl *RD = S.getCapturedRecordDecl();
  auto CurField = RD->field_begin();
  auto CurCap = S.captures().begin();
  for (CapturedStmt::const_capture_init_iterator I = S.capture_init_begin(),
                                                 E = S.capture_init_end();
       I != E; ++I, ++CurField, ++CurCap) {
    if (CurField->hasCapturedVLAType()) {
      const VariableArrayType *VAT = CurField->getCapturedVLAType();
      llvm::Value *Val = VLASizeMap[VAT->getSizeExpr()];
      CapturedVars.push_back(Val);
    } else if (CurCap->capturesThis()) {
      CapturedVars.push_back(CXXThisValue);
    } else if (CurCap->capturesVariableByCopy()) {
      llvm::Value *CV = EmitLoadOfScalar(EmitLValue(*I), CurCap->getLocation());

      // If the field is not a pointer, we need to save the actual value
      // and load it as a void pointer.
      if (!CurField->getType()->isAnyPointerType()) {
        ASTContext &Ctx = getContext();
        Address DstAddr = CreateMemTemp(
            Ctx.getUIntPtrType(),
            Twine(CurCap->getCapturedVar()->getName(), ".casted"));
        LValue DstLV = MakeAddrLValue(DstAddr, Ctx.getUIntPtrType());

        llvm::Value *SrcAddrVal = EmitScalarConversion(
            DstAddr.emitRawPointer(*this),
            Ctx.getPointerType(Ctx.getUIntPtrType()),
            Ctx.getPointerType(CurField->getType()), CurCap->getLocation());
        LValue SrcLV =
            MakeNaturalAlignAddrLValue(SrcAddrVal, CurField->getType());

        // Store the value using the source type pointer.
        EmitStoreThroughLValue(RValue::get(CV), SrcLV);

        // Load the value using the destination type pointer.
        CV = EmitLoadOfScalar(DstLV, CurCap->getLocation());
      }
      CapturedVars.push_back(CV);
    } else {
      assert(CurCap->capturesVariable() && "Expected capture by reference.");
      CapturedVars.push_back(EmitLValue(*I).getAddress().emitRawPointer(*this));
    }
  }
}

static Address castValueFromUintptr(CodeGenFunction &CGF, SourceLocation Loc,
                                    QualType DstType, StringRef Name,
                                    LValue AddrLV) {
  ASTContext &Ctx = CGF.getContext();

  llvm::Value *CastedPtr = CGF.EmitScalarConversion(
      AddrLV.getAddress().emitRawPointer(CGF), Ctx.getUIntPtrType(),
      Ctx.getPointerType(DstType), Loc);
  // FIXME: should the pointee type (DstType) be passed?
  Address TmpAddr =
      CGF.MakeNaturalAlignAddrLValue(CastedPtr, DstType).getAddress();
  return TmpAddr;
}

static QualType getCanonicalParamType(ASTContext &C, QualType T) {
  if (T->isLValueReferenceType())
    return C.getLValueReferenceType(
        getCanonicalParamType(C, T.getNonReferenceType()),
        /*SpelledAsLValue=*/false);
  if (T->isPointerType())
    return C.getPointerType(getCanonicalParamType(C, T->getPointeeType()));
  if (const ArrayType *A = T->getAsArrayTypeUnsafe()) {
    if (const auto *VLA = dyn_cast<VariableArrayType>(A))
      return getCanonicalParamType(C, VLA->getElementType());
    if (!A->isVariablyModifiedType())
      return C.getCanonicalType(T);
  }
  return C.getCanonicalParamType(T);
}

namespace {
/// Contains required data for proper outlined function codegen.
struct FunctionOptions {
  /// Captured statement for which the function is generated.
  const CapturedStmt *S = nullptr;
  /// true if cast to/from  UIntPtr is required for variables captured by
  /// value.
  const bool UIntPtrCastRequired = true;
  /// true if only casted arguments must be registered as local args or VLA
  /// sizes.
  const bool RegisterCastedArgsOnly = false;
  /// Name of the generated function.
  const StringRef FunctionName;
  /// Location of the non-debug version of the outlined function.
  SourceLocation Loc;
  explicit FunctionOptions(const CapturedStmt *S, bool UIntPtrCastRequired,
                           bool RegisterCastedArgsOnly, StringRef FunctionName,
                           SourceLocation Loc)
      : S(S), UIntPtrCastRequired(UIntPtrCastRequired),
        RegisterCastedArgsOnly(UIntPtrCastRequired && RegisterCastedArgsOnly),
        FunctionName(FunctionName), Loc(Loc) {}
};
} // namespace

static llvm::Function *emitOutlinedFunctionPrologue(
    CodeGenFunction &CGF, FunctionArgList &Args,
    llvm::MapVector<const Decl *, std::pair<const VarDecl *, Address>>
        &LocalAddrs,
    llvm::DenseMap<const Decl *, std::pair<const Expr *, llvm::Value *>>
        &VLASizes,
    llvm::Value *&CXXThisValue, const FunctionOptions &FO) {
  const CapturedDecl *CD = FO.S->getCapturedDecl();
  const RecordDecl *RD = FO.S->getCapturedRecordDecl();
  assert(CD->hasBody() && "missing CapturedDecl body");

  CXXThisValue = nullptr;
  // Build the argument list.
  CodeGenModule &CGM = CGF.CGM;
  ASTContext &Ctx = CGM.getContext();
  FunctionArgList TargetArgs;
  Args.append(CD->param_begin(),
              std::next(CD->param_begin(), CD->getContextParamPosition()));
  TargetArgs.append(
      CD->param_begin(),
      std::next(CD->param_begin(), CD->getContextParamPosition()));
  auto I = FO.S->captures().begin();
  FunctionDecl *DebugFunctionDecl = nullptr;
  if (!FO.UIntPtrCastRequired) {
    FunctionProtoType::ExtProtoInfo EPI;
    QualType FunctionTy = Ctx.getFunctionType(Ctx.VoidTy, std::nullopt, EPI);
    DebugFunctionDecl = FunctionDecl::Create(
        Ctx, Ctx.getTranslationUnitDecl(), FO.S->getBeginLoc(),
        SourceLocation(), DeclarationName(), FunctionTy,
        Ctx.getTrivialTypeSourceInfo(FunctionTy), SC_Static,
        /*UsesFPIntrin=*/false, /*isInlineSpecified=*/false,
        /*hasWrittenPrototype=*/false);
  }
  for (const FieldDecl *FD : RD->fields()) {
    QualType ArgType = FD->getType();
    IdentifierInfo *II = nullptr;
    VarDecl *CapVar = nullptr;

    // If this is a capture by copy and the type is not a pointer, the outlined
    // function argument type should be uintptr and the value properly casted to
    // uintptr. This is necessary given that the runtime library is only able to
    // deal with pointers. We can pass in the same way the VLA type sizes to the
    // outlined function.
    if (FO.UIntPtrCastRequired &&
        ((I->capturesVariableByCopy() && !ArgType->isAnyPointerType()) ||
         I->capturesVariableArrayType()))
      ArgType = Ctx.getUIntPtrType();

    if (I->capturesVariable() || I->capturesVariableByCopy()) {
      CapVar = I->getCapturedVar();
      II = CapVar->getIdentifier();
    } else if (I->capturesThis()) {
      II = &Ctx.Idents.get("this");
    } else {
      assert(I->capturesVariableArrayType());
      II = &Ctx.Idents.get("vla");
    }
    if (ArgType->isVariablyModifiedType())
      ArgType = getCanonicalParamType(Ctx, ArgType);
    VarDecl *Arg;
    if (CapVar && (CapVar->getTLSKind() != clang::VarDecl::TLS_None)) {
      Arg = ImplicitParamDecl::Create(Ctx, /*DC=*/nullptr, FD->getLocation(),
                                      II, ArgType,
                                      ImplicitParamKind::ThreadPrivateVar);
    } else if (DebugFunctionDecl && (CapVar || I->capturesThis())) {
      Arg = ParmVarDecl::Create(
          Ctx, DebugFunctionDecl,
          CapVar ? CapVar->getBeginLoc() : FD->getBeginLoc(),
          CapVar ? CapVar->getLocation() : FD->getLocation(), II, ArgType,
          /*TInfo=*/nullptr, SC_None, /*DefArg=*/nullptr);
    } else {
      Arg = ImplicitParamDecl::Create(Ctx, /*DC=*/nullptr, FD->getLocation(),
                                      II, ArgType, ImplicitParamKind::Other);
    }
    Args.emplace_back(Arg);
    // Do not cast arguments if we emit function with non-original types.
    TargetArgs.emplace_back(
        FO.UIntPtrCastRequired
            ? Arg
            : CGM.getOpenMPRuntime().translateParameter(FD, Arg));
    ++I;
  }
  Args.append(std::next(CD->param_begin(), CD->getContextParamPosition() + 1),
              CD->param_end());
  TargetArgs.append(
      std::next(CD->param_begin(), CD->getContextParamPosition() + 1),
      CD->param_end());

  // Create the function declaration.
  const CGFunctionInfo &FuncInfo =
      CGM.getTypes().arrangeBuiltinFunctionDeclaration(Ctx.VoidTy, TargetArgs);
  llvm::FunctionType *FuncLLVMTy = CGM.getTypes().GetFunctionType(FuncInfo);

  auto *F =
      llvm::Function::Create(FuncLLVMTy, llvm::GlobalValue::InternalLinkage,
                             FO.FunctionName, &CGM.getModule());
  CGM.SetInternalFunctionAttributes(CD, F, FuncInfo);
  if (CD->isNothrow())
    F->setDoesNotThrow();
  F->setDoesNotRecurse();

  // Always inline the outlined function if optimizations are enabled.
  if (CGM.getCodeGenOpts().OptimizationLevel != 0) {
    F->removeFnAttr(llvm::Attribute::NoInline);
    F->addFnAttr(llvm::Attribute::AlwaysInline);
  }

  // Generate the function.
  CGF.StartFunction(CD, Ctx.VoidTy, F, FuncInfo, TargetArgs,
                    FO.UIntPtrCastRequired ? FO.Loc : FO.S->getBeginLoc(),
                    FO.UIntPtrCastRequired ? FO.Loc
                                           : CD->getBody()->getBeginLoc());
  unsigned Cnt = CD->getContextParamPosition();
  I = FO.S->captures().begin();
  for (const FieldDecl *FD : RD->fields()) {
    // Do not map arguments if we emit function with non-original types.
    Address LocalAddr(Address::invalid());
    if (!FO.UIntPtrCastRequired && Args[Cnt] != TargetArgs[Cnt]) {
      LocalAddr = CGM.getOpenMPRuntime().getParameterAddress(CGF, Args[Cnt],
                                                             TargetArgs[Cnt]);
    } else {
      LocalAddr = CGF.GetAddrOfLocalVar(Args[Cnt]);
    }
    // If we are capturing a pointer by copy we don't need to do anything, just
    // use the value that we get from the arguments.
    if (I->capturesVariableByCopy() && FD->getType()->isAnyPointerType()) {
      const VarDecl *CurVD = I->getCapturedVar();
      if (!FO.RegisterCastedArgsOnly)
        LocalAddrs.insert({Args[Cnt], {CurVD, LocalAddr}});
      ++Cnt;
      ++I;
      continue;
    }

    LValue ArgLVal = CGF.MakeAddrLValue(LocalAddr, Args[Cnt]->getType(),
                                        AlignmentSource::Decl);
    if (FD->hasCapturedVLAType()) {
      if (FO.UIntPtrCastRequired) {
        ArgLVal = CGF.MakeAddrLValue(
            castValueFromUintptr(CGF, I->getLocation(), FD->getType(),
                                 Args[Cnt]->getName(), ArgLVal),
            FD->getType(), AlignmentSource::Decl);
      }
      llvm::Value *ExprArg = CGF.EmitLoadOfScalar(ArgLVal, I->getLocation());
      const VariableArrayType *VAT = FD->getCapturedVLAType();
      VLASizes.try_emplace(Args[Cnt], VAT->getSizeExpr(), ExprArg);
    } else if (I->capturesVariable()) {
      const VarDecl *Var = I->getCapturedVar();
      QualType VarTy = Var->getType();
      Address ArgAddr = ArgLVal.getAddress();
      if (ArgLVal.getType()->isLValueReferenceType()) {
        ArgAddr = CGF.EmitLoadOfReference(ArgLVal);
      } else if (!VarTy->isVariablyModifiedType() || !VarTy->isPointerType()) {
        assert(ArgLVal.getType()->isPointerType());
        ArgAddr = CGF.EmitLoadOfPointer(
            ArgAddr, ArgLVal.getType()->castAs<PointerType>());
      }
      if (!FO.RegisterCastedArgsOnly) {
        LocalAddrs.insert(
            {Args[Cnt], {Var, ArgAddr.withAlignment(Ctx.getDeclAlign(Var))}});
      }
    } else if (I->capturesVariableByCopy()) {
      assert(!FD->getType()->isAnyPointerType() &&
             "Not expecting a captured pointer.");
      const VarDecl *Var = I->getCapturedVar();
      LocalAddrs.insert({Args[Cnt],
                         {Var, FO.UIntPtrCastRequired
                                   ? castValueFromUintptr(
                                         CGF, I->getLocation(), FD->getType(),
                                         Args[Cnt]->getName(), ArgLVal)
                                   : ArgLVal.getAddress()}});
    } else {
      // If 'this' is captured, load it into CXXThisValue.
      assert(I->capturesThis());
      CXXThisValue = CGF.EmitLoadOfScalar(ArgLVal, I->getLocation());
      LocalAddrs.insert({Args[Cnt], {nullptr, ArgLVal.getAddress()}});
    }
    ++Cnt;
    ++I;
  }

  return F;
}


void PrintCapturedStmt(const CapturedStmt *CS) {
  if (!CS) {
    llvm::errs() << "CapturedStmt is null.\n";
    return;
  }

  llvm::errs() << "CapturedStmt:\n";

  // 캡처된 변수 목록 출력
  // llvm::errs() << "Captured Variables:\n";
  for (const auto &Capture : CS->captures()) {
    if (Capture.capturesVariable()) {
      llvm::errs() << "Variable: " << Capture.getCapturedVar()->getName() << "\n";
    } else if (Capture.capturesThis()) {
      llvm::errs() << "Capture 'this' pointer\n";
    } else if (Capture.capturesVariableByCopy()) {
      llvm::errs() << "Variable by Copy: " << Capture.getCapturedVar()->getName() << "\n";
    } else {
      llvm::errs() << "Unknown capture kind\n";
    }
  }



  // 캡처된 문장의 본문 출력
  llvm::errs() << "Captured Body:\n";
  CS->printPretty(llvm::errs(), nullptr, PrintingPolicy(LangOptions()));
  llvm::errs() << "\n";
}

void printSingleStmt(const Stmt *S,  bool &found) {
    if (!S || found)
        return;

    // Print the current statement for debugging purposes
    S->dumpColor();

    // Mark that we have found and printed the node
    found = true;
}




void printMatrixHierarchically(const std::vector<std::vector<std::string>> &matrix, int currentLevel, int parentPid) {
    for (const auto &entry : matrix) {
        int level = std::stoi(entry[entry.size() - 3]);
        int pid = std::stoi(entry[entry.size() - 2]);
        int parent = std::stoi(entry[entry.size() - 1]);
        // std::cout << "level: " << level << " pid: " << pid << " parent: " << parent << std::endl;
        if (level == currentLevel && parent == parentPid && entry[0] != "Unknown") {
            // 현재 엔트리를 출력
            for (int i = 0; i < level; ++i) {
                std::cout << "  "; // 레벨에 따라 들여쓰기
            }
            for (size_t i = 0; i < entry.size() - 3; ++i) {
                std::cout << entry[i] << " ";
            }
            std::cout << std::endl;

            // 자식 엔트리를 재귀적으로 출력
            printMatrixHierarchically(matrix, currentLevel + 1, pid);
        }
    }
}


void traverseAndPrintSingleStmt(const Stmt *S, bool &found) {
    if (!S || found)
        return;

    // Visit the current node
    printSingleStmt(S, found);

    // Recursively visit all children of the current statement
    for (const Stmt *Child : S->children()) {
        traverseAndPrintSingleStmt(Child, found);
    }
}

tvm::tir::Stmt CreateTIRForLoop(const ForStmt *FS) {
    // Extract the loop variable, start, end, and increment
    tvm::tir::Var loop_var("i", tvm::DataType::Int(32)); // Assuming loop variable is "i"
    tvm::PrimExpr start = tvm::IntImm(tvm::DataType::Int(32), 0); // Assuming loop starts at 0
    tvm::PrimExpr end = tvm::IntImm(tvm::DataType::Int(32), 10); // Assuming loop ends at 10

    // Create the body of the loop
    tvm::tir::Stmt body = tvm::tir::Evaluate(tvm::IntImm(tvm::DataType::Int(32), 0)); // Placeholder for actual body
    // body = tvm::tir::LetStmt(loop_var, increment, body);
    // Create the For node using the constructor
    return tvm::tir::For(loop_var, start, end, tvm::tir::ForKind::kSerial, body);
}

class StructInfoManager {
private:
    std::vector<std::string> SaveStructNames;
    StructInfoManager() = default; // Private constructor to prevent instantiation
public:
    // Get the singleton instance
    static StructInfoManager& getInstance() {
        static StructInfoManager instance;
        return instance;
    }
    // Delete copy constructor and assignment operator
    StructInfoManager(const StructInfoManager&) = delete;
    StructInfoManager& operator=(const StructInfoManager&) = delete;
    // Access StructName
    void setStructName(const std::string& structName) {
        // if (std::find(SaveStructNames.begin(), SaveStructNames.end(), structName) == SaveStructNames.end()) {
            SaveStructNames.push_back(structName);
        // }
    }
    const std::vector<std::string>& getStructNames() const {
        return SaveStructNames;
    }
    // Clear StructName
    void clear() {
        SaveStructNames.clear();
    }
};

void SaveInputParamsToFile(tvm::runtime::Array<tvm::tir::Var> input_params, const tvm::runtime::Map<tvm::tir::Var, tvm::tir::Buffer>& buffers,  std::map<std::string, clang::QualType> VarTypeMap , const std::string& filename) {
    std::ofstream file;
    auto& Manager = StructInfoManager::getInstance();
    // EmitAutotuneOMPParallelDirectiveCallCount가 0이면 새 파일 생성, 그렇지 않으면 이어서 작성
    if (EmitAutotuneOMPParallelDirectiveCallCount == 0) {
        file.open(filename, std::ios::out); // 새로 생성 (기존 내용 덮어쓰기)
        if (file.is_open()) {
            std::cout << "File created: " << filename << std::endl;
        } else {
            std::cerr << "Failed to open file for writing." << std::endl;
            return;
        }
    } else {
        file.open(filename, std::ios::app); // 이어서 작성
        if (file.is_open()) {
            std::cout << "Appending to file: " << filename << std::endl;
        } else {
            std::cerr << "Failed to open file for appending." << std::endl;
            return;
        }
    }

    auto DataTypeToString = [](const tvm::runtime::DataType& dtype) -> std::string {
        std::ostringstream oss;
        switch (dtype.code()) {
            case kDLInt:    oss << "kDLInt"; break;
            case kDLUInt:   oss << "kDLUInt"; break;
            case kDLFloat:  oss << "kDLFloat"; break;
            default:        oss << "unknown"; break;
        }
        oss << dtype.bits();
        if (dtype.lanes() > 1) {
            oss << "x" << dtype.lanes();
        }
        return oss.str();
    };

    // 버퍼 맵을 순회하면서 변수 이름과 버퍼의 모양을 추출
    for (const auto& var : input_params) {
        if (buffers.find(var) != buffers.end()) {
            const auto& buffer = buffers[var];
            //print buffer type
            std::string var_name = var->name_hint;
            std::string shape_str = "{";
            std::string dtype_str = DataTypeToString(buffer->dtype);
            std::cout << "Variable Name: " << var_name << ", Shape: " << buffer->shape << ", Data Type: " << dtype_str << std::endl;
            const auto& structNames = Manager.getStructNames();
            if (!structNames.empty()) {
                for (const auto& structName : structNames) {
                    size_t pos = var_name.find(structName + "_");
                    if (pos != std::string::npos) {
                        var_name.replace(pos + structName.size(), 1, ".");
                        break;
                    }
                }
            }
            // Extract buffer shape information
            bool first = true;
            for (const auto& dim : buffer->shape) {
                if (!first) shape_str += ", ";
                shape_str += std::to_string(dim.as<tvm::IntImmNode>()->value);
                first = false;
            }
            shape_str += "}";
            std::cout << "shape_str: " << shape_str << std::endl;
            // Record variable name, shape, and data type to file
            file << "Fuction Name: main" << std::to_string(EmitAutotuneOMPParallelDirectiveCallCount)
                 << ", Variable Name: " << var_name 
                 << ", Shape: " << shape_str 
                 << ", Data Type: " << dtype_str 
                 << ", Buffer type: " << VarTypeMap[var_name].getAsString()
                 << std::endl;
        }
    }
    std::cout << "Input parameters saved to file: " << filename << std::endl;

    file.close();
}


class ReductionChecker : public tvm::tir::ExprFunctor<void(const tvm::PrimExpr&)> {
public:
    bool found;                          // 리덕션이 발견되었는지 여부
    const tvm::PrimExpr& lhs_expr;       // 검사할 LHS 표현식
    std::string target_op_type;  
    // 생성자: 검사할 LHS 표현식을 초기화
    ReductionChecker(const tvm::PrimExpr& lhs, std::string op_type)
        : found(false), lhs_expr(lhs), target_op_type(op_type) {}

    // operator() 오버라이드: 표현식을 방문
    void operator()(const tvm::PrimExpr& expr) {
        VisitExpr(expr);
    }

protected:
    // AddNode 방문자 오버라이드
    void VisitExpr_(const tvm::tir::AddNode* node) override {
        if (target_op_type == "Add") {
            CheckReduction(node->a);
            CheckReduction(node->b);
        }
    }

    // SubNode 방문자 오버라이드
    void VisitExpr_(const tvm::tir::SubNode* node) override {
        if (target_op_type == "Sub") {
            CheckReduction(node->a);
            CheckReduction(node->b);
        }
    }

    // MulNode 방문자 오버라이드
    void VisitExpr_(const tvm::tir::MulNode* node) override {
        if (target_op_type == "Mul") {
            CheckReduction(node->a);
            CheckReduction(node->b);
        }
    }

    // DivNode 방문자 오버라이드
    // void VisitExpr_(const tvm::tir::DivNode* node) override {
    //     CheckReduction(node->a);
    //     CheckReduction(node->b);
    // }

    // MinNode 방문자 오버라이드
    void VisitExpr_(const tvm::tir::MinNode* node) override {
        if (target_op_type == "Min") {
            CheckReduction(node->a);
            CheckReduction(node->b);
        }
    }

    // MaxNode 방문자 오버라이드
    void VisitExpr_(const tvm::tir::MaxNode* node) override {
        if (target_op_type == "Max") {
            CheckReduction(node->a);
            CheckReduction(node->b);
        }
    }




private:
//이부분 부터 수정, 같은데 찾지를 못함
    bool StructuralEqual(const tvm::PrimExpr& a, const tvm::PrimExpr& b) {
        if (a->dtype != b->dtype) return false;

        // VarNode
        else if (auto var_a = a.as<tvm::tir::VarNode>()) {
            auto var_b = b.as<tvm::tir::VarNode>();
            return var_a->name_hint == var_b->name_hint;
        }

        // BufferLoadNode
        else if (auto buf_a = a.as<tvm::tir::BufferLoadNode>()) {
            auto buf_b = b.as<tvm::tir::BufferLoadNode>();
            //print buffer load node
            return buf_a->buffer.same_as(buf_b->buffer) && 
                  StructuralEqual(buf_a->indices[0], buf_b->indices[0]); // 필요에 따라 확장
            
        }
        else if (auto interger_a = a.as<tvm::tir::IntImmNode>()) {
            auto interger_b = b.as<tvm::tir::IntImmNode>();
            return interger_a->value == interger_b->value;
        }
        else if (auto float_a = a.as<tvm::tir::FloatImmNode>()) {
            auto float_b = b.as<tvm::tir::FloatImmNode>();
            return float_a->value == float_b->value;
        }
        else if (auto cast_a = a.as<tvm::tir::CastNode>()) {
            auto cast_b = b.as<tvm::tir::CastNode>();
            return cast_a->dtype == cast_b->dtype && 
                  StructuralEqual(cast_a->value, cast_b->value);
        }
        // 기본 노드 타입 처리
        else {
            return false;
        }
    }


    // lhs_expr와 비교하여 리덕션 연산인지 확인하는 함수
    void CheckReduction(const tvm::PrimExpr& expr) {
        // LHS 표현식과 같은 표현식이 있는지 확인
        //expr이 declref나 arrayref인지 확인
        if (auto declref = expr.as<tvm::tir::VarNode>()) {
            std::cout << "CheckReduction: " << expr << "\n";
            std::cout << "lhs_expr: " << lhs_expr << "\n";
            if (StructuralEqual(expr, lhs_expr)) {
                std::cout << "Found Reduction\n";
                found = true;
            }
        } else if (auto arrayref = expr.as<tvm::tir::BufferLoadNode>()) {
            std::cout << "CheckReduction: " << expr << "\n";
            std::cout << "lhs_expr: " << lhs_expr << "\n";
            if (StructuralEqual(expr, lhs_expr)) {
                std::cout << "Found Reduction\n";
                found = true;
            }
        } else {
            // LHS 표현식과 다른 표현식이면 하위 표현식 방문
            VisitExpr(expr);
        }
    }
};



class BlockInitMutator : public tvm::tir::StmtMutator {
public:
    explicit BlockInitMutator(const std::map<std::string, tvm::tir::Stmt>& init_stmt_map, std::map<std::string, std::pair<std::vector<std::string>, std::vector<std::string>>>& axis_map, std::map<std::string, std::pair<tvm::tir::Var ,tvm::Range>>& range_map)
        : init_stmt_map_(init_stmt_map) , axis_map_(axis_map), range_map_(range_map){}
          tvm::tir::Stmt VisitStmt_(const tvm::tir::BlockRealizeNode* realize) override {
              // 기존 BlockRealizeNode 가져오기
              auto realize_node = tvm::GetRef<tvm::tir::BlockRealize>(realize);

              // BlockRealizeNode와 연관된 Block 가져오기
              auto block = realize_node->block.as<tvm::tir::BlockNode>();
              if (!block) {
                  LOG(FATAL) << "BlockRealize does not have a valid Block";
              }

              // 블록 이름 확인
              const std::string& block_name = block->name_hint;

              // "reduction_block:" 로 시작하는지 확인
              static const std::string kReductionPrefix = "reduction_block:";
              if (block_name.rfind(kReductionPrefix, 0) == 0) {
                  // "reduction_block:" 이후의 문자열 추출
                  std::string keys_string = block_name.substr(kReductionPrefix.size());
                  std::cout << "Keys String: " << keys_string << std::endl;

                  // 키들을 저장할 벡터
                  std::vector<std::string> keys;

                  // std::stringstream과 std::getline을 사용해 '|' 기준으로 분리
                  std::stringstream ss(keys_string);
                  std::string key;
                  while (std::getline(ss, key, '|')) {
                      // 공백 제거 (앞뒤 모두)
                      key.erase(0, key.find_first_not_of(" \t\n\r")); // 앞 공백 제거
                      key.erase(key.find_last_not_of(" \t\n\r") + 1); // 뒤 공백 제거
                      if (!key.empty()) {
                          keys.push_back(key);
                      }
                  }

                  for(const auto& key : keys) {
                      std::cout << "Key: " << key << std::endl;
                  }


                  // Block 수정
                  auto new_block = tvm::runtime::make_object<tvm::tir::BlockNode>(*block);
                  std::vector<tvm::tir::IterVar> iter_vars;
                  std::vector<tvm::PrimExpr> iter_values;
                  std::unordered_map<tvm::tir::Var, tvm::tir::IterVarType, tvm::ObjectPtrHash, tvm::ObjectPtrEqual> existing_vars;
                  std::unordered_set<tvm::tir::Var, tvm::ObjectPtrHash, tvm::ObjectPtrEqual> removed_vars;
                  // 필요한 초기화 구문 추가
                  for (const auto& key : keys) {
                      auto it = init_stmt_map_.find(key);
                      if (it != init_stmt_map_.end()) {
                          std::cout << "Init Stmt: " << it->second << std::endl;
                          if (new_block->init.defined()) {
                              new_block->init = tvm::tir::SeqStmt({new_block->init.value(), it->second});
                          } else {
                              new_block->init = it->second;
                          }
                      }

                      auto axis_it = axis_map_.find(key);
                      if (axis_it != axis_map_.end()) {
                          // Spatial axis
                          for (auto& axis_name : axis_it->second.first) {
                              auto metadata_it = range_map_.find(axis_name);
                              if (metadata_it == range_map_.end()) {
                                  LOG(FATAL) << "Spatial axis_name: " << axis_name << " not found in range_map_";
                              } else {
                                  auto var = metadata_it->second.first;

                                  // 이미 제거된 변수인지 확인
                                  if (removed_vars.count(var) > 0) {
                                      continue; // 제거된 변수는 처리하지 않음
                                  }

                                  // 기존 변수에 있는지 확인
                                  auto existing_it = existing_vars.find(var);
                                  if (existing_it != existing_vars.end()) {
                                      // 타입이 같은 경우 아무 작업도 하지 않음
                                      if (existing_it->second == tvm::tir::IterVarType::kDataPar) {
                                          continue; // 같은 타입으로 이미 추가됨
                                      }
                                      iter_vars.erase(std::remove_if(iter_vars.begin(), iter_vars.end(),[&var](const tvm::tir::IterVar& iter_var) {return tvm::runtime::ObjectPtrEqual()(iter_var->var, var);}),iter_vars.end());
                                      iter_values.erase(std::remove_if(iter_values.begin(), iter_values.end(),[&var](const tvm::PrimExpr& expr) {return tvm::runtime::ObjectPtrEqual()(expr, var);}),iter_values.end());
                                      // 타입이 다르면 제거하고 앞으로 추가하지 않음
                                      existing_vars.erase(existing_it); // existing_vars에서 제거
                                      removed_vars.insert(var);         // 제거된 변수로 추가
                                      continue;
                                  }

                                  // 새 IterVar 추가
                                  auto iter_var_node = tvm::runtime::make_object<tvm::tir::IterVarNode>();
                                  iter_var_node->var = var;
                                  iter_var_node->dom = metadata_it->second.second;
                                  iter_var_node->iter_type = tvm::tir::IterVarType::kDataPar;
                                  iter_vars.push_back(tvm::tir::IterVar(iter_var_node));
                                  iter_values.push_back(var);

                                  // 기존 변수에 추가
                                  existing_vars[var] = tvm::tir::IterVarType::kDataPar;
                              }
                          }

                          // Reduction axis
                          for (auto& axis_name : axis_it->second.second) {
                              auto metadata_it = range_map_.find(axis_name);
                              if (metadata_it == range_map_.end()) {
                                  LOG(FATAL) << "Reduction axis_name: " << axis_name << " not found in range_map_";
                              } else {
                                  auto var = metadata_it->second.first;

                                  // 이미 제거된 변수인지 확인
                                  if (removed_vars.count(var) > 0) {
                                      continue; // 제거된 변수는 처리하지 않음
                                  }

                                  // 기존 변수에 있는지 확인
                                  auto existing_it = existing_vars.find(var);
                                  if (existing_it != existing_vars.end()) {
                                      // 타입이 같은 경우 아무 작업도 하지 않음
                                      if (existing_it->second == tvm::tir::IterVarType::kCommReduce) {
                                          continue; // 같은 타입으로 이미 추가됨
                                      }
                                      iter_vars.erase(std::remove_if(iter_vars.begin(), iter_vars.end(),[&var](const tvm::tir::IterVar& iter_var) {return tvm::runtime::ObjectPtrEqual()(iter_var->var, var);}),iter_vars.end());
                                      iter_values.erase(std::remove_if(iter_values.begin(), iter_values.end(),[&var](const tvm::PrimExpr& expr) {return tvm::runtime::ObjectPtrEqual()(expr, var);}),iter_values.end());
                                      // 타입이 다르면 제거하고 앞으로 추가하지 않음
                                      existing_vars.erase(existing_it); // existing_vars에서 제거
                                      removed_vars.insert(var);         // 제거된 변수로 추가
                                      continue;
                                  }

                                  // 새 IterVar 추가
                                  auto iter_var_node = tvm::runtime::make_object<tvm::tir::IterVarNode>();
                                  iter_var_node->var = var;
                                  iter_var_node->dom = metadata_it->second.second;
                                  iter_var_node->iter_type = tvm::tir::IterVarType::kCommReduce;
                                  iter_vars.push_back(tvm::tir::IterVar(iter_var_node));
                                  iter_values.push_back(var);

                                  // 기존 변수에 추가
                                  existing_vars[var] = tvm::tir::IterVarType::kCommReduce;
                              }
                          }
                      } else {
                          LOG(FATAL) << "Key: " << key << " not found in axis_map_";
                      }
                  }
                  // 모든 키 처리 후 결과 반환
                //   if (iter_vars.empty()) {
                //       LOG(FATAL) << "IterVars is empty for all block keys.";
                //   }

                  new_block->iter_vars = iter_vars;

                  // 새 BlockRealizeNode 생성
                  auto new_realize = tvm::runtime::make_object<tvm::tir::BlockRealizeNode>();
                  new_realize->iter_values = iter_values;
                  new_realize->predicate = realize_node->predicate; // 기존의 predicate 유지
                  new_realize->block = tvm::tir::Block(new_block);

                  return tvm::tir::BlockRealize(new_realize);
              }

              // 기본 처리
              return tvm::tir::StmtMutator::VisitStmt_(realize);
          }
private:
    const std::map<std::string, tvm::tir::Stmt>& init_stmt_map_;
    const std::map<std::string, std::pair<std::vector<std::string>, std::vector<std::string>>>& axis_map_;
    const std::map<std::string, std::pair<tvm::tir::Var ,tvm::Range>>& range_map_;
};



// Function to check if a PrimExpr contains array access with variables in IndexVarMap
bool HasArrayAccessWithIndexVar(const tvm::PrimExpr& expr, const std::map<std::string, tvm::tir::Var>& index_var_map) {
    bool found_array_access = false;

    // Visitor function to traverse the AST
    auto visitor = [&found_array_access, &index_var_map](const tvm::ObjectRef& node) {
        if (const auto* buffer_load = node.as<tvm::tir::BufferLoadNode>()) {
            // Check indices of BufferLoad
            for (const auto& index : buffer_load->indices) {
                if (const auto* var_node = index.as<tvm::tir::VarNode>()) {
                    if (index_var_map.find(var_node->name_hint) != index_var_map.end()) {
                        found_array_access = true;
                        return;
                    }
                }
            }
        } 
    };

    // Use PostOrderVisit to traverse the expression
    tvm::tir::PostOrderVisit(expr, visitor);

    return found_array_access;
}




using ExprOrStmt = std::variant<tvm::PrimExpr, tvm::tir::Stmt>; 

class TIRGeneratingVisitor : public ConstStmtVisitor<TIRGeneratingVisitor, ExprOrStmt> {
public:

    ExprOrStmt VisitIntegerLiteral(const IntegerLiteral *IL) {
        int value = IL->getValue().getSExtValue(); // 정수 값 추출
        return tvm::IntImm(tvm::DataType::Int(32), value); // 32비트 정수 리터럴 생성
    }

    
    ExprOrStmt VisitFloatingLiteral(const FloatingLiteral *FL) {
        // type확인 double인지 float인지
        llvm::errs() << "FloatingLiteral: " ;
        
        if (FL->getType()->isSpecificBuiltinType(clang::BuiltinType::Double)) {
            double value = FL->getValue().convertToDouble(); // 부동소수점 값 추출
            return tvm::FloatImm(tvm::DataType::Float(64), value); // 64비트 부동소수점 리터럴 생성
        }
        else if (FL->getType()->isSpecificBuiltinType(clang::BuiltinType::Float)) {
          double value = FL->getValue().convertToDouble(); // 부동소수점 값 추출  
          return tvm::FloatImm(tvm::DataType::Float(32), value); // 32비트 부동소수점 리터럴 생성
        }
    }
    
    ExprOrStmt VisitCXXBoolLiteralExpr(const CXXBoolLiteralExpr *BLE) {
        bool value = BLE->getValue(); // 부울 값 추출
        if (value)
            return tvm::IntImm(tvm::DataType::UInt(32), 1); // 참 리터럴 생성
        else
            return tvm::IntImm(tvm::DataType::UInt(32), 0); // 거짓 리터럴 생성
    }

    ExprOrStmt VisitAttributedStmt(const AttributedStmt *AS) {
        return Visit(AS->getSubStmt());
    }

    ExprOrStmt VisitDeclRefExpr(const DeclRefExpr *DRE) {
        std::string varName = DRE->getDecl()->getNameAsString();

        // VarMap에서 변수 검색
        auto varIt = BufferMap.find(varName);
        if (varIt != BufferMap.end()) {
            tvm::tir::Buffer buffer = varIt->second;

            if (buffer->shape.size() == 1) {
                if (const tvm::tir::IntImmNode* size = buffer->shape[0].as<tvm::tir::IntImmNode>()) {
                    if (size->value == 1) {
                        return tvm::tir::BufferLoad(buffer, {0});
                    }
                }
            }
            // 크기가 1보다 크면 buffer->data 반환
            std::cout << "BufferLoad data: " << buffer->data << std::endl;
            return buffer->data;
          
        }else{
            auto IndexVarIt = IndexVarMap.find(varName);
            if(IndexVarIt != IndexVarMap.end()){
                std::cout << "IndexVarIt: " << IndexVarIt->second << std::endl;
                return IndexVarIt->second;
            }
      
            else{
                std::cout << "Variable with name " << varName << " not found" << std::endl;
                tvm::DataType dtype = DRE->getType()->isIntegerType() ? tvm::DataType::Int(32) : tvm::DataType::Float(32);
                tvm::tir::Var var(varName,dtype);
                input_param_tmp[varName] = var;
                tvm::tir::Buffer buffer = tvm::tir::decl_buffer({1}, dtype, varName);
                input_param_buffer_tmp[var] = buffer;
                BufferMap[varName] = buffer;
                change_var[var] = false;
                return tvm::tir::BufferLoad(buffer, {0});


                
            }
        }
        
        // 변수를 찾지 못했을 경우 예외 발생
        throw std::runtime_error("Variable with name " + varName + " not found");
    }


    ExprOrStmt VisitCallExpr(const CallExpr *CE) {
      // 함수 이름 추출
      const FunctionDecl *FD = CE->getDirectCallee();
      std::string funcName = FD->getNameAsString();
      llvm::errs() << "CallExpr: " << funcName << "\n";

      // 함수의 반환 타입 추출
      tvm::DataType dtype;
      //print FD type
      clang::QualType returnType = FD->getReturnType();

      // 반환 타입에 대한 정보 출력 (디버깅 목적)
      returnType.dump();

      // 먼저 ElaboratedType을 확인하여 실제 타입으로 접근
      const clang::Type* typePtr = returnType.getTypePtr();
      while (true) {
        // ElaboratedType 처리
        if (const clang::ElaboratedType* elaboratedType = llvm::dyn_cast<clang::ElaboratedType>(typePtr)) {
            typePtr = elaboratedType->getNamedType().getTypePtr();
            continue;  // 다시 루프를 돌며 다음 타입을 확인
        }

        // TypedefType 처리
        if (const clang::TypedefType* typedefType = llvm::dyn_cast<clang::TypedefType>(typePtr)) {
            typePtr = typedefType->getDecl()->getUnderlyingType().getTypePtr();
            continue;  // 다시 루프를 돌며 다음 타입을 확인
        }

        // 더 이상 ElaboratedType 또는 TypedefType이 아니면 벡터 타입 또는 스칼라 타입을 확인
        break;
      }

      // VectorType을 처리하는 로직 추가
      if (const clang::VectorType* vecType = llvm::dyn_cast<clang::VectorType>(typePtr)) {
          // 벡터 타입의 기본 요소 타입 (예: float, int)
          clang::QualType elementType = vecType->getElementType();
          
          // 벡터의 크기 (길이)
          unsigned vectorLength = vecType->getNumElements();
          
          if (elementType->isDoubleType()){
              dtype = tvm::DataType::Float(64, vectorLength);  // double 타입일 경우
          }
          else if (elementType->isFloatingType()) {
              dtype = tvm::DataType::Float(32, vectorLength);  // float 타입일 경우
          } else if (elementType->isIntegerType()) {
              dtype = tvm::DataType::Int(32, vectorLength);  // int 타입일 경우
          } else {
              llvm::errs() << "Unsupported vector element type\n";
          }
          dtype = tvm::DataType::Handle();
      }
  
      else if (typePtr->isIntegerType()) {
          dtype = tvm::DataType::Int(32);  // int 타입일 경우
      } 
      else if (typePtr->isDoubleType()) {
          dtype = tvm::DataType::Float(64);  // double 타입일 경우
      }
      else if (typePtr->isFloatingType()) {
          dtype = tvm::DataType::Float(32);  // float 타입일 경우
      } 
      else {
          //void
          dtype = tvm::DataType::Void();
          // llvm::errs() << "Unsupported return type\n";
      }

      // 함수 인자 추출 및 TIR 표현식으로 변환
      tvm::Array<tvm::PrimExpr> args;  // std::vector 대신 tvm::Array 사용
      for (const clang::Expr *arg : CE->arguments()) {
          arg->dump();
          args.push_back(std::get<tvm::PrimExpr>(Visit_Stmt(arg)));  // Visit_Stmt을 통해 각 인자를 TIR 표현식으로 변환
      }

      static const std::unordered_map<std::string, tvm::Op> math_funcs = {
          {"sqrt", tvm::Op::Get("tir.sqrt")},
          {"exp", tvm::Op::Get("tir.exp")},
          {"log", tvm::Op::Get("tir.log")},
          {"sin", tvm::Op::Get("tir.sin")},
          {"cos", tvm::Op::Get("tir.cos")},
          {"tan", tvm::Op::Get("tir.tan")},
          {"asin", tvm::Op::Get("tir.asin")},
          {"acos", tvm::Op::Get("tir.acos")},
          {"atan", tvm::Op::Get("tir.atan")},
          {"sinh", tvm::Op::Get("tir.sinh")},
          {"cosh", tvm::Op::Get("tir.cosh")},
          {"tanh", tvm::Op::Get("tir.tanh")}
      };

      if (math_funcs.find(funcName) != math_funcs.end() && args.size() == 1) {
          // TVM 내장 수학 함수로 변환
          tvm::PrimExpr math_expr = tvm::tir::Call(dtype, math_funcs.at(funcName), args);
          std::cout << math_expr << std::endl;
          return math_expr;
      }
      

      // TVM에서 외부 함수를 호출하기 위해 GlobalVar 사용
      // tvm::GlobalVar func_var = tvm::GlobalVar(funcName);

      // CallNode 생성
      // tvm::PrimExpr call_node = tvm::tir::Call(dtype, func_var, args);
      // tvm::PrimExpr call_node = tvm::tir::Call(dtype, func_var, args, "call_extern");
      args.insert(args.begin(), tvm::tir::StringImm(funcName));
      tvm::PrimExpr call_node = tvm::tir::Call(dtype, tvm::Op::Get("tir.call_extern"), args);
      
      //print call_node
      std::cout << call_node << std::endl;
      if ( dtype == tvm::DataType::Void()){
        //wrap in stmt
        tvm::tir::Stmt stmt = tvm::tir::Evaluate(call_node);
        return stmt;
      }
      else{
        return call_node;
      }

  }

    ExprOrStmt VisitUnaryOperator(const UnaryOperator *UO){
      tvm::PrimExpr operand = std::get<tvm::PrimExpr>(Visit_Stmt(UO->getSubExpr()));
      switch (UO->getOpcode()) {
        case UO_Plus:
          return operand;
        case UO_Minus:
          if (operand.dtype().is_int()) {
            return tvm::tir::Sub(tvm::IntImm(operand.dtype(), 0), operand);
          } else if (operand.dtype().is_float()) {
            return tvm::tir::Sub(tvm::FloatImm(operand.dtype(), 0.0), operand);
          }
        case UO_LNot:
          return tvm::tir::Not(operand);
        case UO_AddrOf:
          return operand;
        default:
          llvm::errs() << "Unsupported unary operator.\n";
          return tvm::tir::Evaluate(tvm::IntImm(tvm::DataType::Int(32), 0));
      }
    }
     

    void PrintShape(const std::vector<tvm::PrimExpr>& shape) {
        std::cout << "shape: [";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (const auto* intImm = shape[i].as<tvm::IntImmNode>()) {
                std::cout << intImm->value;
            } else {
                std::cout << "Dynamic";
            }
            if (i < shape.size() - 1) {
                std::cout << ", ";
            }
        }
        std::cout << "]" << std::endl;
    }

    ExprOrStmt VisitDeclStmt(const clang::DeclStmt *DS) {
        // if (const VarDecl *VD = dyn_cast<const VarDecl>(DS->getSingleDecl())) {
        for (const clang::Decl *decl : DS->decls()) {
          // 각 선언을 VarDecl로 캐스팅 시도
          if (const clang::VarDecl *VD = clang::dyn_cast<clang::VarDecl>(decl)) {
              std::string varName = VD->getNameAsString();

              //index var인지 확인
              if (IndexVarMap.find(varName) != IndexVarMap.end()) {
                  // input_param_tmp에서 삭제
                  for (auto it = input_param_tmp.begin(); it != input_param_tmp.end(); ) {
                      if (it->first == varName) {
                          it = input_param_tmp.erase(it); // 요소를 제거하고, 다음 iterator를 반환
                      } else {
                          ++it; // 다음 요소로 이동
                      }
                  }
                  // reduction 
                  for (auto& [key, vec] : ReductionInitLoc) {
                      //check if key have for_count after ":"
                      if (key.find(":") != std::string::npos) {
                          // ":" 이후의 문자열 추출
                          std::string key_for_count = key.substr(key.find(":") + 1);
                          // 추출한 문자열이 for_count와 같은지 확인
                          if (key_for_count == std::to_string(for_count)) {
                              vec.pop_back();
                          }
                      }
                  }
                  return tvm::tir::Evaluate(0);
              }

              // 데이터 타입 추출 및 버퍼 생성
              tvm::DataType dtype;
              clang::QualType qualType = VD->getType();
              tvm::tir::Buffer buffer;
              
              // 정수 및 부동소수 타입
              std::cout << "VarName: " << varName << std::endl;
              // print qualType
              qualType.dump();
    

              if (qualType->isIntegerType()) {
                  if (qualType.isConstQualified()) {
                    IndexVarMap[varName] = tvm::tir::Var(varName, tvm::DataType::Int(32));
                    if (VD->hasInit()) {
                      //let
                      tvm::PrimExpr initExpr = std::get<tvm::PrimExpr>(Visit_Stmt(VD->getInit()));
                      tvm::tir::Stmt let = tvm::tir::LetStmt(IndexVarMap[varName], initExpr, tvm::tir::Evaluate(0));
                      std::cout << "Let: " << let << std::endl;
                      return let;
                    }
                  }
                  dtype = tvm::DataType::Int(32);
                  buffer = tvm::tir::decl_buffer({1}, dtype, varName);
              } else if (qualType->isDoubleType()) {
                  if (qualType.isConstQualified()) {
                    IndexVarMap[varName] = tvm::tir::Var(varName, tvm::DataType::Float(64));
                    if (VD->hasInit()) {
                      //let
                      tvm::PrimExpr initExpr = std::get<tvm::PrimExpr>(Visit_Stmt(VD->getInit()));
                      return tvm::tir::LetStmt(IndexVarMap[varName], initExpr, tvm::tir::Evaluate(0));
                    }
                  }
                  dtype = tvm::DataType::Float(64);
                  buffer = tvm::tir::decl_buffer({1}, dtype, varName);
              } else if (qualType->isFloatingType()) {
                  if (qualType.isConstQualified()) {
                    IndexVarMap[varName] = tvm::tir::Var(varName, tvm::DataType::Float(32));
                    if (VD->hasInit()) {
                      //let
                      tvm::PrimExpr initExpr = std::get<tvm::PrimExpr>(Visit_Stmt(VD->getInit()));
                      return tvm::tir::LetStmt(IndexVarMap[varName], initExpr, tvm::tir::Evaluate(0));
                    }
                  }
                  dtype = tvm::DataType::Float(32);
                  buffer = tvm::tir::decl_buffer({1}, dtype, varName);
              }
              // 배열 타입
              else if (qualType->isArrayType()) {
                  std::vector<tvm::PrimExpr> shape = GetShape(qualType);
                  auto elementType = clang::QualType(qualType->getArrayElementTypeNoTypeQual(), 0);
                  while (elementType->isArrayType()) {
                      elementType = clang::QualType(elementType->getArrayElementTypeNoTypeQual(),0); 
                  }
                  dtype = GetDataType(elementType);
                  buffer = tvm::tir::decl_buffer(shape, dtype, varName);
              }
              // 벡터 타입
              else if (qualType->isVectorType()) {
                  const clang::VectorType *vecType = qualType->getAs<clang::VectorType>();
                  if (vecType) {
                      std::vector<tvm::PrimExpr> shape = {tvm::IntImm(tvm::DataType::Int(32), vecType->getNumElements())};

                      // 벡터의 요소 타입을 가져오기
                      auto elementType = vecType->getElementType();
                      dtype = GetDataType(elementType);

                      std::cout << "dtype: " << dtype << std::endl;
                      PrintShape(shape);

                      buffer = tvm::tir::decl_buffer(shape, dtype, varName);
                  }
              }
              // 포인터 타입
              else if (qualType->isPointerType()) {
                  if (!VD->hasInit()) {
                    clang::QualType pointeeType = qualType->getPointeeType();
                    if (pointeeType->isPointerType()) {
                        tvm::tir::Var m("m", tvm::DataType::Int(32));
                        tvm::tir::Var n("n", tvm::DataType::Int(32));

                        // std::vector<tvm::PrimExpr> doublePointerShape = {tvm::tir::Any(), tvm::tir::Any()};
                        std::vector<tvm::PrimExpr> doublePointerShape = {m, n};
                        clang::QualType innerPointeeType = pointeeType->getPointeeType();
                        dtype = GetDataType(innerPointeeType);
                        std::cout << "dtype: " << dtype << std::endl;
                        
                        // 이중 포인터용 버퍼 선언
                        buffer = tvm::tir::decl_buffer(doublePointerShape, dtype, varName);
                    } 
                    else{
                        tvm::tir::Var m("m", tvm::DataType::Int(32));
                        std::vector<tvm::PrimExpr> PointerShape = {m};
                        // shape.push_back(tvm::tir::Any());
                        dtype = GetDataType(qualType->getPointeeType());
                        buffer = tvm::tir::decl_buffer(PointerShape, dtype, varName);
                        std::cout << "dtype: " << dtype << std::endl;
                    }
                  }
                  // 단일 포인터 처리
                  else {
                      std::cout << "VarName: " << varName << std::endl;
                      tvm::DataType dtype = GetDataType( qualType->getPointeeType());
                      std::cout << "dtype: " << dtype << std::endl;
                      VD->getInit()->dump();
  
                      if (auto *arrayExpr = clang::dyn_cast<clang::ArraySubscriptExpr>(VD->getInit()->IgnoreImplicit())) {
                        // 배열 뷰를 참조할 인덱스를 추출
                      
                        std::cout << "is view pointer" << std::endl;
                        auto *baseExpr = arrayExpr->getBase()->IgnoreImplicit();
                        auto *indexExpr = arrayExpr->getIdx()->IgnoreImplicit();
                        baseExpr->dumpColor();
                        indexExpr->dumpColor();
                        // baseExpr이 배열임을 확인
                        if (auto *baseArrayDecl = clang::dyn_cast<clang::DeclRefExpr>(baseExpr)) {
                        // clang::QualType baseType = baseArrayDecl->getType();

                        // // (1) indexExpr 에 해당하는 row 인덱스를 Var 로 가져오기
                        // auto *IndexVarDecl = clang::dyn_cast<clang::DeclRefExpr>(indexExpr);
                        // tvm::tir::Var rowIndex = IndexVarMap[IndexVarDecl->getDecl()->getNameAsString()];

                        // // (2) 소스 버퍼: matrixValues (2차원으로 가정)
                        // tvm::tir::Buffer sourceBuffer = BufferMap[baseArrayDecl->getDecl()->getNameAsString()];

                        // // (3) 새로이 만들 cur_vals(=curValsBuffer)의 handle 변수(포인터용)
                        // //     예: double* cur_vals;
                        // tvm::tir::Var curValsVar(varName + "_handle", tvm::DataType::Handle());

                        // // (4) &sourceBuffer[rowIndex, 0] 에 해당하는 PrimExpr
                        // //     즉 (double*)&matrixValues[rowIndex][0]
                        // tvm::PrimExpr handleExpr = tvm::tir::Call(
                        //     tvm::DataType::Handle(),
                        //     tvm::tir::builtin::address_of(),
                        //     {tvm::tir::BufferLoad(sourceBuffer, {rowIndex, 0})}  // 첫 번째 원소의 주소
                        // );

                        // // (5) pointeeType 에 맞춰 shape 가져오기. 예: (1, num_cols) 혹은 (num_cols) 등
                        // std::vector<tvm::PrimExpr> shape_pointer = GetShape(pointeeType);
                        // // 예를 들어 shape_pointer[0] == num_cols 라고 가정

                        // // (6) 새로이 만들 버퍼 curValsBuffer 선언. 예: float*, double* 등등
                        // tvm::tir::Buffer curValsBuffer = tvm::tir::decl_buffer(
                        //     shape_pointer,      // 예: {num_cols}
                        //     dtype,              // 예: float32, float64
                        //     varName             // 버퍼 이름: "cur_vals" 등
                        // );

                        // // (7) bufferObjectRef 로 변환
                        // auto bufferObjectRef = tvm::runtime::Downcast<tvm::ObjectRef>(curValsBuffer);

                        // // (8) "buffer_bind_scope" 로 AttrStmt 를 만든다.
                        // //     Python 으로 치면 아래와 유사:
                        // //       let curValsVar = &matrixValues[rowIndex][0]
                        // //       attr [curValsBuffer] "buffer_bind_scope" = curValsVar {
                        // //           // body...
                        // //       }
                        // //
                        // //     여기서는 body 로 간단히 Evaluate(0) 를 씀
                        // tvm::tir::Stmt bufferBindStmt = tvm::tir::AttrStmt(
                        //     bufferObjectRef,          // 어떤 버퍼에?
                        //     "buffer_bind_scope",      // 어떤 속성으로?
                        //     curValsVar,               // 무엇과 bind?
                        //     tvm::tir::Evaluate(0)     // AttrStmt 안의 body
                        // );

                        // // (9) LetStmt 로 curValsVar 에 handleExpr 할당 후,
                        // //     AttrStmt(...) 를 body 로 둔 하나의 TIR Stmt 로 만든다.
                        // tvm::tir::Stmt finalStmt = tvm::tir::LetStmt(
                        //     curValsVar,        // Handle 변수 이름
                        //     handleExpr,        // &sourceBuffer[rowIndex][0]
                        //     bufferBindStmt     // LetStmt 의 body
                        // );

                        // // (10) 최종 반환
                        // return finalStmt;
                            clang::QualType baseType = baseArrayDecl->getType();

                            // (1) indexExpr 에 해당하는 row 인덱스를 Var 로 가져오기
                            auto *IndexVarDecl = clang::dyn_cast<clang::DeclRefExpr>(indexExpr);
                            tvm::tir::Var rowIndex = IndexVarMap[IndexVarDecl->getDecl()->getNameAsString()];

                            // (2) 소스 버퍼: matrixValues (2차원으로 가정)
                            tvm::tir::Buffer sourceBuffer = BufferMap[baseArrayDecl->getDecl()->getNameAsString()];

                            // (3) pointeeType 에 맞춰 shape 구하기
                            //     예: pointeeType 이 double* 라면 shape = {num_cols} 등
                            std::vector<tvm::PrimExpr> shape_pointer = GetShape(baseType);
                            // 일단 shape_pointer[0]가 열 크기(예: num_cols)라고 가정
                            // dtype 은 질문에서 이미 정해진 double (Float(64)) 등

                            // (4) 새로이 만들 버퍼 curValsBuffer 선언 (match_buffer 에서 "view" 로 쓰일 버퍼)
  
                            buffer = tvm::tir::decl_buffer(
                                {shape_pointer[1]},  // 예: {num_cols}
                                dtype,          // 예: tvm::DataType::Float(64)
                                varName         // 예: "cur_vals"
                            );


                            // tvm::tir::Var buffer_var(varName, tvm::PointerType(tvm::PrimType(dtype), ""), tvm::Span());
                          //   tvm::tir::Buffer buffer = tvm::tir::Buffer(
                          //   /* data           = */ buffer_var,
                          //   /* dtype          = */ dtype,   // float64
                          //   /* shape          = */ {shape_pointer[1]},                 // Array<PrimExpr>
                          //   /* strides        = */ tvm::Array<tvm::PrimExpr>(),               // Array<PrimExpr>
                          //   /* elem_offset    = */ tvm::PrimExpr(),                // PrimExpr
                          //   /* name           = */ varName,
                          //   /* data_alignment = */ 0,
                          //   /* offset_factor  = */ 1,
                          //   /* buffer_type    = */ tvm::tir::BufferType::kDefault, 
                          //                          {}, 
                          //                          tvm::Span()
                          // );

                            // (5) 매칭할 영역 (sourceBuffer[rowIndex, 0..shape_pointer[0]] 등)
                            //     2D 버퍼에서 rowIndex번째 row, 열 0부터 extent=shape_pointer[0] 범위
                            //     => i-th row, 0 <= col < shape_pointer[0]
                            tvm::Array<tvm::Range> region{
                                tvm::Range::FromMinExtent(rowIndex, 1),  // rowIndex..rowIndex+1
                                tvm::Range::FromMinExtent(0, shape_pointer[1])
                            };
                            tvm::tir::BufferRegion sourceRegion(sourceBuffer, region);

                            // (6) 진짜 MatchBufferRegion 생성: T.match_buffer(curValsBuffer, sourceRegion)
                            tvm::tir::MatchBufferRegion matchCurVals(buffer, sourceRegion);
                     
                            //print matchCurVals
                            std::cout << "MatchBufferRegion: " << matchCurVals << std::endl;
                            PointerInitMap[for_count].push_back(matchCurVals);
                            // std::cout << matchCurVals << std::endl;
                            BufferMap[varName] = buffer;
                            return tvm::tir::Evaluate(0);


                                                    
                        }
                      } else if (auto *DeclRef = clang::dyn_cast<clang::DeclRefExpr>(VD->getInit()->IgnoreImplicit())) {
                          // 일반적인 단일 포인터 버퍼 처리
                          
                          // VD->getInit()->IgnoreImplicit()->getType().dump();

                          // qualtype in VD->getInit() is PointerType
                          // clang::QualType pointeeType = DeclRef->getType();
                          std::vector<tvm::PrimExpr> shape = GetShape(DeclRef->getType());
                          buffer = tvm::tir::decl_buffer(shape, dtype, varName);

                          tvm::Array<tvm::Range> region{
                              tvm::Range::FromMinExtent(0, shape[0])
                          };
                          tvm::tir::Buffer sourceBuffer = BufferMap[DeclRef->getDecl()->getNameAsString()];
                          tvm::tir::BufferRegion sourceRegion(sourceBuffer, region);
                          tvm::tir::MatchBufferRegion matchCurVals(buffer, sourceRegion);
                          PointerInitMap[for_count].push_back(matchCurVals);
                          BufferMap[varName] = buffer;
                          return tvm::tir::Evaluate(0);

                      }
                  }
              } else {
                  // 처리할 수 없는 타입일 경우 기본 반환
                  llvm::outs() << "Unsupported type for VarDecl: " << varName << "\n";
                  return tvm::tir::Evaluate(0);
              }

              // 버퍼를 VarMap에 저장
              BufferMap[varName] = buffer;
              
              std::cout << "buffer->data: " << buffer->data << std::endl;
              std::cout << "buffer->shape: " << buffer->shape << std::endl;
              std::cout << "buffer->dtype: " << buffer->dtype << std::endl;

              //buffer memory allocation
              tvm::tir::Stmt allocate = tvm::tir::Allocate(
                      buffer->data,  // Buffer의 데이터
                      buffer->dtype,         // 데이터 타입
                      buffer->shape,         // 할당된 shape
                      tvm::tir::const_true(),  // 조건문 (true)
                      tvm::tir::Evaluate(0)   // 초기화 표현식
              );
              alloc_stmts.push_back(allocate);
              alloc_buffers_array.push_back(buffer);
              
              // 초기화 식 처리   
              tvm::PrimExpr initExpr;
              if (VD->hasInit()) {
                  initExpr = std::get<tvm::PrimExpr>(Visit_Stmt(VD->getInit()));
                  // tvm::tir::Var var = tvm::tir::Var(varName, tvm::DataType::Handle());
                  if (qualType->isArrayType() || qualType->isVectorType()) {
                      return tvm::tir::BufferStore(buffer, initExpr, {0});
                      // return tvm::tir::SeqStmt({allocate, tvm::tir::BufferStore(buffer, initExpr, {0})});
                  } else if (qualType->isPointerType()) {
                      // return tvm::tir::BufferStore(buffer, initExpr, {0});
                      return tvm::tir::Evaluate(0);
                  } else {
                      return tvm::tir::BufferStore(buffer, initExpr, {0});
                      // return tvm::tir::SeqStmt({allocate, tvm::tir::BufferStore(buffer, initExpr, {0})});
                  }
              } else {
                  //dtype is int
                  if (dtype.is_int()) {
                      return tvm::tir::BufferStore(buffer, tvm::IntImm(dtype, 0), {0});
                      // return tvm::tir::SeqStmt({allocate, tvm::tir::BufferStore(buffer, tvm::IntImm(dtype, 0), {0})});
                  } else if (dtype.is_float()) {
                      return tvm::tir::BufferStore(buffer, tvm::FloatImm(dtype, 0.0), {0});
                      // return tvm::tir::SeqStmt({allocate, tvm::tir::BufferStore(buffer, tvm::FloatImm(dtype, 0.0), {0})});
                  } else {
                      return tvm::tir::BufferStore(buffer, tvm::IntImm(dtype, 0), {0});
                      // return tvm::tir::SeqStmt({allocate, tvm::tir::BufferStore(buffer, tvm::IntImm(dtype, 0), {0})});
                  }
                  // return tvm::tir::SeqStmt({allocate, tvm::tir::BufferStore(buffer, tvm::IntImm(dtype, 0), {0})});
              }
          }
        }
        return ExprOrStmt();
    }




    tvm::tir::Var Getindexvar(const Stmt *S) {
      if (const DeclStmt *DS = dyn_cast<const DeclStmt>(S)) {
        if (const VarDecl *VD = dyn_cast<const VarDecl>(DS->getSingleDecl())) {
          std::string varName = VD->getNameAsString();
          // IndexVarMap에 이미 존재하는지 확인합니다.
          std::string varName_org = varName;
          int count = 0;
          // while (IndexVarMap.find(varName) == IndexVarMap.end()) {
          //   varName = varName + "_" + std::to_string(count);
          //   count++;
          // }
          if (index_name_count[varName].second != 0) {
              varName = varName + "_" + std::to_string(index_name_count[varName_org].second);
              index_name_count[varName_org].second = index_name_count[varName_org].second + 1;
          } else {
              index_name_count[varName].second = index_name_count[varName].second + 1;
          }
          //update varName in IndexVarMap key varName to varName_org
          if (varName != varName_org) {
            IndexVarMap[varName_org] = IndexVarMap[varName];
            IndexVarMap.erase(varName);
          }
          current_loop_index = varName_org;
          return IndexVarMap[varName_org];
        }

      }
      else if (const BinaryOperator *BO = dyn_cast<const BinaryOperator>(S)) {
        if (const DeclRefExpr *DRE = dyn_cast<const DeclRefExpr>(BO->getLHS())) {
          std::string varName = DRE->getDecl()->getNameAsString();
          std::string varName_org = varName;
          int count = 0;
          if (index_name_count[varName].second != 0) {
              varName = varName + "_" + std::to_string(index_name_count[varName_org].second);
              index_name_count[varName_org].second = index_name_count[varName_org].second + 1;
          } else {
              index_name_count[varName].second = index_name_count[varName].second + 1;
          }
          std::cout << "getindexvar: " << varName << std::endl;
          std::cout << "index_name_count: " << index_name_count[varName_org].second << std::endl;
          // while (IndexVarMap.find(varName) == IndexVarMap.end()) {
          //   varName = varName + "_" + std::to_string(count);
          //   count++;
          // }
          //update varName in IndexVarMap key varName to varName_org
          if (varName != varName_org) {
            IndexVarMap[varName_org] = IndexVarMap[varName];
            IndexVarMap.erase(varName);
          }
          current_loop_index = varName_org;
          return IndexVarMap[varName_org];
        }
      }
    }

    tvm::tir::Var processindexvar(const Stmt *S) {
      if (const DeclStmt *DS = dyn_cast<const DeclStmt>(S)) {
          if (const VarDecl *VD = dyn_cast<const VarDecl>(DS->getSingleDecl())) {
              std::string varName = VD->getNameAsString();
              // IndexVarMap에 이미 존재하는지 확인합니다.
              //이미 있으면 이름을 변경합니다.
              //index_name_count 에 varName이 있는지 확인
              if (index_name_count.find(varName) == index_name_count.end()) {
                index_name_count[varName].first = 0;
                index_name_count[varName].second = 0;
              }else{
                index_name_count[varName].first = index_name_count[varName].first + 1;
                int count = index_name_count[varName].first;
                varName = varName + "_" + std::to_string(count);
              }
              
              
              // while (IndexVarMap.find(varName) != IndexVarMap.end()) {
              
              
              
              // }


              auto it = BufferMap.find(varName);
              if (it != BufferMap.end()) {
                  BufferMap.erase(it);
                  // 인덱스 변수를 생성하고 IndexVarMap에 저장합니다.
                  IndexVarMap[varName] = tvm::tir::Var(varName, tvm::DataType::Int(32));
                  return IndexVarMap[varName];
              } else {

                IndexVarMap[varName] = tvm::tir::Var(varName, tvm::DataType::Int(32));
                return IndexVarMap[varName];
              }
          }
      }
      else if (const BinaryOperator *BO = dyn_cast<const BinaryOperator>(S)) {
          if (const DeclRefExpr *DRE = dyn_cast<const DeclRefExpr>(BO->getLHS())) {
              std::string varName = DRE->getDecl()->getNameAsString();
              // IndexVarMap에 이미 존재하는지 확인합니다.
              auto it = IndexVarMap.find(varName);
              // int count = 0;
              // while (IndexVarMap.find(varName) != IndexVarMap.end()) {
              //     varName = varName + "_" + std::to_string(count);
              //     count++;
              // }
              if (index_name_count.find(varName) == index_name_count.end()) {
                index_name_count[varName].first = 0;
                index_name_count[varName].second = 0;
              }else{
                index_name_count[varName].first = index_name_count[varName].first + 1;
                int count = index_name_count[varName].first;
                varName = varName + "_" + std::to_string(count);
              }
            
              // while (IndexVarMap.find(varName) != IndexVarMap.end()) {
              std::cout << "varName: " << varName << std::endl;
   
              
              // VarMap에서 버퍼를 가져옵니다.
              auto var_it = BufferMap.find(varName);
              if (var_it != BufferMap.end()) {
                  // 버퍼를 VarMap에서 제거합니다.
                  
                  
                  tvm::tir::Buffer buffer_to_remove = var_it->second;
                  for (auto it = input_param_buffer_tmp.begin(); it != input_param_buffer_tmp.end(); ) {
                      if (it->second == buffer_to_remove) {
                          it = input_param_buffer_tmp.erase(it); // 요소를 제거하고, 다음 iterator를 반환
                      } else {
                          ++it; // 다음 요소로 이동
                      }
                  }
                  //erase input_param_tmp using varName
                  for (auto it = input_param_tmp.begin(); it != input_param_tmp.end(); ) {
                      if (it->first == varName) {
                          it = input_param_tmp.erase(it); // 요소를 제거하고, 다음 iterator를 반환
                      } else {
                          ++it; // 다음 요소로 이동
                      }
                  }
                  
                  //find var in input_params_buffer and erase it
                  BufferMap.erase(var_it);
                  
                  //erase input_params
                  // 인덱스 변수를 생성하고 IndexVarMap에 저장합니다.
                  
                  IndexVarMap[varName] = tvm::tir::Var(varName, tvm::DataType::Int(32));
                  // input_param_tmp[varName] = IndexVarMap[varName];
                  
                  
                  return IndexVarMap[varName];
              } else {
                  // VarMap에 버퍼가 없을 경우, 새로운 인덱스 변수를 생성합니다.
                  IndexVarMap[varName] = tvm::tir::Var(varName, tvm::DataType::Int(32));
                  // input_params.push_back(IndexVarMap[varName]);
                  // input_param_tmp[varName] = IndexVarMap[varName];
                  
                  return IndexVarMap[varName];
              }
        }
      }

    }

    tvm::PrimExpr GetstartVal(const Stmt *S){
      if (const DeclStmt *DS = dyn_cast<const DeclStmt>(S)) {
        if (const VarDecl *VD = dyn_cast<const VarDecl>(DS->getSingleDecl())) {
          
                  if (VD->hasInit()) {
                      if (const Expr *initExpr = VD->getInit()) {
                          return std::get<tvm::PrimExpr>(Visit_Stmt(initExpr));

                          // llvm::SmallString<64> StrVal;
                          // llvm::raw_svector_ostream OS(StrVal);
                          // initExpr->printPretty(OS, nullptr, PrintingPolicy(LangOptions()));
                          // return tvm::IntImm(tvm::DataType::Int(32), std::stoi(OS.str().str()));
                      }
                  }
        }
      }
      else if (const BinaryOperator *BO = dyn_cast<const BinaryOperator>(S)) {
        return std::get<tvm::PrimExpr>(Visit_Stmt(BO->getRHS()));


      }
    }

    
    tvm::PrimExpr GetendVal(const Stmt *S){
      if (const BinaryOperator *BO = dyn_cast<const BinaryOperator>(S)) {
        if (BO->isRelationalOp()) {
            //get LHS value or variable name
            BinaryOperator::Opcode opcode;
            opcode = BO->getOpcode();

            if (auto *ICE = dyn_cast<ImplicitCastExpr>(BO->getLHS())) {
                std::string lhs;
                // int rhs;
                if (DeclRefExpr *DRE = dyn_cast<DeclRefExpr>(ICE->getSubExpr())) {
                    lhs = DRE->getDecl()->getNameAsString();
                }
                //get RHS value or variable
                ExprOrStmt rhs = Visit_Stmt(BO->getRHS());
                if (opcode == BO_LT) {
                  return std::get<tvm::PrimExpr>(rhs);
                }
                else if (opcode == BO_LE || opcode == BO_EQ) {
                    return tvm::tir::Add(std::get<tvm::PrimExpr>(rhs), tvm::IntImm(tvm::DataType::Int(32), 1));
                }
                else{
                    //raise error
                    llvm::errs() << "Error: Unsupported relational operator\n";
                }
                
            } else if (IntegerLiteral *IL = dyn_cast<IntegerLiteral>(BO->getLHS())) {
                std::string lhs;
                int rhs;
                llvm::APInt intVal = IL->getValue();  // Get the integer value as APInt
                rhs = intVal.getSExtValue();
                if (auto *ICE = dyn_cast<ImplicitCastExpr>(BO->getRHS())) {
                    if (DeclRefExpr *DRE = dyn_cast<DeclRefExpr>(ICE->getSubExpr())) {
                        lhs = DRE->getDecl()->getNameAsString();
                    } 
                }
                if (opcode == BO_GT) {
                    return tvm::IntImm(tvm::DataType::Int(32), rhs);
                    // std::cout << "if (" << lhs << " > " << rhs << ")" << std::endl;
                }else if (opcode == BO_GE || opcode == BO_EQ){
                    return tvm::IntImm(tvm::DataType::Int(32), rhs+1);
                    // std::cout << "if (" << lhs << " >= " << rhs << ")" << std::endl;
                }
                else{
                    //raise error
                    llvm::errs() << "Error: Unsupported relational operator\n";
                } 
            }
            //get RHS value or variable 
        }
      }
    }


    tvm::PrimExpr GetstepVal_Unary(const UnaryOperator *UO) {
        if (UO->getOpcode() == UO_PostInc || UO->getOpcode() == UO_PreInc) {
            return tvm::IntImm(tvm::DataType::Int(32), 1);
        } 
        else{
            llvm::errs() << "Error: Unsupported unary operator\n";
        }
    }

    tvm::PrimExpr GetstepVal_Binary(const BinaryOperator *BO) {
        if (BO->getOpcode() == BO_Assign) {
            const Expr* rhs = BO->getRHS();

            // RHS가 BinaryOperator인지 확인
            if (const BinaryOperator* rhsBO = dyn_cast<BinaryOperator>(rhs)) {
                // '+' 연산인지 확인
                if (rhsBO->getOpcode() == BO_Add) {
                    // '+'의 각 피연산자를 검사하여 변수 참조와 정수 리터럴을 찾음
                    const Expr* lhs = rhsBO->getLHS();
                    const Expr* rhs = rhsBO->getRHS();
                    if (const IntegerLiteral* il = dyn_cast<IntegerLiteral>(lhs)) {
                        // 왼쪽 피연산자가 정수 리터럴인 경우
                        int stepValue = il->getValue().getSExtValue();
                        return tvm::IntImm(tvm::DataType::Int(32), stepValue);
                    } else if (const IntegerLiteral* il = dyn_cast<IntegerLiteral>(rhs)) {
                        // 오른쪽 피연산자가 정수 리터럴인 경우
                        int stepValue = il->getValue().getSExtValue();
                        return tvm::IntImm(tvm::DataType::Int(32), stepValue);
                    }
                }
            }
        }
    }

    ExprOrStmt VisitForStmt(const ForStmt *FS) {
        // ForStmt를 TIR For로 변환
        for_count++;
        for (auto& [key, op] : ReductionMap) {
            // 길이 0인 벡터 생성
            if(for_count >= 2){
                ReductionInitLoc[key+":"+std::to_string(for_count-1)].back() = 0;
            }
            std::vector<int> vec;
            std::string for_count_str = std::to_string(for_count);
            ReductionInitLoc[key+":"+for_count_str] = vec;
        }
        llvm::errs() << "ForStmt----------------------\n";
        
        current_loop_index = "";
        tvm::tir::Var index_var = Getindexvar(FS->getInit());
        //find key in IndexVarMap
        
       
        std::cout << "Index variable: " << index_var << std::endl;
        NestedForloopIndex.push_back(index_var->name_hint);

        tvm::PrimExpr start = GetstartVal(FS->getInit());


        std::cout << "Start expression: " << start << std::endl;
        // 조건문 (보통 BinaryOperator)
        tvm::PrimExpr end = GetendVal(FS->getCond());
        std::cout << "End expression: " << end << std::endl;
    
        // if start is not 0, extend = end - start
        // if (start.as<tvm::IntImmNode>()->value != 0) {
            // end = tvm::tir::Sub(end, start);
        // }
        bool end_is_num = true;
        if (end.as<tvm::tir::AddNode>() || end.as<tvm::tir::SubNode>() || end.as<tvm::tir::MulNode>() || end.as<tvm::tir::DivNode>()) {
            end_is_num = false;
        }
  

        bool is_start_zero = true;
        
        tvm::tir::Var index_var_offset;

        if (auto* start_int = start.as<tvm::IntImmNode>()) {
            if (start_int->value != 0) {
                end = tvm::tir::Sub(end, start);
                is_start_zero = false;
                //make new var
                index_var_offset = tvm::tir::Var(index_var->name_hint + "_offset", tvm::DataType::Int(32));
                IndexVarMap[current_loop_index] = index_var_offset;
            }
        }
        else{
            end = tvm::tir::Sub(end, start);
            is_start_zero = false;
            //make new var
            index_var_offset = tvm::tir::Var(index_var->name_hint + "_offset", tvm::DataType::Int(32));
            IndexVarMap[current_loop_index] = index_var_offset;
        }
        tvm::tir::Var index_var_bound;
        // if (!(is_start_zero&&end_is_num)){
        if (!end_is_num) {
          // index_var = index_var - start
          index_var_bound = tvm::tir::Var(index_var->name_hint + "_bound", tvm::DataType::Int(32));
        }
        // 증감문 (UnaryOperator 또는 BinaryOperator)
        tvm::PrimExpr step;
        if (const UnaryOperator* update = dyn_cast<UnaryOperator>(FS->getInc())) {
            step = GetstepVal_Unary(update);
        } else if (const BinaryOperator* update = dyn_cast<BinaryOperator>(FS->getInc())) {
            step = GetstepVal_Binary(update);
        }
        std::cout << "Step expression: " << step << std::endl;
        if (const auto* step_int = step.as<tvm::IntImmNode>()) {
          if (step_int->value != 1) {
              llvm::errs() << "Error: Unsupported step value: " << step_int->value << "\n";
              std::abort();  // 혹은 assert(false);, LOG(FATAL) 등
          }
        } 
        else {
            llvm::errs() << "Error: Step is not a constant integer: " <<  "\n";
            std::abort();
        }
      
        tvm::tir::Stmt bodyStmt;
        if (const CompoundStmt* body = dyn_cast<CompoundStmt>(FS->getBody())) {
            bodyStmt = VisitCompoundStmt(dyn_cast<clang::CompoundStmt>(FS->getBody()), true);
        }
        else{
            for (auto& [key, vec] : ReductionInitLoc) {
                //check if key have for_count after ":"
                if (key.find(":") != std::string::npos) {
                    // ":" 이후의 문자열 추출
                    std::string key_for_count = key.substr(key.find(":") + 1);
                    // 추출한 문자열이 for_count와 같은지 확인
                    if (key_for_count == std::to_string(for_count)) {
                        vec.push_back(-1);  // vector에 0 추가
                    }
                }
            }
            bodyStmt = std::get<tvm::tir::Stmt>(Visit_Stmt(FS->getBody()));
            std::map<std::string, int> index_for_init;
            for (auto& [var_key, op] : ReductionMap) {
              std::string loc_key = var_key + ":" + std::to_string(for_count);
              std::string loc_key_next = var_key + ":" + std::to_string(for_count + 1);
              // ReductionInitLoc에 loc_key가 있는지 확인
              if (ReductionInitLoc.find(loc_key) == ReductionInitLoc.end()) {
                  std::cerr << "ReductionInitLoc에 " << loc_key << "가 존재하지 않습니다." << std::endl;
                  continue;
              }

              std::vector<int> vec = ReductionInitLoc[loc_key];
              //print vec
              std::cout << "loc_key " <<  loc_key <<std::endl;
              for (int i = 0; i < vec.size(); i++) {

                  std::cout << vec[i] << " ";
              }
              std::cout << std::endl;
              
              auto it_2 = std::find(vec.begin(), vec.end(), 2); // 2 찾기
              auto it_3 = std::find(vec.begin(), vec.end(), 3); // 3 찾기

              // 1. it에 3가 있으면, loc_key_prev의 마지막 요소를 2으로 바꿈
              if (it_3 != vec.end()) {
                  if (for_count >= 2) { // for_count가 2 이상일 때만
                      std::string loc_key_prev = var_key + ":" + std::to_string(for_count - 1);
                      
                      // 이전 loc_key가 ReductionInitLoc에 있는지 확인
                      auto prev_it = ReductionInitLoc.find(loc_key_prev);
                      if (prev_it != ReductionInitLoc.end()) {
                          std::vector<int>& prev_vec = prev_it->second;
                          if (!prev_vec.empty()) {
                              prev_vec.back() = 2;
                              std::cout << "loc_key_prev (" << loc_key_prev << ")의 마지막 요소를 2으로 변경했습니다." << std::endl;
                          } else {
                              std::cout << "loc_key_prev (" << loc_key_prev << ")의 벡터가 비어 있습니다." << std::endl;
                          }
                      } else {
                          std::cout << "이전 loc_key(" << loc_key_prev << ")가 ReductionInitLoc에 존재하지 않습니다." << std::endl;
                      }
                  } else {
                      std::cout << "for_count가 2 미만이므로 loc_key_prev를 수정하지 않습니다." << std::endl;
                  }
              }

              if (it_2 != vec.end()) {
                    // 2이 있으면, 2 이전에서 가장 가까운 1의 위치를 찾음
                    // 1. it_2 위치를 찾음
                    size_t index_2 = std::distance(vec.begin(), it_2);
                    
                    // 2. it_2 이전 부분에서 1을 찾음
                    bool found = false;
                    size_t closest_1_index = 0;
                    for (size_t i = index_2; i > 0; --i) { // index_3부터 0까지 역순으로 탐색
                        if (vec[i - 1] == 1) {
                            closest_1_index = i - 1;
                            found = true;
                            break;
                        }
                    }

                    if (found) {
                        index_for_init[var_key] = closest_1_index;
                        // index_for_init.push_back(closest_1_index);
                        std::cout << "2 이전에서 가장 가까운 1의 위치: " << closest_1_index << std::endl;
                    }else {
                        // 2이 있는데 1이 없는 경우
                        if (for_count >= 2) { // 4. for_count가 2 이상일 때만
                            std::string loc_key_prev = var_key + ":" + std::to_string(for_count - 1);
                            
                            // 이전 loc_key가 ReductionInitLoc에 있는지 확인
                            auto prev_it = ReductionInitLoc.find(loc_key_prev);
                            if (prev_it != ReductionInitLoc.end()) {
                                std::vector<int>& prev_vec = prev_it->second;
                                if (!prev_vec.empty()) {
                                    prev_vec.back() = 2;
                                    std::cout << "loc_key_prev (" << loc_key_prev << ")의 마지막 요소를 2으로 변경했습니다." << std::endl;
                                } else {
                                    std::cout << "loc_key_prev (" << loc_key_prev << ")의 벡터가 비어 있습니다." << std::endl;
                                }
                            } else {
                                std::cout << "이전 loc_key(" << loc_key_prev << ")가 ReductionInitLoc에 존재하지 않습니다." << std::endl;
                            }
                        } else {
                            std::cout << "for_count가 2 미만이므로 loc_key_prev를 수정하지 않습니다." << std::endl;
                        }
                    }
                }

          }
        
        }

        // if(!is_start_zero){
        //     // index_var = index_var - start
        //     auto index_update = tvm::tir::LetStmt(index_var_offset, tvm::tir::Add(index_var, start), bodyStmt);
        //     start = tvm::IntImm(tvm::DataType::Int(32), 0);
        //     bodyStmt = index_update;
        // }

        //indexvarmap delelte index_var
        IndexVarMap.erase(index_var->name_hint);

        // reduction init이 아닌 경우를 위해 작성됨
        std::unordered_set<int> one_indices;

        // 모든 키를 돌면서 `1`이 있는 index를 저장
        for (const auto& [key, arr] : ReductionInitLoc) {
            for (size_t i = 0; i < arr.size(); ++i) {
                if (arr[i] == 1) {
                    one_indices.insert(i);
                }
            }
        }
        for (auto& [key, op] : ReductionMap) {
            // Key를 기반으로 ReductionInitLoc 값을 가져옴
            std::string composed_key = key + ":" + std::to_string(for_count);
            if (ReductionInitLoc.find(composed_key) == ReductionInitLoc.end()) {
                continue; // 키가 없으면 다음 루프로 진행
            }

            std::vector<int>& arr = ReductionInitLoc[composed_key];

            // Step 1: 1이 있는지 검사
            auto it = std::find(arr.begin(), arr.end(), 1);
            if (it == arr.end()) {
                // 1이 없으면 종료
                continue;
            }

            // Step 2: 총 길이가 1인지 검사
            if (arr.size() == 1) {
                // 길이가 1이면 1을 -1로 수정
                arr[0] = -1;
                continue;
            }

            // Step 3: 1이 마지막에 있는지 검사
            if (*(arr.rbegin()) == 1) {
                // 마지막에 있는 경우 -1로 수정
                *(arr.rbegin()) = -1;
                continue;
            }

            // Step 4 & 5: 1 이후에 2 또는 3이 있는지 검사
            for (size_t i = 0; i < arr.size(); ++i) {
                if (arr[i] == 1) { // 현재 값이 1인 경우
                    size_t next_idx = i + 1;

                    // 다음 값이 2나 3이 나올 때까지 확인
                    while (next_idx < arr.size() && one_indices.count(next_idx)) {
                        next_idx++; // 다음 인덱스로 이동
                    }

                    // 2나 3을 찾지 못하면 1을 -1로 변경
                    if (next_idx >= arr.size() || (arr[next_idx] != 2 && arr[next_idx] != 3)) {
                        arr[i] = -1;
                    }
                }
            }
        }


        bool body_is_only_for = false;
         for (auto& [key, op] : ReductionMap) {
            //  ReductionInitLoc[key+":"+std::to_string(for_count)] -1, 3 이 있는지 확인
            // ReductionInitLoc[key+":"+std::to_string(for_count)];
            
            std::vector<int> arr = ReductionInitLoc[key+":"+std::to_string(for_count)];

            for (int v : arr) {
                if (v == -1 || v == 3) {
                    body_is_only_for = false;
                }
            }

            // 2) 벡터 전체 길이
            int total = static_cast<int>(arr.size());

            // 3) 0,1,2 각각의 개수
            int cnt0 = 0, cnt1 = 0, cnt2 = 0;
            for (int v : arr) {
                if (v == 0) cnt0++;
                else if (v == 1) cnt1++;
                else if (v == 2) cnt2++;
                // 나머지 숫자들(4,5 등)은 질문에 언급이 없으므로 일단 무시
                // 필요시 "다른 값 있으면 false" 처리 가능
            }

            // 4) "0이 하나만 있으면 => true"
            if (cnt0 == 1 && total == 1) {
                body_is_only_for = true;
            }

            // 5) "2가 하나만 있으면 => true"
            if (cnt2 == 1 && total == 1) {
                body_is_only_for = true;
            }

            // 6) "0,2"가 같이 있으면 => false
            if (cnt0 > 0 && cnt2 > 0) {
                body_is_only_for = false;
            }

            // 7) "0,1" 또는 "1,2"가 함께 있으면, total이 2 이상이면 => false
            //    (둘 다 발견되면 true)
            if ((cnt0 == 1 && cnt1 == 1) || (cnt1 == 1 && cnt2 == 1)) {
                body_is_only_for = true;
                break;
            }

          
        }

        std::cout << "body_is_only_for: " << body_is_only_for << std::endl;
        if (body_is_only_for) {
          std::vector<const tvm::tir::ForNode*> for_inner_list;
          // 추가 코드: SeqStmt 처리
          const auto* for_node = bodyStmt.as<tvm::tir::ForNode>();
          tvm::tir::LetStmt let_stmt_origin;
          // 추가 코드: LetStmt가 ForNode를 감싸는 경우 처리
          if (!for_node) {
              if (const auto* let_stmt = bodyStmt.as<tvm::tir::LetStmtNode>()) {
                  // LetStmt 내부의 body에서 ForNode 탐색
                  for_node = let_stmt->body.as<tvm::tir::ForNode>();
                  if (for_node) {
                      for_inner_list.push_back(for_node);

                      // 기존 코드: ForNode 내부 탐색
                      while (for_node) {
                          auto body = for_node->body;
                          for_node = body.as<tvm::tir::ForNode>();
                          if (for_node) {
                              for_inner_list.push_back(for_node);
                          }
                      }
                  }
                  let_stmt_origin = tvm::tir::LetStmt(let_stmt->var, let_stmt->value, tvm::tir::Evaluate(0));
              }
          }


          while (for_node) {
            for_inner_list.push_back(for_node);
            auto body = for_node->body;
            for_node = body.as<tvm::tir::ForNode>();
          }
   

          if (!for_inner_list.empty()) {
            // 가장 이너 루프 가져오기
            const auto* innermost_for = for_inner_list.back();

            // (1-A) innermost_for->body가 BlockRealizeNode인지 확인
            auto br_inner = innermost_for->body.as<tvm::tir::BlockRealizeNode>();
            if (br_inner) {
              // (1-B) BlockRealizeNode 내부 block이 BlockNode인지 확인
              auto blk_inner = br_inner->block.as<tvm::tir::BlockNode>();
              if (blk_inner) {
                // (1-C) blk_inner->body가 또 ForNode인지 확인
                auto nested_for = blk_inner->body.as<tvm::tir::ForNode>();
                
                // IterVars 및 Block 생성
                auto merged_block_node = tvm::runtime::make_object<tvm::tir::BlockNode>();
                merged_block_node->reads = {};

                if(!blk_inner->name_hint.empty()){
                    merged_block_node->name_hint = blk_inner->name_hint;
                }
                else{
                    merged_block_node->name_hint = "block" + std::to_string(for_count);
                }


                // IterVars 생성
                std::vector<tvm::tir::IterVar> iter_vars;

                // 아우터 루프 (index_var 사용)
                  // if(!is_start_zero){
                  //   if (!end_is_num){
                  //     ReductionMetaData[index_var->name_hint] = std::make_pair(index_var, tvm::Range::FromMinExtent(0, index_var_bound));
                  //   }
                  //   else{
                  //     ReductionMetaData[index_var->name_hint] = std::make_pair(index_var, tvm::Range::FromMinExtent(0, end));
                  //   }
                  // }

                if (!end_is_num){
                      ReductionMetaData[index_var->name_hint] = std::make_pair(index_var, tvm::Range::FromMinExtent(0, index_var_bound));
                }
                else if(!is_start_zero){
                    ReductionMetaData[index_var->name_hint] = std::make_pair(index_var, tvm::Range::FromMinExtent(0, end));
                }
                else{
                   ReductionMetaData[index_var->name_hint] = std::make_pair(index_var, tvm::Range::FromMinExtent(start, end - start));
                }
              

                // Body 설정
                tvm::tir::Stmt inner_stmt = blk_inner->body;
                tvm::PrimExpr start_org = start;
                if(!is_start_zero){
                    // index_var = index_var - start
                    auto index_update = tvm::tir::LetStmt(index_var_offset, tvm::tir::Add(index_var, start), inner_stmt);
                    start = tvm::IntImm(tvm::DataType::Int(32), 0);
                    inner_stmt = index_update;
                }

                merged_block_node->body = inner_stmt;
                // connect match_buffers blk->match_buffers and merged_block_node and PointerInitMap[for_count]
                // auto combined_match_buffers = tvm::tir::MatchBufferRegion::Merge(blk_inner->match_buffers, PointerInitMap[for_count]);
                for (auto& match_buffer : blk_inner->match_buffers) {
                  merged_block_node->match_buffers.push_back(match_buffer);
                }
                for (auto& match_buffer : PointerInitMap[for_count]) {
                  merged_block_node->match_buffers.push_back(match_buffer);
                }


                // BlockRealizeNode 생성
                auto merged_br_node = tvm::runtime::make_object<tvm::tir::BlockRealizeNode>();
                merged_br_node->predicate = tvm::tir::const_true();
                merged_br_node->block = tvm::tir::Block(merged_block_node);

                tvm::tir::Stmt merged_block_realize = tvm::tir::BlockRealize(merged_br_node);

                // 루프 감싸기
                bool has_offset_extents = false;
                tvm::tir::Stmt nested_stmt = merged_block_realize;
                for (auto it = for_inner_list.rbegin(); it != for_inner_list.rend(); ++it) {
                  std::cout << "make nested for loop" << std::endl;
                  std::cout << "loop_var: " << (*it)->loop_var << std::endl;
                  auto inner_for_node = tvm::runtime::make_object<tvm::tir::ForNode>();
                  inner_for_node->loop_var = (*it)->loop_var;
                  inner_for_node->min = (*it)->min;
                  inner_for_node->extent = (*it)->extent;
                  inner_for_node->kind = tvm::tir::ForKind::kSerial;
                  inner_for_node->body = nested_stmt;
                  nested_stmt = tvm::tir::For(inner_for_node);
                  if (!is_start_zero && tvm::StructuralEqual()((*it)->extent, index_var_offset))
                  { 
                    has_offset_extents = true;
                  }
                }
                if (has_offset_extents)
                {   auto let_stmt_node = tvm::runtime::make_object<tvm::tir::LetStmtNode>();
                    let_stmt_node->var = index_var_offset;
                    auto new_extent = tvm::tir::Add(index_var, start_org);
                    let_stmt_node->value = new_extent;
                    let_stmt_node->body = nested_stmt;
                    nested_stmt = tvm::tir::LetStmt(let_stmt_node);
                }                


                if (let_stmt_origin.defined()) {
                    auto let_stmt_node = tvm::runtime::make_object<tvm::tir::LetStmtNode>();
                    let_stmt_node->var = let_stmt_origin->var;
                    let_stmt_node->value = let_stmt_origin->value;
                    let_stmt_node->body = nested_stmt;
                    nested_stmt = tvm::tir::LetStmt(let_stmt_node);
                }

             

                // 아우터 루프 추가
                auto outer_for_node = tvm::runtime::make_object<tvm::tir::ForNode>();
                outer_for_node->loop_var = index_var;
                outer_for_node->min = start;
                outer_for_node->extent = end;
                outer_for_node->kind = tvm::tir::ForKind::kSerial;
                outer_for_node->body = nested_stmt;

                for_count--;
                is_reduction_loop = "";
                std::cout << "make nested for loop" << std::endl;
                NestedForloopIndex.pop_back();
                return tvm::tir::For(outer_for_node);
              
              }
            }
          }
        }

        for (const auto &loopindex : NestedForloopIndex) {
        // loopindex에서 '_'를 찾아 prefix를 분리
        size_t underscorePos = loopindex.find('_');
        if (underscorePos != std::string::npos) {
            std::string prefix = loopindex.substr(0, underscorePos);
            std::cout << "[DEBUG] Prefix: " << prefix << std::endl;

            // 새로운 stringstream을 생성하여 is_reduction_loop를 토큰화
            std::stringstream ss(is_reduction_loop);
            std::string token_;
            while (std::getline(ss, token_, '|')) {
                // ReductionAxisMap에서 token_ 키가 존재하는지 확인
                if (ReductionAxisMap.find(token_) == ReductionAxisMap.end()) {
                    std::cout << "[DEBUG] Token not found in ReductionAxisMap: " << token_ << std::endl;
                    continue; // 키가 없으면 건너뜀
                }

                // 첫 번째 벡터에서 교체
                for (std::string &str : ReductionAxisMap[token_].first) {
                    if (str == prefix) {
                        std::cout << "[DEBUG] Replacing in first vector: " 
                                  << str << " -> " << loopindex 
                                  << " (Token: " << token_ << ")" << std::endl;
                        str = loopindex;
                        break;
                    }
                }

                // 두 번째 벡터에서 교체
                for (std::string &str : ReductionAxisMap[token_].second) {
                    if (str == prefix ) {
                        std::cout << "[DEBUG] Replacing in second vector: " 
                                  << str << " -> " << loopindex 
                                  << " (Token: " << token_ << ")" << std::endl;
                        str = loopindex;
                        break;
                    }
                }
            }
        }
    }

        //print ReductionAxisMap
        std::cout << "ReductionAxisMap" << std::endl;
        for (auto& [key, value] : ReductionAxisMap) {
            std::cout << key << " : ";
            for (std::string &str : value.first) {
                std::cout << str << " ";
            }
            std::cout << " | ";
            for (std::string &str : value.second) {
                std::cout << str << " ";
            }
            std::cout << std::endl;
        }

       
        if (!end_is_num){
              ReductionMetaData[index_var->name_hint] = std::make_pair(index_var, tvm::Range::FromMinExtent(0, index_var_bound));
        }
        else if(!is_start_zero){
            ReductionMetaData[index_var->name_hint] = std::make_pair(index_var, tvm::Range::FromMinExtent(0, end));
        }
        else{
            ReductionMetaData[index_var->name_hint] = std::make_pair(index_var, tvm::Range::FromMinExtent(start, end - start));
        }
        // if (!(is_start_zero&&end_is_num)){
        //      ReductionMetaData[index_var->name_hint] = std::make_pair(index_var, tvm::Range::FromMinExtent(0, index_var_bound));
        // }
        // else{
        //     ReductionMetaData[index_var->name_hint] = std::make_pair(index_var, tvm::Range::FromMinExtent(start, end - start));
        // }

        std::vector<tvm::tir::Stmt> stmts_for_blocksplit;
        std::vector<std::string> is_reduce_stmts_for_blocksplit;
        //canonicalize1 stmts_for_blocksplit 을 위해서
        {
            if (auto* seq_stmt = bodyStmt.as<tvm::tir::SeqStmtNode>()) {
                for (auto stmt : seq_stmt->seq) {
                    if (!is_start_zero) {
                        // 새로운 index_var_offset 정의
                        // stmt가 For 노드인지 확인
                        // tvm::PrimExpr updated_extent = op->extent;
                        // LOG(INFO) << "Updated extent: " << updated_extent;
                        //  if (for_stmt->extent.same_as(index_var_offset)) {
                        //       LOG(INFO) << "Updating extent from index_var_offset to index_var + start";
                        //       updated_extent = tvm::tir::Add(index_var, start);
                        //   }

                        if (const auto* for_stmt = stmt.as<tvm::tir::ForNode>()) {
                            // For 노드 내부 body에 LetStmt 삽입
                            auto index_update = tvm::tir::LetStmt(index_var_offset, tvm::tir::Add(index_var, start), for_stmt->body);
                            stmt = tvm::tir::For(
                                for_stmt->loop_var,
                                for_stmt->min,
                                for_stmt->extent,
                                for_stmt->kind,
                                index_update,
                                for_stmt->thread_binding,
                                for_stmt->annotations
                            );
                            // offset이 존재하는 경우, extent를 표시하기 위함
                            if (tvm::StructuralEqual()(for_stmt->extent, index_var_offset)) {
                                auto let_stmt_node = tvm::runtime::make_object<tvm::tir::LetStmtNode>();
                                let_stmt_node->var = index_var_offset;
                                auto new_extent = tvm::tir::Add(index_var, start);
                                let_stmt_node->value = new_extent;
                                let_stmt_node->body = stmt;
                                stmt = tvm::tir::LetStmt(let_stmt_node);
                            }
                        } else {
                            // For 노드가 아니면 기존 방식으로 LetStmt 삽입
                            stmt = tvm::tir::LetStmt(index_var_offset, tvm::tir::Add(index_var, start), stmt);
                            // std::cout << "stmt is not ForNode" << std::endl;
                        }

                    }
                    stmts_for_blocksplit.push_back(stmt);
                    is_reduce_stmts_for_blocksplit.push_back("");
                }
            }
            else{
                if(!is_start_zero){
                        // index_var = index_var - start
                        auto index_update = tvm::tir::LetStmt(index_var_offset, tvm::tir::Add(index_var, start), bodyStmt);
                        bodyStmt = index_update;
                    }
                stmts_for_blocksplit.push_back(bodyStmt);
                is_reduce_stmts_for_blocksplit.push_back("");
            }

            if (!is_start_zero){
                      start = tvm::IntImm(tvm::DataType::Int(32), 0);
            }

            std::stringstream ss_(is_reduction_loop);
            std::string token;
            size_t offset = 0; // original_vector가 줄어드는 만큼의 오프셋
            while (std::getline(ss_, token, '|')) 
            { 

                // 1. token에서 '@' 확인 및 파싱
                size_t at_pos = token.find('@');
                std::string token_part = token;

                if (at_pos != std::string::npos) {
                    token_part = token.substr(0, at_pos); // '@' 앞부분의 문자열 추출
                }

                if (ReductionInitLoc.find(token + ":" + std::to_string(for_count)) != ReductionInitLoc.end()) {
                    std::vector<int> original_vector = ReductionInitLoc[token + ":" + std::to_string(for_count)];

                    // 2. 값이 3인 위치 찾기
                    for (size_t i = 0; i < original_vector.size(); ++i) {
                        size_t adjusted_index = i - offset; // original_vector 크기 조정 반영

                        if (original_vector[i] == 3) {
                            // is_reduce_stmts_for_blocksplit[i-1] 접근
                            if (adjusted_index > 0 && !is_reduce_stmts_for_blocksplit[adjusted_index - 1].empty()) {
                                std::string prev_stmt = is_reduce_stmts_for_blocksplit[adjusted_index - 1];
                                size_t pipe_pos = prev_stmt.find('|');
                                std::string prev_stmt_part = prev_stmt;

                                if (pipe_pos != std::string::npos) {
                                    prev_stmt_part = prev_stmt.substr(0, pipe_pos); // '|' 앞부분 추출
                                    size_t at_pos = prev_stmt_part.find('@');
                                    if (at_pos != std::string::npos) {
                                        prev_stmt_part = prev_stmt_part.substr(0, at_pos); // '@' 앞부분 추출
                                    }
                                    
                                }else{
                                    size_t at_pos = prev_stmt_part.find('@');
                                    if (at_pos != std::string::npos) {
                                        prev_stmt_part = prev_stmt_part.substr(0, at_pos); // '@' 앞부분 추출
                                    }
                                }
                                //

                                // 파싱한 두 문자열 비교
                                if (token_part == prev_stmt_part) {
                                    // 3. 같을 경우 처리
                                    
                                    // 3-1. is_reduce_stmts_for_blocksplit[i-1] 업데이트
                                    is_reduce_stmts_for_blocksplit[adjusted_index - 1] = prev_stmt + "|" + token;

                                    // 3-2. stmts_for_blocksplit[i]와 stmts_for_blocksplit[i-1]을 묶음
                                    tvm::tir::SeqStmt seq_stmt = tvm::tir::SeqStmt({stmts_for_blocksplit[adjusted_index - 1], stmts_for_blocksplit[adjusted_index]});
                                    stmts_for_blocksplit[adjusted_index - 1] = seq_stmt;

                                    // 3-3. is_reduce_stmts_for_blocksplit[i] 삭제
                                    is_reduce_stmts_for_blocksplit.erase(is_reduce_stmts_for_blocksplit.begin() + adjusted_index);
                                    stmts_for_blocksplit.erase(stmts_for_blocksplit.begin() + adjusted_index);

                                    // 3-4. original_vector 크기 변화 반영
                                    offset++;

                                    // 루프 조기 종료
                                    break;
                                }else{
                                    is_reduce_stmts_for_blocksplit[adjusted_index] = token;
                                    break;
                                }
                            }else{
                                is_reduce_stmts_for_blocksplit[adjusted_index] = token;
                                break;
                            }

                        }
                    }
                }
            }
        }

        

        if (!is_reduction_loop.empty()) {
            //iterate stmts_for_blocksplit
            std::vector<tvm::tir::Stmt> blockrealize_stmts;
            std::vector<tvm::tir::Stmt> accumulated_stmts;
            for (size_t i = 0; i < stmts_for_blocksplit.size(); ++i) {
                accumulated_stmts.push_back(stmts_for_blocksplit[i]);
                // bool has_for_loop = false;
                // if (auto* seq_stmt = stmts_for_blocksplit[i].as<tvm::tir::SeqStmtNode>()) {
                //     for (auto stmt : seq_stmt->seq) {
                //         if (stmt.as<tvm::tir::ForNode>()) {
                //             has_for_loop = true;
                //             break;
                //         }
                //     }
                // } else if (stmts_for_blocksplit[i].as<tvm::tir::ForNode>()) {
                //     has_for_loop = true;
                // }
                if (!is_reduce_stmts_for_blocksplit[i].empty()) {
                    tvm::tir::Stmt seq_body;
                    if (accumulated_stmts.size() == 1) {
                        seq_body = accumulated_stmts[0];
                    } else {
                        seq_body = tvm::tir::SeqStmt(accumulated_stmts);
                    }
                    auto block_node = tvm::runtime::make_object<tvm::tir::BlockNode>();
                    block_node->name_hint = "reduction_block: " + is_reduce_stmts_for_blocksplit[i];
                    block_node->body      = seq_body;
                    for (auto match_buffer : PointerInitMap[for_count]) {
                        block_node->match_buffers.push_back(match_buffer);
                    }
                    tvm::tir::Block block(block_node);
                    auto block_realize_node = tvm::runtime::make_object<tvm::tir::BlockRealizeNode>();
                    block_realize_node->iter_values = { index_var };
                    block_realize_node->predicate = tvm::tir::const_true();
                    block_realize_node->block = block;
                    tvm::tir::Stmt block_realize = tvm::tir::BlockRealize(block_realize_node);
                    blockrealize_stmts.push_back(block_realize);
                    accumulated_stmts.clear();
                }
                // else{
                //     blockrealize_stmts.push_back(stmts_for_blocksplit[i]);
                // }
            }
            if (!accumulated_stmts.empty()) {
                  tvm::tir::Stmt seq_body;
                    if (accumulated_stmts.size() == 1) {
                        seq_body = accumulated_stmts[0];
                    } else {
                        seq_body = tvm::tir::SeqStmt(accumulated_stmts);
                    }
                blockrealize_stmts.push_back(seq_body);
            }
            //blockrealize_stmts를 seqstmt로 변환 사이즈1이면 그냥 stmt로 변환
            tvm::tir::Stmt blocksplitbodyStmt;
            if (blockrealize_stmts.size() == 1) {
                blocksplitbodyStmt = blockrealize_stmts[0];
            } else {
                blocksplitbodyStmt = tvm::tir::SeqStmt(blockrealize_stmts);
            }

            for_count--;
            is_reduction_loop = "";
            NestedForloopIndex.pop_back();
            

            if (!end_is_num){
                // index_var = index_var - start
                // tvm::tir::Var index_var_bound = tvm::tir::Var(index_var->name_hint + "_bound", tvm::DataType::Int(32));
                return tvm::tir::LetStmt(index_var_bound, end, tvm::tir::For(index_var, start, index_var_bound, tvm::tir::ForKind::kSerial, blocksplitbodyStmt));

            }

            return tvm::tir::For(index_var, start, end, tvm::tir::ForKind::kSerial, blocksplitbodyStmt);

        }
        else {
            //canonicalize2
            // stmts_for_blocksplit size와 같은 std::vector

            int vec_size ;
            for (const auto& [key, op] : ReductionMap) {
                const std::vector<int>& arr = ReductionInitLoc[key + ":" + std::to_string(for_count)];
                vec_size = static_cast<int>(arr.size());
                break;
            }
            
            std::cout << "vec_size: " << vec_size << std::endl;
            // Step 2: Visit all keys and accumulate conditions for each position
            std::vector<bool> has_one(vec_size, false);  // Tracks if any position has 1
            std::vector<bool> has_two(vec_size, false);  // Tracks if any position has 2
            std::vector<bool> all_minus_one(vec_size, true); // Tracks if all positions are -1
            std::vector<bool> all_zero(vec_size, true); // Tracks if all positions are 0

            for (const auto& [key, op] : ReductionMap) {
                const std::vector<int>& arr = ReductionInitLoc[key + ":" + std::to_string(for_count)];
                std::cout << "key: " << key << std::endl;
                for (size_t i = 0; i < arr.size(); ++i) {
                    std::cout << "arr[" << i << "]: " << arr[i];
                    int v = arr[i];

                    // Check for invalid value '3'
                    if (v == 3) {
                        llvm::errs() << "Error: Reduction variable should be processed in is_reduction_loop case\n";
                        std::exit(EXIT_FAILURE);
                    }

                    // Update condition trackers
                    if (v == 1) {
                        has_one[i] = true;
                    }
                    if (v == 2) {
                        has_two[i] = true;
                    }
                    if (v != -1) {
                        all_minus_one[i] = false;
                    }
                    if (v != 0) {
                        all_zero[i] = false;
                    }
                }
                std::cout << std::endl;
            }

            // Step 3: Finalize blocksplit_vector based on accumulated conditions
            std::vector<int> blocksplit_vector(stmts_for_blocksplit.size(), 0);
            int count_access = 0;
            for (size_t i = 0; i < vec_size; i++) {
                if (has_one[i]) {
                    continue; // If any position has 1, skip it
                }else if (has_two[i]) {
                    blocksplit_vector[count_access] = 2; // If any position has 2, set it to 2
                } else if (all_minus_one[i]) {
                    blocksplit_vector[count_access] = -1; // If all positions are -1, set it to -1
                } else if (all_zero[i]) {
                    blocksplit_vector[count_access] = 0; // If all positions are 0, set it to 0
                }
                count_access++;
            }
            //print blocksplit_vector

            std::vector<tvm::tir::Stmt> blockrealize_stmts;
           
            bool has_view = PointerInitMap[for_count].size() > 0;

            if (has_view) {
              auto block_node = tvm::runtime::make_object<tvm::tir::BlockNode>();
              block_node->name_hint = "block" + std::to_string(block_name_count);
              block_name_count++;
              //stmts_for_blocksplit 전부 다 body로
              block_node->body      = tvm::tir::SeqStmt(stmts_for_blocksplit);
              for (auto match_buffer : PointerInitMap[for_count]) {
                  block_node->match_buffers.push_back(match_buffer);
              }
            
              tvm::tir::Block block(block_node);
              auto block_realize_node = tvm::runtime::make_object<tvm::tir::BlockRealizeNode>();
              // 2-1) iter_values: 실제 이 Block이 실행될 때
              //      For 루프 변수(i) 값을 넘겨주어야 함
              if(!is_start_zero){
                block_realize_node->iter_values = { index_var_offset };
              }
              else{
                block_realize_node->iter_values = { index_var };
              }
              // 2-2) predicate: 어떤 조건에서 실행되는가?
              //      단순 무조건 True인 경우는 tir::const_true() 사용
              block_realize_node->predicate = tvm::tir::const_true();
              // 2-3) block 연결
              block_realize_node->block = block;
              // BlockRealize 객체
              tvm::tir::Stmt block_realize = tvm::tir::BlockRealize(block_realize_node);
              blockrealize_stmts.push_back(block_realize);
            }

            else{
              for (int i = 0; i < blocksplit_vector.size(); i++) {
                  std::cout << blocksplit_vector[i] << " ";
                  if (blocksplit_vector[i] == 1) {
                      //pass this iter
                      continue;
                  }
                  else if (blocksplit_vector[i] == 2) {
                      //blocksplit
                      blockrealize_stmts.push_back(stmts_for_blocksplit[i]);
                  }
                  else if (blocksplit_vector[i] == 0) {
                      //blocksplit
                      blockrealize_stmts.push_back(stmts_for_blocksplit[i]);
                  }
                  else if (blocksplit_vector[i] == -1) {
                      //blocksplit
                        auto block_node = tvm::runtime::make_object<tvm::tir::BlockNode>();
                        block_node->name_hint = "block" + std::to_string(block_name_count);
                        block_name_count++;
                        block_node->body      = stmts_for_blocksplit[i];
                        for (auto match_buffer : PointerInitMap[for_count]) {
                            block_node->match_buffers.push_back(match_buffer);
                        }
                      
                        tvm::tir::Block block(block_node);
                        auto block_realize_node = tvm::runtime::make_object<tvm::tir::BlockRealizeNode>();
                        // 2-1) iter_values: 실제 이 Block이 실행될 때
                        //      For 루프 변수(i) 값을 넘겨주어야 함
                        if(!is_start_zero){
                          block_realize_node->iter_values = { index_var_offset };
                        }
                        else{
                          block_realize_node->iter_values = { index_var };
                        }
                        // 2-2) predicate: 어떤 조건에서 실행되는가?
                        //      단순 무조건 True인 경우는 tir::const_true() 사용
                        block_realize_node->predicate = tvm::tir::const_true();
                        // 2-3) block 연결
                        block_realize_node->block = block;
                        // BlockRealize 객체
                        tvm::tir::Stmt block_realize = tvm::tir::BlockRealize(block_realize_node);
                        blockrealize_stmts.push_back(block_realize);
                  }
              }
            }
            std::cout << std::endl;
            std::cout << "blockrealize_stmts size: " << blockrealize_stmts.size() << std::endl;
            tvm::tir::Stmt blocksplitbodyStmt;
            if (blockrealize_stmts.size() == 1) {
                blocksplitbodyStmt = blockrealize_stmts[0];
            } else {
                blocksplitbodyStmt = tvm::tir::SeqStmt(blockrealize_stmts);
            }

            is_reduction_loop = "";
            for_count--;
            NestedForloopIndex.pop_back();

            if (!end_is_num){
                // index_var = index_var - start
                // tvm::tir::Var index_var_bound = tvm::tir::Var(index_var->name_hint + "_bound", tvm::DataType::Int(32));
                return tvm::tir::LetStmt(index_var_bound, end, tvm::tir::For(index_var, start, index_var_bound, tvm::tir::ForKind::kSerial, blocksplitbodyStmt));

            }

            return tvm::tir::For(index_var, start, end, tvm::tir::ForKind::kSerial, blocksplitbodyStmt);
        }


    }


    tvm::tir::Stmt VisitCompoundStmt(const clang::CompoundStmt* body, bool is_for_loop = false) {

        // 자식중에 declstmt가 몇번째에 있는지를 확인하고, 만약 declstmt가 있다면 그 이후의 stmt들을 먼저 처리하고 declstmt에 input으로 전달
        std::vector<tvm::tir::Stmt> stmts;

        // 모든 자식 문장을 순회하며 변환
        int cnt = 0;
        for (const clang::Stmt* Child : body->children()) {
            if (is_for_loop){
              for (auto& [key, vec] : ReductionInitLoc) {
                  //check if key have for_count after ":"
                  if (key.find(":") != std::string::npos) {
                      // ":" 이후의 문자열 추출
                      std::string key_for_count = key.substr(key.find(":") + 1);
                      // 추출한 문자열이 for_count와 같은지 확인
                      if (key_for_count == std::to_string(for_count)) {
                          vec.push_back(-1);  // vector에 0 추가
                      }
                  }
              }
            }
            tvm::tir::Stmt stmt = std::get<tvm::tir::Stmt>(Visit_Stmt(Child));
            //stmt is T.evalute(0) then skip
            if (stmt->IsInstance<tvm::tir::EvaluateNode>()) {
                auto eval_node = stmt.as<tvm::tir::EvaluateNode>();
                if (const auto* int_imm = eval_node->value.as<tvm::tir::IntImmNode>()) {
                    if (int_imm->value == 0 || int_imm->value == 1) {
                        // pop_back vec
                        for (auto& [key, vec] : ReductionInitLoc) {
                            if (key.find(":") != std::string::npos) {
                                std::string key_for_count = key.substr(key.find(":") + 1);
                                if (key_for_count == std::to_string(for_count)) {
                                    vec.pop_back();
                                }
                            }
                        }
                        continue;
                    }
                }
            }
            stmts.push_back(stmt);
        }

        // 먼저 ReductionInitLoc을 확인하여 1이 있는 key 찾기 
        std::map<std::string, int> index_for_init;
        // std::vector<int> index_for_init;
        if (is_for_loop) {
            for (auto& [var_key, op] : ReductionMap) {
                std::string loc_key = var_key + ":" + std::to_string(for_count);
                std::string loc_key_next = var_key + ":" + std::to_string(for_count + 1);
                // ReductionInitLoc에 loc_key가 있는지 확인
                if (ReductionInitLoc.find(loc_key) == ReductionInitLoc.end()) {
                    std::cerr << "ReductionInitLoc에 " << loc_key << "가 존재하지 않습니다." << std::endl;
                    continue;
                }

                std::vector<int> vec = ReductionInitLoc[loc_key];
                //print vec
                std::cout << "loc_key " <<  loc_key <<std::endl;
                for (int i = 0; i < vec.size(); i++) {

                    std::cout << vec[i] << " ";
                }
                std::cout << std::endl;
                
                auto it_2 = std::find(vec.begin(), vec.end(), 2); // 2 찾기
                auto it_3 = std::find(vec.begin(), vec.end(), 3); // 3 찾기

                // 1. it에 3가 있으면, loc_key_prev의 마지막 요소를 2으로 바꿈
                if (it_3 != vec.end()) {
                    if (for_count >= 2) { // for_count가 2 이상일 때만
                        std::string loc_key_prev = var_key + ":" + std::to_string(for_count - 1);
                        
                        // 이전 loc_key가 ReductionInitLoc에 있는지 확인
                        auto prev_it = ReductionInitLoc.find(loc_key_prev);
                        if (prev_it != ReductionInitLoc.end()) {
                            std::vector<int>& prev_vec = prev_it->second;
                            if (!prev_vec.empty()) {
                                prev_vec.back() = 2;
                                std::cout << "loc_key_prev (" << loc_key_prev << ")의 마지막 요소를 2으로 변경했습니다." << std::endl;
                            } else {
                                std::cout << "loc_key_prev (" << loc_key_prev << ")의 벡터가 비어 있습니다." << std::endl;
                            }
                        } else {
                            std::cout << "이전 loc_key(" << loc_key_prev << ")가 ReductionInitLoc에 존재하지 않습니다." << std::endl;
                        }
                    } else {
                        std::cout << "for_count가 2 미만이므로 loc_key_prev를 수정하지 않습니다." << std::endl;
                    }
                }

                 // 2. it에 2이 있는지 확인
                if (it_2 != vec.end()) {
                    // 2이 있으면, 2 이전에서 가장 가까운 1의 위치를 찾음
                    // 1. it_2 위치를 찾음
                    size_t index_2 = std::distance(vec.begin(), it_2);
                    
                    // 2. it_2 이전 부분에서 1을 찾음
                    bool found = false;
                    size_t closest_1_index = 0;
                    for (size_t i = index_2; i > 0; --i) { // index_3부터 0까지 역순으로 탐색
                        if (vec[i - 1] == 1) {
                            closest_1_index = i - 1;
                            found = true;
                            break;
                        }
                    }

                    if (found) {
                        index_for_init[var_key] = closest_1_index;
                        // index_for_init.push_back(closest_1_index);
                        std::cout << "2 이전에서 가장 가까운 1의 위치: " << closest_1_index << std::endl;
                    }else {
                        // 2이 있는데 1이 없는 경우
                        if (for_count >= 2) { // 4. for_count가 2 이상일 때만
                            std::string loc_key_prev = var_key + ":" + std::to_string(for_count - 1);
                            
                            // 이전 loc_key가 ReductionInitLoc에 있는지 확인
                            auto prev_it = ReductionInitLoc.find(loc_key_prev);
                            if (prev_it != ReductionInitLoc.end()) {
                                std::vector<int>& prev_vec = prev_it->second;
                                if (!prev_vec.empty()) {
                                    prev_vec.back() = 2;
                                    std::cout << "loc_key_prev (" << loc_key_prev << ")의 마지막 요소를 2으로 변경했습니다." << std::endl;
                                } else {
                                    std::cout << "loc_key_prev (" << loc_key_prev << ")의 벡터가 비어 있습니다." << std::endl;
                                }
                            } else {
                                std::cout << "이전 loc_key(" << loc_key_prev << ")가 ReductionInitLoc에 존재하지 않습니다." << std::endl;
                            }
                        } else {
                            std::cout << "for_count가 2 미만이므로 loc_key_prev를 수정하지 않습니다." << std::endl;
                        }
                    }
                }

                // 추가적인 로직이 필요하면 여기에 작성
            }
        }

        //index_for_init 이 1 이상이면
        std::vector<int> remove_index;
        if (index_for_init.size() > 0) {
           
            // index_for_init에 있는 값들을 순회하며 stmts에서 해당 위치의 Stmt를 찾아 init_stmts에 추가하고 stmts에서 제거
            for (auto [key, index] : index_for_init) {
                ReductionInitStmt[key] = stmts[index];
                remove_index.push_back(index);          
            }
            // std::vector<tvm::tir::Stmt> init_stmts;
            // for (size_t i = 0; i < index_for_init.size(); ++i) {
            //     size_t index = index_for_init[i];
            //     if (index < stmts.size()) {
            //         init_stmts.push_back(stmts[index]);
            //         stmts.erase(stmts.begin() + index);
            //     }
            // }
            // if (init_stmts.size() > 1) {
            //     ReductionInitStmt[for_count] = tvm::tir::SeqStmt(init_stmts);
            // }
            // else {
            //     ReductionInitStmt[for_count] = init_stmts[0];
            // }
        }
        //sort remove_index
        std::sort(remove_index.begin(), remove_index.end());
        //remove index
        for (int i = remove_index.size() - 1; i >= 0; --i) {
            stmts.erase(stmts.begin() + remove_index[i]);

        }

        
        // 모든 문장들을 하나의 SeqStmt로 합침
        if (!stmts.empty()) {
            if (stmts.size() == 1) {
                // 스테이트먼트가 하나만 있는 경우, SeqStmt 사용을 피하고 해당 스테이트먼트를 직접 반환
                return stmts[0];
            } else {
                // 여러 개의 스테이트먼트가 있는 경우, SeqStmt로 합침
                return tvm::tir::SeqStmt(stmts);
            }
        } else {
            // 자식 문장이 없는 경우, 빈 Evaluate 문장을 반환
            return tvm::tir::Evaluate(0);
        }
    }

    ExprOrStmt VisitBinaryOperator(const clang::BinaryOperator *BO) {
        tvm::PrimExpr left = std::get<tvm::PrimExpr>(Visit_Stmt(BO->getLHS())); 
        tvm::PrimExpr right = std::get<tvm::PrimExpr>(Visit_Stmt(BO->getRHS()));   
        switch (BO->getOpcode()) {
            case clang::BO_Add:
                return tvm::tir::Add(left, right);
                break;
            case clang::BO_Sub:
                return tvm::tir::Sub(left, right);
                break;
            case clang::BO_Mul:
                return tvm::tir::Mul(left, right);
                // return tvm::tir::Evaluate(tvm::tir::Mul(left, right));
                break;
            case clang::BO_Div:
                return tvm::tir::Div(left, right);
                break;
            // 다른 연산자들에 대해서도 유사하게 처리
            case clang::BO_Assign: {
                std::cout << "left: " << left << std::endl;
                std::cout << "right: " << right << std::endl;
                //check right is not integer or variable

                //check left is ReductionVariables
                bool reduction_var = false;
                std::string reduction_op; 
                std::string var_name;
                if (const auto* var = left.as<tvm::tir::VarNode>()) {
                    var_name = var->name_hint;
                    auto it = ReductionMap.find(var_name);
                    if (it != ReductionMap.end()) {
                        reduction_var = true;
                        reduction_op = it->second;
                        std::cout << "VarNode is a reduction variable with key: " << it->first << std::endl;
                        std::cout << "VarNode is a reduction variable with value: " << it->second << std::endl;
                    }
                } else if (const auto* buffer_load = left.as<tvm::tir::BufferLoadNode>()) {
                    var_name = buffer_load->buffer->name;
                    for (auto it = ReductionMap.begin(); it != ReductionMap.end(); ++it) {
                        std::cout << it->first << " " << it->second << std::endl;
                    }
                    auto it = ReductionMap.find(var_name);
                    if (it != ReductionMap.end()) {
                        reduction_var = true;
                        reduction_op = it->second;
                        std::cout << "BufferLoad is a reduction variable with key: " << it->first << std::endl;
                        std::cout << "BufferLoad is a reduction variable with value: " << it->second << std::endl;
                    }
                }

                bool is_reduction;
                std::string target_op_type;
                if (reduction_op =="operator+"){
                   is_reduction = reduction_var && (right.as<tvm::tir::AddNode>());
                   target_op_type = "Add";
                } else if (reduction_op =="operator-"){
                   is_reduction = reduction_var && (right.as<tvm::tir::SubNode>());
                   target_op_type = "Sub";
                } else if (reduction_op =="operator*"){
                   is_reduction = reduction_var && (right.as<tvm::tir::MulNode>());
                   target_op_type = "Mul";
                } 
                // else if (reduction_op =="operator/"){
                  //  is_reduction = reduction_var && (right.as<tvm::tir::DivNode>());
                // } 
                else if (reduction_op =="min"){
                   is_reduction = reduction_var && (right.as<tvm::tir::MinNode>());
                   target_op_type = "Min";
                } else if (reduction_op =="max"){
                   is_reduction = reduction_var && (right.as<tvm::tir::MaxNode>());
                   target_op_type = "Max";
                } else {
                    is_reduction = false;
                }
                
                if (is_reduction) {
                    // ReductionChecker 인스턴스 생성 및 표현식 방문
                    ReductionChecker checker(left, target_op_type);
                    checker(right); // operator() 호출
                    std::cout << "is_reduction: " << is_reduction << std::endl;
                    if (checker.found) {
                        std::cout << "reduction detected\n";

                        // var name이 ReductionInitStmt에 있는지 확인
                        std::string reduced_var_name = var_name;
                        int count = 0;
                        while(ReductionInitStmt.find(reduced_var_name) != ReductionInitStmt.end()) {
                            reduced_var_name = var_name + "@" + std::to_string(count);
                            count++;
                        }

                        if (is_reduction_loop.empty()){
                            is_reduction_loop = reduced_var_name;   
                        }
                        else{
                            is_reduction_loop = is_reduction_loop + "|" + reduced_var_name;
                        }
                        //여기서 부터.
                        tvm::tir::Region region;
                        for (const auto& dim : BufferMap[var_name]->shape) {
                            region.push_back(tvm::Range::FromMinExtent(
                                tvm::tir::make_const(dim.dtype(), 0),  // 시작점 (min) = 0
                                dim                                   // 길이 (extent) = dim
                            ));
                        }
                        tvm::tir::BufferRegion buffer_region(BufferMap[var_name], region);                                                 
                        ReductionInitLoc[reduced_var_name+":"+ std::to_string(for_count)].back()  = 3;
                        tvm::tir::Var init_var = input_param_tmp[var_name]; 
                        const auto* buffer_load = left.as<tvm::tir::BufferLoadNode>();
                        // tvm::tir::Stmt init_stmt = tvm::tir::BufferStore(
                        //     buffer_load->buffer,       // 저장할 대상 버퍼
                        //     tvm::tir::BufferLoad(      // BufferLoad로 읽은 값을 다시 저장
                        //         buffer_load->buffer, 
                        //         buffer_load->indices
                        //     ),
                        //     buffer_load->indices       // 동일한 인덱스를 사용
                        // );
                        //T.evaluate(0)
                        tvm::tir::Stmt init_stmt = tvm::tir::Evaluate(1);
                        ReductionInitStmt[reduced_var_name] = init_stmt;
                    }
                }else if(reduction_var){
                    //init reduction variable
                    std::string reduced_var_name = var_name;
                    int count = 0;
                    bool in_reductionmap = true;
                    while(ReductionInitStmt.find(reduced_var_name) != ReductionInitStmt.end()) {
                        reduced_var_name = var_name + "@" + std::to_string(count);
                        //reductionmap 에 있는지 확인
                        auto it = ReductionMap.find(reduced_var_name);
                        if (it == ReductionMap.end()) {
                            in_reductionmap = false;
                            break;
                        }
                        count++;
                    }
                    if (in_reductionmap)
                        ReductionInitLoc[reduced_var_name+":"+ std::to_string(for_count)].back() = 1;
                }

                if (auto bufferLoad = left.as<tvm::tir::BufferLoadNode>()) {
                  //find buffer in input_param_buffer_tmp using bufferLoad->buffer
                  tvm::tir::Var find_var;
                  for (auto it = input_param_buffer_tmp.begin(); it != input_param_buffer_tmp.end(); ) {
                      if (it->second == bufferLoad->buffer) {
                          find_var = it->first;
                          break;
                      } else {
                          ++it; // 다음 요소로 이동
                      }
                  }
                  //check find_var in change_var
                  for (auto it = change_var.begin(); it != change_var.end(); ) {
                      if (VarEqual(it->first, find_var)) {
                          it->second = true;
                          break;
                      } else {
                          ++it; // 다음 요소로 이동
                      }
                  }

                  return tvm::tir::BufferStore(bufferLoad->buffer, right, bufferLoad->indices);
                }
                else if (auto var = left.as<tvm::tir::VarNode>()) {
// if (auto var_right = right.as<tvm::tir::VarNode>()) {
//         // Destination buffer directly from BufferMap
//         auto dst_buffer_it = BufferMap.find(var->name_hint);
//         if (dst_buffer_it != BufferMap.end()) {
//             tvm::tir::Buffer dst_buffer = dst_buffer_it->second;

//             // Source buffer directly from BufferMap
//             auto src_buffer_it = BufferMap.find(var_right->name_hint);
//             if (src_buffer_it != BufferMap.end()) {
//                 tvm::tir::Buffer src_buffer = src_buffer_it->second;

//                 int64_t buffer_size = 1;

//                 // 버퍼 크기 계산 (shape)
//                 for (const auto& dim : src_buffer->shape) {
//                     if (auto intImm = dim.as<tvm::IntImmNode>()) {
//                         buffer_size *= intImm->value;
//                     } else {
//                         LOG(FATAL) << "Buffer shape must be static for loop-based copy.";
//                     }
//                 }

//                 // 루프 변수 선언
//                 tvm::tir::Var idx("idx", tvm::runtime::DataType::Int(32));

//                 // 인덱스 배열 생성
//                 tvm::Array<tvm::PrimExpr> indices = {idx};

//                 // 루프 기반 복사 생성
//                 auto loop_body = tvm::tir::For(
//                     idx,                                                 // Loop variable
//                     tvm::IntImm(tvm::runtime::DataType::Int(32), 0),     // Start
//                     tvm::IntImm(tvm::runtime::DataType::Int(32), buffer_size), // End
//                     tvm::tir::ForKind::kSerial,                          // For loop type
//                     tvm::tir::BufferStore(                               // Store operation
//                         dst_buffer,                                      // Destination buffer
//                         tvm::tir::BufferLoad(src_buffer, indices),       // Load from source buffer
//                         indices                                          // Indices for destination buffer
//                     )
//                 );

//                 auto dummy_stmt = tvm::tir::Evaluate(tvm::IntImm(tvm::runtime::DataType::Int(32), 1)); // 의미 없는 빈 평가

//                 // SeqStmt로 감싸기
//                 auto wrapped_body = tvm::tir::SeqStmt({
//                     dummy_stmt,  // 의미 없는 스테이트먼트
//                     loop_body    // 원래 루프 바디
//                 });

//                 return wrapped_body;

//             } else {
//                 LOG(FATAL) << "Source buffer not found for var: " << var_right->name_hint;
//             }
//         } else {
//             LOG(FATAL) << "Destination buffer not found for var: " << var->name_hint;
//         }
//     }
                  auto varIt = IndexVarMap.find(var->name_hint);
                  if (varIt != IndexVarMap.end()) {
                    return tvm::tir::LetStmt(varIt->second, right, tvm::tir::Evaluate(0));
                  }
                }
                break;
            }
            case clang::BO_LT:
                return tvm::tir::LT(left, right);
                break;
            case clang::BO_LE:
                return tvm::tir::LE(left, right);
                break;
            case clang::BO_GT:
                return tvm::tir::GT(left, right);
                break;
            case clang::BO_GE:
                return tvm::tir::GE(left, right);
                break;
            case clang::BO_EQ:
                return tvm::tir::EQ(left, right);
                break;
            case clang::BO_NE:
                return tvm::tir::NE(left, right);
                break;
            //&&
            case clang::BO_LAnd:
                return tvm::tir::And(left, right);
                break;
            //||
            case clang::BO_LOr:
                return tvm::tir::Or(left, right);
                break;
            //%
            case clang::BO_Rem:
                return tvm::tir::Mod(left, right);
                break;
            
            default:
                llvm::errs() << "Unsupported binary operator.\n";
                return tvm::tir::Evaluate(tvm::IntImm(tvm::DataType::Int(32), 0));
        }
    }
    ExprOrStmt VisitCompoundAssignOperator(const clang::BinaryOperator *CAO) {
        tvm::PrimExpr left = std::get<tvm::PrimExpr>(Visit_Stmt(CAO->getLHS())); 
        tvm::PrimExpr right = std::get<tvm::PrimExpr>(Visit_Stmt(CAO->getRHS())); 
        llvm::errs() << "CompoundAssignOperator----------------------\n";      
        
        if (const auto* bufferLoad = left.as<tvm::tir::BufferLoadNode>()) {
            tvm::tir::Var find_var;
            for (auto it = input_param_buffer_tmp.begin(); it != input_param_buffer_tmp.end(); ) {
                if (it->second == bufferLoad->buffer) {
                    find_var = it->first;
                    break;
                } else {
                    ++it; // 다음 요소로 이동
                }
            }
            //check find_var in change_var
            for (auto it = change_var.begin(); it != change_var.end(); ) {
                if (VarEqual(it->first, find_var)) {
                    it->second = true;
                    break;
                } else {
                    ++it; // 다음 요소로 이동
                }
            }

            bool is_reduction = false;
            std::string reduction_op; 
            std::string buffer_name = bufferLoad->buffer->name;
            for (auto it = ReductionMap.begin(); it != ReductionMap.end(); ++it) {
                std::cout << it->first << " " << it->second << std::endl;
            }
            auto it = ReductionMap.find(buffer_name);
            if (it != ReductionMap.end()) {
                is_reduction = true;
                reduction_op = it->second;
                std::cout << "BufferLoad is a reduction variable with key: " << it->first << std::endl;
                std::cout << "BufferLoad is a reduction variable with value: " << it->second << std::endl;
            }
            

            switch (CAO->getOpcode()) {
                case clang::BO_AddAssign:
                    if (is_reduction && reduction_op == "operator+") {
                        std::string reduced_var_name = buffer_name;
                        int count = 0;
                        while(ReductionInitStmt.find(reduced_var_name) != ReductionInitStmt.end()) {
                            reduced_var_name = buffer_name + "@" + std::to_string(count);
                            count++;
                        }
                        if (is_reduction_loop.empty()){
                            is_reduction_loop = reduced_var_name;   
                        }
                        else{
                            is_reduction_loop = is_reduction_loop + "|" + reduced_var_name;
                        }
                        //여기서 부터.
                                                          
                        ReductionInitLoc[reduced_var_name+":"+ std::to_string(for_count)].back()  = 3;
                        // tvm::tir::Stmt init_stmt = tvm::tir::BufferStore(
                        //     bufferLoad->buffer,       // 저장할 대상 버퍼
                        //     tvm::tir::BufferLoad(      // BufferLoad로 읽은 값을 다시 저장
                        //         bufferLoad->buffer, 
                        //         bufferLoad->indices
                        //     ),
                        //     bufferLoad->indices       // 동일한 인덱스를 사용
                        // );
                        tvm::tir::Stmt init_stmt = tvm::tir::Evaluate(1);
                        ReductionInitStmt[reduced_var_name] = init_stmt;
                    }
                    else if (is_reduction) {
                        std::string reduced_var_name = buffer_name;
                        int count = 0;
                        while(ReductionInitStmt.find(reduced_var_name) != ReductionInitStmt.end()) {
                            reduced_var_name = buffer_name + "@" + std::to_string(count);
                            count++;
                        }
                        ReductionInitLoc[reduced_var_name+":"+ std::to_string(for_count)].back() = 1;
                    }
                    return tvm::tir::BufferStore(bufferLoad->buffer, 
                                                tvm::tir::Add(left, right), 
                                                bufferLoad->indices);
                case clang::BO_SubAssign:
                    if (is_reduction && reduction_op == "operator-") {
                        std::string reduced_var_name = buffer_name;
                        int count = 0;
                        while(ReductionInitStmt.find(reduced_var_name) != ReductionInitStmt.end()) {
                            reduced_var_name = buffer_name + "@" + std::to_string(count);
                            count++;
                        }
                        if (is_reduction_loop.empty()){
                            is_reduction_loop = reduced_var_name;   
                        }
                        else{
                            is_reduction_loop = is_reduction_loop + "|" + reduced_var_name;
                        }                         
                        ReductionInitLoc[reduced_var_name+":"+ std::to_string(for_count)].back()  = 3;
                        // tvm::tir::Stmt init_stmt = tvm::tir::BufferStore(
                        //     bufferLoad->buffer,       // 저장할 대상 버퍼
                        //     tvm::tir::BufferLoad(      // BufferLoad로 읽은 값을 다시 저장
                        //         bufferLoad->buffer, 
                        //         bufferLoad->indices
                        //     ),
                        //     bufferLoad->indices       // 동일한 인덱스를 사용
                        // );
                        tvm::tir::Stmt init_stmt = tvm::tir::Evaluate(1);
                        ReductionInitStmt[reduced_var_name] = init_stmt;
                    }
                    else if (is_reduction) {
                        std::string reduced_var_name = buffer_name;
                        int count = 0;
                        while(ReductionInitStmt.find(reduced_var_name) != ReductionInitStmt.end()) {
                            reduced_var_name = buffer_name + "@" + std::to_string(count);
                            count++;
                        }
                        ReductionInitLoc[reduced_var_name+":"+ std::to_string(for_count)].back() = 1;
                    }
                    return tvm::tir::BufferStore(bufferLoad->buffer, 
                                                tvm::tir::Sub(left, right), 
                                                bufferLoad->indices);
                case clang::BO_MulAssign:
                    if (is_reduction && reduction_op == "operator*") {
                        std::string reduced_var_name = buffer_name;
                        int count = 0;
                        while(ReductionInitStmt.find(reduced_var_name) != ReductionInitStmt.end()) {
                            reduced_var_name = buffer_name + "@" + std::to_string(count);
                            count++;
                        }
                        if (is_reduction_loop.empty()){
                            is_reduction_loop = reduced_var_name;   
                        }
                        else{
                            is_reduction_loop = is_reduction_loop + "|" + reduced_var_name;
                        }                         
                        ReductionInitLoc[reduced_var_name+":"+ std::to_string(for_count)].back()  = 3;
                        // tvm::tir::Stmt init_stmt = tvm::tir::BufferStore(
                        //     bufferLoad->buffer,       // 저장할 대상 버퍼
                        //     tvm::tir::BufferLoad(      // BufferLoad로 읽은 값을 다시 저장
                        //         bufferLoad->buffer, 
                        //         bufferLoad->indices
                        //     ),
                        //     bufferLoad->indices       // 동일한 인덱스를 사용
                        // );
                        tvm::tir::Stmt init_stmt = tvm::tir::Evaluate(1);
                        ReductionInitStmt[reduced_var_name] = init_stmt;
                    }
                    else if (is_reduction) {
                        std::string reduced_var_name = buffer_name;
                        int count = 0;
                        while(ReductionInitStmt.find(reduced_var_name) != ReductionInitStmt.end()) {
                            reduced_var_name = buffer_name + "@" + std::to_string(count);
                            count++;
                        }
                        ReductionInitLoc[reduced_var_name+":"+ std::to_string(for_count)].back() = 1;
                    }
                    return tvm::tir::BufferStore(bufferLoad->buffer, 
                                                tvm::tir::Mul(left, right), 
                                                bufferLoad->indices);
                case clang::BO_DivAssign:
                    // if (is_reduction && reduction_op == "operator/") {
                    //     is_reduction_loop = buffer_name;
                                                    
                    //     ReductionInitLoc[buffer_name+":"+ std::to_string(for_count)].back()  = 3;
                    //     tvm::tir::Stmt init_stmt = tvm::tir::BufferStore(
                    //         bufferLoad->buffer,       // 저장할 대상 버퍼
                    //         tvm::tir::BufferLoad(      // BufferLoad로 읽은 값을 다시 저장
                    //             bufferLoad->buffer, 
                    //             bufferLoad->indices
                    //         ),
                    //         bufferLoad->indices       // 동일한 인덱스를 사용
                    //     );
                    //     ReductionInitStmt[buffer_name] = init_stmt;
                    // }
                    // else if (is_reduction) {
                    //     ReductionInitLoc[buffer_name+":"+ std::to_string(for_count)].back() = 1;
                    // }
                    return tvm::tir::BufferStore(bufferLoad->buffer, 
                                                tvm::tir::Div(left, right), 
                                                bufferLoad->indices);
            }
        } 
        // else if (const auto* var = left.as<tvm::tir::VarNode>()) {
        //     tvm::PrimExpr updatedValue;
        //     switch (CAO->getOpcode()) {
        //         case clang::BO_AddAssign:
        //             updatedValue = tvm::tir::Add(left, right);
        //             break; 
        //         case clang::BO_SubAssign:
        //             updatedValue = tvm::tir::Sub(left, right);
        //             break;
        //         case clang::BO_MulAssign:
        //             updatedValue = tvm::tir::Mul(left, right);
        //             break;
        //     }
        //     auto varIt = IndexVarMap.find(var->name_hint);
        //     if (varIt != IndexVarMap.end()) {
        //       return tvm::tir::LetStmt(varIt->second, updatedValue, tvm::tir::Evaluate(0));
        //     }
        // }
    }
    

    tvm::PrimExpr Getarray_index(const clang::Expr *expr) {
        // if (const clang::IntegerLiteral *IL = llvm::dyn_cast<clang::IntegerLiteral>(expr)) {
        //     int value = IL->getValue().getSExtValue();
        //     return tvm::IntImm(tvm::DataType::Int(32), value);
        // }
        // //decl
        // else if (const clang::DeclRefExpr *DRE = llvm::dyn_cast<clang::DeclRefExpr>(expr)) {
        //     return std::get<tvm::PrimExpr>(VisitDeclRefExpr(DRE));
        // }
        // //implicitcast
        // else if (const clang::ImplicitCastExpr *ICE = llvm::dyn_cast<clang::ImplicitCastExpr>(expr)) {
        //     return std::get<tvm::PrimExpr>(VisitImplicitCastExpr(ICE));
        // }
        // //arraysubscript
        // else if (const clang::ArraySubscriptExpr *ASE = llvm::dyn_cast<clang::ArraySubscriptExpr>(expr)) {
        //     return std::get<tvm::PrimExpr>(VisitArraySubscriptExpr(ASE));
        // }
        return std::get<tvm::PrimExpr>(Visit_Stmt(expr));
        expr->dumpColor();
        throw std::runtime_error("Unsupported array index expression");
        // return tvm::IntImm(tvm::DataType::Int(32), 0);
    }

    // ExprOrStmt VisitImplicitCastExpr(const clang::ImplicitCastExpr *ICE) {
    //     const clang::Expr *subExpr = ICE->getSubExpr();
    //     return Visit_Stmt(subExpr);
    // }
    ExprOrStmt VisitImplicitCastExpr(const clang::ImplicitCastExpr *ICE) {
        const clang::Expr *subExpr = ICE->getSubExpr();
        ExprOrStmt subExprResult = Visit_Stmt(subExpr);

        // 서브 표현식의 타입과 현재 표현식의 타입 가져오기
        clang::QualType srcType = subExpr->getType();
        clang::QualType destType = ICE->getType();

        // 타입이 동일한 경우, 서브 표현식의 결과를 그대로 반환
        if (srcType == destType) {
            return subExprResult;
        }

        // 타입이 다른 경우, 형변환 수행
        tvm::DataType srcDType = GetDataType(srcType);
        tvm::DataType destDType = GetDataType(destType);

        // subExprResult에서 tvm::PrimExpr 추출
        tvm::PrimExpr subExprPrim = std::get<tvm::PrimExpr>(subExprResult);

        // TIR에서 형변환 표현식 생성
        tvm::PrimExpr castExpr = tvm::cast(destDType, subExprPrim);

        return castExpr;
    }

    ExprOrStmt VisitCStyleCastExpr(const clang::CStyleCastExpr *CSC) {
        const clang::Expr *subExpr = CSC->getSubExpr();
        ExprOrStmt subExprResult = Visit_Stmt(subExpr);

        // 서브 표현식의 타입과 현재 표현식의 타입 가져오기
        clang::QualType srcType = subExpr->getType();
        clang::QualType destType = CSC->getType();

        // 타입이 동일한 경우, 서브 표현식의 결과를 그대로 반환
        if (srcType == destType) {
            return subExprResult;
        }

        // 타입이 다른 경우, 형변환 수행
        tvm::DataType srcDType = GetDataType(srcType);
        tvm::DataType destDType = GetDataType(destType);

        // subExprResult에서 tvm::PrimExpr 추출
        tvm::PrimExpr subExprPrim = std::get<tvm::PrimExpr>(subExprResult);

        // TIR에서 형변환 표현식 생성
        tvm::PrimExpr castExpr = tvm::cast(destDType, subExprPrim);

        return castExpr;
    }
    //VisitParenExpr
    ExprOrStmt VisitParenExpr(const clang::ParenExpr *PE) {
        return Visit_Stmt(PE->getSubExpr());
    }

    ExprOrStmt VisitConditionalOperator(const clang::ConditionalOperator *CO) {
        tvm::PrimExpr cond = std::get<tvm::PrimExpr>(Visit_Stmt(CO->getCond()));
        tvm::PrimExpr trueExpr = std::get<tvm::PrimExpr>(Visit_Stmt(CO->getTrueExpr()));
        tvm::PrimExpr falseExpr = std::get<tvm::PrimExpr>(Visit_Stmt(CO->getFalseExpr()));

        return tvm::tir::Select(cond, trueExpr, falseExpr);
    }
    
    ExprOrStmt VisitIfStmt(const clang::IfStmt *IS) {
        // 조건식 방문 및 PrimExpr로 변환
        tvm::PrimExpr cond = std::get<tvm::PrimExpr>(Visit_Stmt(IS->getCond()));

        // 'then' 블록 방문 및 Stmt로 변환
        tvm::tir::Stmt thenStmt = std::get<tvm::tir::Stmt>(Visit_Stmt(IS->getThen()));

        // 'else' 블록이 존재하는 경우, 방문 및 Stmt로 변환
        tvm::tir::Stmt elseStmt;
        if (IS->getElse()) {
            elseStmt = std::get<tvm::tir::Stmt>(Visit_Stmt(IS->getElse()));
        } else {
            // Else 블록이 없는 경우, Evaluate(0)을 사용하여 빈 else 블록을 명시적으로 표현
            elseStmt = {};
        }

        // TVM TIR IfThenElse 구조 생성
        return tvm::tir::IfThenElse(cond, thenStmt, elseStmt);
    }

    ExprOrStmt VisitArraySubscriptExpr(const clang::ArraySubscriptExpr *ASE) {
        // 배열 차원과 인덱스를 저장할 벡터
        std::vector<tvm::PrimExpr> indices;
        std::string arrayName;

        const clang::Expr *currentExpr = ASE;

        // 중첩된 ArraySubscriptExpr을 순환하면서 최하위 DeclRefExpr을 찾아 배열 이름을 추출
        while (const auto *subscriptExpr = clang::dyn_cast<clang::ArraySubscriptExpr>(currentExpr)) {
            // 인덱스 표현식 추출 및 변환
            const clang::Expr *indexExpr = subscriptExpr->getIdx();
            tvm::PrimExpr indexTIR = Getarray_index(indexExpr);  // 인덱스 표현식을 TIR로 변환
            indices.insert(indices.begin(), indexTIR);  // 최하위 인덱스부터 벡터에 삽입
            currentExpr = subscriptExpr->getBase()->IgnoreImpCasts();
        }

        // DeclRefExpr 또는 MemberExpr에서 배열 이름 추출
        if (const clang::DeclRefExpr *DRE = clang::dyn_cast<clang::DeclRefExpr>(currentExpr)) {
            if (const clang::ValueDecl *VD = DRE->getDecl()) {
                arrayName = VD->getNameAsString();
            }
        } else if (const clang::MemberExpr *ME = clang::dyn_cast<clang::MemberExpr>(currentExpr)) {
            // 구조체 멤버 접근 처리
            std::string structName;
            std::string memberName = ME->getMemberDecl()->getNameAsString();
            
            if (const clang::DeclRefExpr *structDRE = clang::dyn_cast<clang::DeclRefExpr>(ME->getBase()->IgnoreImpCasts())) {
                structName = structDRE->getDecl()->getNameAsString();
            }

            if (!structName.empty() && !memberName.empty()) {
                arrayName = structName + "." + memberName;
            } else {
                llvm::errs() << "Error: Failed to extract struct and member names.\n";
            }
        }
        
        if (arrayName.empty()) {
            throw std::runtime_error("Buffer with name " + arrayName + " not found or not properly declared.");
        }else if(BufferMap.find(arrayName) == BufferMap.end()){
            //add arrayName to BufferMap
            // check currentExpr type
            if (const clang::DeclRefExpr *DRE = clang::dyn_cast<clang::DeclRefExpr>(currentExpr)){
                if (const clang::VarDecl *Var = clang::dyn_cast<clang::VarDecl>(DRE->getDecl()))  {
                    //fill 
                    std::string varName = Var->getNameAsString();
                    clang::QualType varType = Var->getType();
                    if (varType->isArrayType()) {
                        // 배열 타입인 경우
                        std::vector<tvm::PrimExpr> shape = GetShape(varType);
                        std::vector<tvm::PrimExpr> user_provided_shape;
                        if (ShapeMap.find(varName) != ShapeMap.end()) {
                          user_provided_shape = ShapeMap[varName];
                        }

                        if (!user_provided_shape.empty() && !AreShapesEqual(shape, user_provided_shape)) {
                            llvm::errs() << "Error: User-provided shape does not match the actual shape of the array\n";
                            std::exit(EXIT_FAILURE);;
                        }
                        
          
                        auto elementType = clang::QualType(varType->getArrayElementTypeNoTypeQual(), 0);
                        tvm::DataType dtype = GetDataType(elementType);
                        tvm::tir::Buffer buffer = tvm::tir::decl_buffer(shape, dtype, varName);

                        // 맵 업데이트
                        tvm::tir::Var var = tvm::tir::Var(varName, tvm::DataType::Handle());
                        // input_param_tmp[varName] = buffer->data;
                        // input_param_buffer_tmp[buffer->data] = buffer;
                        input_param_tmp[varName] = var;
                        input_param_buffer_tmp[var] = buffer;

                        BufferMap[varName] = buffer;

                        std::cout << "Buffer for array '" << varName << "' added to BufferMap.\n";
                    }
                    else if (varType->isPointerType()) {
                        std::vector<tvm::PrimExpr> user_provided_shape;
                        if (ShapeMap.find(varName) != ShapeMap.end()) {
                          user_provided_shape = ShapeMap[varName];
                        }
  
                        if (user_provided_shape.empty()) {
                            // 포인터 변수의 경우, shape가 비어 있으면 동적 크기로 처리
                            std::vector<tvm::PrimExpr> initialShape; // 초기 shape 설정
                            tvm::tir::Var initialSizeVar("size_" + varName, tvm::DataType::Int(32));
                            initialShape.push_back(initialSizeVar);

                            // 첫 번째 포인터 처리를 시작으로 버퍼 생성
                            tvm::tir::Buffer buffer = CreateNestedBuffer(varType, varName, initialShape);

                            // 생성된 버퍼와 관련 변수를 저장
                            tvm::tir::Var var(varName, tvm::DataType::Handle());
                            input_param_tmp[varName] = var;
                            input_param_buffer_tmp[var] = buffer;
                            BufferMap[varName] = buffer;
                        }
                        else {
                            // 사용자가 제공한 shape를 사용하여 버퍼 생성
                            //element type 추출
                            clang::QualType elementType = varType->getPointeeType();
                            tvm::DataType dtype = GetDataType(elementType);
                            tvm::tir::Buffer buffer = tvm::tir::decl_buffer(user_provided_shape, dtype, varName);
                            // input_params.push_back(buffer->data);
                            tvm::tir::Var var(varName,tvm::DataType::Handle());
                            input_param_tmp[varName] = var;
                            input_param_buffer_tmp[var] = buffer;

                            // input_param_tmp[varName] = buffer->data;
                            // input_param_buffer_tmp[buffer->data] = buffer;
                            BufferMap[varName] = buffer;
                        }
        
                        std::cout << "Buffer for pointer '" << varName << "' added to BufferMap.\n";
                    }
                }
            }
        }

        // 배열 이름에 해당하는 Buffer 참조
        tvm::tir::Buffer buffer = BufferMap[arrayName];

        // Buffer에서 특정 위치 값을 로드하는 TIR 표현식 생성
        return tvm::tir::BufferLoad(buffer, indices);
    }

    ExprOrStmt VisitMemberExpr(const clang::MemberExpr *ME) {
    // 구조체 이름과 멤버 이름 추출
    std::string structName;
    std::string memberName = ME->getMemberDecl()->getNameAsString();

    // Base가 DeclRefExpr인지 확인 (예: st)
    if (const clang::DeclRefExpr *structDRE = llvm::dyn_cast<clang::DeclRefExpr>(ME->getBase()->IgnoreImpCasts())) {
        structName = structDRE->getDecl()->getNameAsString();
    }

    if (!structName.empty() && !memberName.empty()) {
        // 멤버 이름 생성 (예: "st.a")
        std::string fullName = structName + "." + memberName;
        llvm::errs() << "Accessing member: " << fullName << "\n";
        if(BufferMap.find(fullName) != BufferMap.end()){
            // 배열 이름에 해당하는 Buffer 참조
            tvm::tir::Buffer buffer = BufferMap[fullName];

            // Buffer에서 특정 위치 값을 로드하는 TIR 표현식 생성
            return tvm::tir::BufferLoad(buffer, {0});
        } else {
            throw std::runtime_error("Error: Buffer with name '" + fullName + "' not found in BufferMap.");
        }

    } else {
        llvm::errs() << "Failed to extract struct or member name.\n";
        std::exit(EXIT_FAILURE);;
    }

}

    void Visit_Stmt_for_index(const Stmt *S) {
        // ForStmt인지 확인
        if (const ForStmt *FS = dyn_cast<ForStmt>(S)) {
            // 루프 초기화 변수 얻기
            FS->getInit()->dumpColor();
            tvm::tir::Var index_var = processindexvar(FS->getInit());
            std::cout << "For loop init variable: " << index_var->name_hint << std::endl;
            
            // 루프 바디에 대해서도 재귀적으로 처리 (자식 노드를 탐색)
            if (const Stmt *body = FS->getBody()) {
                if (const CompoundStmt *CS = dyn_cast<CompoundStmt>(body)) {
                    for (const Stmt *child : CS->children()) {
                        Visit_Stmt_for_index(child);  // 재귀적으로 자식 노드를 탐색
                    }
                } else {
                    Visit_Stmt_for_index(body);  // 재귀적으로 자식 노드를 탐색
                }
            }
        }
        else{
        // 자식 노드가 존재하는 경우 반복문을 재귀적으로 방문
          for (const Stmt *child : S->children()) {
              Visit_Stmt_for_index(child);  // 자식 노드를 방문하여 초기화 값 탐색
          }
        }
        
    }
    
    ExprOrStmt Visit_Stmt(const Stmt *S) {
        if (const ForStmt *FS = dyn_cast<ForStmt>(S)) {
          llvm::errs() << "Forstmt\n";
          return VisitForStmt(FS);
        }
        //binop
        else if (const clang::BinaryOperator *BO = llvm::dyn_cast<clang::BinaryOperator>(S)) {
            if (BO->isCompoundAssignmentOp()) {
              llvm::errs() << "CompoundAssignmentOperator_start\n";
                ExprOrStmt result = VisitCompoundAssignOperator(BO);
                llvm::errs() << "CompoundAssignmentOperator_end\n";
                return result;
            }
            else{
                llvm::errs() << "BinaryOperator_start\n";
                ExprOrStmt result = VisitBinaryOperator(BO);
                llvm::errs() << "BinaryOperator_end\n";
                return result;
            }
        }
        else if (const clang::MemberExpr *ME = llvm::dyn_cast<clang::MemberExpr>(S)) {
            llvm::errs() << "MemberExpr_start\n";
            ExprOrStmt result = VisitMemberExpr(ME);
            llvm::errs() << "MemberExpr_end\n";
            return result;
        }
        else if (const ArraySubscriptExpr *ASE = dyn_cast<ArraySubscriptExpr>(S)) {
            llvm::errs() << "ArraySubscriptExpr_start\n";
            ExprOrStmt result = VisitArraySubscriptExpr(ASE);
            llvm::errs() << "ArraySubscriptExpr_end\n";
            return result;  // ASE를 처리하는 특별한 방문 함수 호출
        }
        //integerliteral
        else if (const clang::IntegerLiteral *IL = llvm::dyn_cast<clang::IntegerLiteral>(S)) {
            llvm::errs() << "IntegerLiteral_start\n";
            ExprOrStmt result = VisitIntegerLiteral(IL);
            llvm::errs() << "IntegerLiteral_end\n";
            return result;
        }
        else if (const clang::FloatingLiteral *FL = llvm::dyn_cast<clang::FloatingLiteral>(S)) {
            llvm::errs() << "FloatingLiteral_start\n";
            ExprOrStmt result = VisitFloatingLiteral(FL);
            llvm::errs() << "FloatingLiteral_end\n";
            return result;
        }
        //implicitcast
        else if (const clang::ImplicitCastExpr *ICE = llvm::dyn_cast<clang::ImplicitCastExpr>(S)) {
            llvm::errs() << "ImplicitCastExpr_start\n";
            ExprOrStmt result = VisitImplicitCastExpr(ICE);
            llvm::errs() << "ImplicitCastExpr_end\n";
            return result;
        }
        //CStyleCastExpr
        else if (const clang::CStyleCastExpr *CCE = llvm::dyn_cast<clang::CStyleCastExpr>(S)) {
            llvm::errs() << "CStyleCastExpr_start\n";
            ExprOrStmt result = VisitCStyleCastExpr(CCE);
            llvm::errs() << "CStyleCastExpr_end\n";
            return result;
        }
        
        //declref
        else if (const clang::DeclRefExpr *DRE = llvm::dyn_cast<clang::DeclRefExpr>(S)) {
            llvm::errs() << "DeclRefExpr_start\n";
            ExprOrStmt result = VisitDeclRefExpr(DRE);
            llvm::errs() << "DeclRefExpr_end\n";
            return result;
        }
        //declstmt
        else if (const clang::DeclStmt *DS = llvm::dyn_cast<clang::DeclStmt>(S)) {
            llvm::errs() << "DeclStmt_start\n";
            ExprOrStmt result = VisitDeclStmt(DS);
            llvm::errs() << "DeclStmt_end\n";
            return result;
        }
        else if (const clang::CallExpr *CE = llvm::dyn_cast<clang::CallExpr>(S)) {
            llvm::errs() << "CallExpr_start\n";
            ExprOrStmt result = VisitCallExpr(CE);
            llvm::errs() << "CallExpr_end\n";
            return result;
        }
        else if (const clang::UnaryOperator *UO = llvm::dyn_cast<clang::UnaryOperator>(S)) {
            llvm::errs() << "UnaryOperator_start\n";
            ExprOrStmt result = VisitUnaryOperator(UO);
            llvm::errs() << "UnaryOperator_end\n";
            return result;
        }
        //parenexpr
        else if (const clang::ParenExpr *PE = llvm::dyn_cast<clang::ParenExpr>(S)) {
            llvm::errs() << "ParenExpr_start\n";
            ExprOrStmt result = VisitParenExpr(PE);
            llvm::errs() << "ParenExpr_end\n";
            return result;
        }
        //attribute stmt
        else if (const clang::AttributedStmt *AS = llvm::dyn_cast<clang::AttributedStmt>(S)) {
            llvm::errs() << "AttributedStmt_start\n";
            ExprOrStmt result = VisitAttributedStmt(AS);
            llvm::errs() << "AttributedStmt_end\n";
            return result;
        }
        else if(const clang::ConditionalOperator *CO = llvm::dyn_cast<clang::ConditionalOperator>(S)){
            llvm::errs() << "ConditionalOperator_start\n";
            ExprOrStmt result = VisitConditionalOperator(CO);
            llvm::errs() << "ConditionalOperator_end\n";
            return result;
        }
        //if stmt
        else if (const clang::IfStmt *IS = llvm::dyn_cast<clang::IfStmt>(S)) {
            llvm::errs() << "IfStmt_start\n";
            ExprOrStmt result = VisitIfStmt(IS);
            llvm::errs() << "IfStmt_end\n";
            return result;
        }
        else if (const clang::CompoundStmt *CS = llvm::dyn_cast<clang::CompoundStmt>(S)) {
            llvm::errs() << "CompoundStmt_start\n";
            ExprOrStmt result = VisitCompoundStmt(CS);
            llvm::errs() << "CompoundStmt_end\n";
            return result;
        }
        //bool
        else if (const clang::CXXBoolLiteralExpr *BLE = llvm::dyn_cast<clang::CXXBoolLiteralExpr>(S)) {
            llvm::errs() << "BoolLiteral_start\n";
            ExprOrStmt result = VisitCXXBoolLiteralExpr(BLE);
            llvm::errs() << "BoolLiteral_end\n";
            return result;
        }
        //OMP related directive
        // else if
        //error
        else {
            llvm::errs() << "Unsupported Stmt\n";
            S->dumpColor();
            return tvm::tir::Stmt();
        }
    }

    tvm::tir::PrimFunc VisitChild(const Stmt *S,std::string MainFilePath, std::vector<std::string> PrivateVarList) {
        if (S) {
            // S->dumpColor();
            for (const Stmt *Child : S->children()) {
                if (const Stmt *Child = dyn_cast<Stmt>(S)) {
                    tvm::tir::Stmt body = std::get<tvm::tir::Stmt>(Visit_Stmt(Child));
                    std::cout << body << std::endl;
                  
                    
                    for (auto it = input_param_buffer_tmp.begin(); it != input_param_buffer_tmp.end(); ++it) {
                        //find it->first in change_var and check it->second, if there is no it->first in change_var, set input_param_buffer
                        bool in_change_var = true;
                        // for (auto it2 = change_var.begin(); it2 != change_var.end(); ++it2) {
                        //     if (VarEqual(it->first, it2->first)) {
                        //         std::cout << "change_var: " << it2->first << " " << it2->second << std::endl;
                        //         if (it2->second) {
                        //             in_change_var = true;
                        //         }
                        //         else{
                        //             in_change_var = false;
                        //         }
                        //         break;
                        //     }
                        // }
                        if (in_change_var) {
                            std::cout << "input_param_buffer_tmp: " << it->first << " " << it->second << std::endl;
                            input_param_buffer.Set(it->first, it->second);
                        }  
                        input_buffer.push_back(it->second->data);
                      
                    }

                    for(auto it = input_param_tmp.begin(); it != input_param_tmp.end(); ++it){
                        input_params.push_back(it->second);
                    }
                    //add attr to function
                    tvm::tir::PrimFunc func(input_params, body, tvm::VoidType(), input_param_buffer);
                    std::cout << func << std::endl;
                    //print ReductionInitStmt
                    for (auto it = ReductionInitStmt.begin(); it != ReductionInitStmt.end(); ++it) {
                        std::cout << "ReductionInitStmt: " << std::endl;
                        std::cout << it->first << std::endl;
                        std::cout << it->second << std::endl;
                    }
                   
                   if (!ReductionInitStmt.empty()) {
                        //add ReductionInitStmt to function
                          auto updated_body = BlockInitMutator(ReductionInitStmt,ReductionAxisMap,ReductionMetaData)(func->body);
                          func = tvm::tir::PrimFunc(func->params, updated_body, func->ret_type, func->buffer_map, func->attrs);
                    }
              
                  
                    // print input_param_buffer
                    SaveInputParamsToFile(input_params, input_param_buffer, VarTypeMap, MainFilePath + "_tvm_prim_func_params.txt");
                    
                    tvm::Array<tvm::String> private_var_list;
                    //iterate over PrivateVarList
                    for (auto it = PrivateVarList.begin(); it != PrivateVarList.end(); ++it) {
                        std::cout << "PrivateVarList: " << *it << std::endl;
                        private_var_list.push_back(tvm::String(*it));
                    }

                    func = tvm::WithAttr(func, "global_symbol", tvm::String("main"+std::to_string(EmitAutotuneOMPParallelDirectiveCallCount)));
                    func = tvm::WithAttr(func, "private", private_var_list);
                    func = tvm::WithAttr(func, "tir.noalias", tvm::Bool(true));
                    
                    std::cout << func << std::endl;
                    auto* root_block = func->body.as<tvm::tir::BlockNode>();
                    if (!func->body.as<tvm::tir::BlockNode>()) {
                        llvm::errs() << "body is not a block\n";
                        // Wrap the body into a Block if it's not already a Block
                        tvm::tir::Block block = tvm::tir::Block(
                            /* iter_vars */ {},
                            /* reads */ {},
                            /* writes */ {},
                            /* name_hint */ tvm::String("root"),
                            /* body */ func->body,
                            /* init */ tvm::runtime::Optional<tvm::tir::Stmt>(nullptr),
                            /* alloc_buffers */ alloc_buffers_array,
                            /* match_buffers */ {},
                            /* annotations */ {}
                        );
                        
                        
                        tvm::tir::BlockRealize block_realize = tvm::tir::BlockRealize(
                            {}, tvm::tir::const_true(), block);
                        tvm::tir::PrimFunc func_with_block(func->params, block_realize, func->ret_type, func->buffer_map);
                        func_with_block = tvm::WithAttr(func_with_block, "global_symbol", tvm::String("main"+std::to_string(EmitAutotuneOMPParallelDirectiveCallCount)));
                        func_with_block = tvm::WithAttr(func_with_block, "private", private_var_list);
                        func_with_block = tvm::WithAttr(func_with_block, "tir.noalias", tvm::Bool(true));
                        
                        return func_with_block;
                    }
        
                    
                }
                // else{
                    // Visit_Expr(Child);
                // }
                // return tvm::tir::Stmt();
            }
        }
        // return tvm::tir::Stmt();
    }
    

    
    void processIndexVariable(const Stmt *S) {
        if (S) {
            S->dumpColor();
            for (const Stmt *Child : S->children()) {
                if (const Stmt *Child = dyn_cast<Stmt>(S)) {
                    Visit_Stmt_for_index(Child);
                    break;
                }
                
            }
        }
    }

    tvm::tir::Buffer CreateNestedBuffer(clang::QualType qualType, const std::string& varName, std::vector<tvm::PrimExpr> shape) {
        if (qualType->isPointerType()) {
            // Pointee type을 분석하여 다음 차원의 shape를 준비합니다.
            clang::QualType pointeeType = qualType->getPointeeType();
            tvm::DataType dtype = GetDataType(pointeeType);

            if (pointeeType->isPointerType()) {
                // 다음 포인터 차원에 대한 변수와 shape 추가
                std::string newVarName = varName + "_ptr";
                tvm::tir::Var newDimVar("size_" + newVarName, tvm::DataType::Int(32));
                std::vector<tvm::PrimExpr> newShape = shape;
                newShape.push_back(newDimVar);

                // 재귀 호출로 내부 버퍼 생성
                return CreateNestedBuffer(pointeeType, newVarName, newShape);
            } else {
                // 최종 데이터 타입에 도달했을 때 버퍼 생성
                return tvm::tir::decl_buffer(shape, dtype, varName);
            }
        } else {
            throw std::runtime_error("Expected a pointer type for buffer creation.");
        }
    }
    // void CreateNestedBuffer(clang::QualType qualType, const std::string& varName, std::vector<tvm::PrimExpr> initialShape) {
    //     if (qualType->isPointerType()) {
    //         clang::QualType pointeeType = qualType->getPointeeType();
    //         tvm::DataType dtype = GetDataType(pointeeType);

    //         // 현재 레벨의 버퍼 생성
    //         tvm::tir::Buffer buffer = tvm::tir::decl_buffer(initialShape, dtype, varName);
    //         tvm::tir::Var var(varName, tvm::DataType::Handle());
    //         input_param_tmp[varName] = var;
    //         input_param_buffer_tmp[var] = buffer;
    //         BufferMap[varName] = buffer;

    //         if (pointeeType->isPointerType()) {
    //             // 다음 차원의 shape 준비
    //             std::string newVarName = varName + "_ptr";
    //             tvm::tir::Var newDimVar("size_" + newVarName, tvm::DataType::Int(32));
    //             std::vector<tvm::PrimExpr> newShape = {newDimVar};  // 다음 버퍼의 차원은 이 버퍼를 인덱싱하는 데 사용됩니다.

    //             // 하위 버퍼 생성
    //             CreateNestedBuffer(pointeeType, newVarName, newShape);

    //             // 부모 버퍼에서 하위 버퍼를 참조하는 연결 메커니즘 추가
    //             // 예를 들어, A[i] 접근 시 B 배열을 반환하도록 로직 구성 필요
    //         }
    //     } else {
    //         throw std::runtime_error("Expected a pointer type for buffer creation.");
    //     }
    // }



    bool AreShapesEqual(const std::vector<tvm::PrimExpr>& shape1, const std::vector<tvm::PrimExpr>& shape2) {
        if (shape1.size() != shape2.size()) {
            return false;
        }

        tvm::StructuralEqual structural_equal;
        for (size_t i = 0; i < shape1.size(); ++i) {
            if (!structural_equal(shape1[i], shape2[i])) {
                return false;
            }
        }

        return true;
    }
    void processVariable(const clang::VarDecl *varDecl, std::map<std::string,std::vector<tvm::PrimExpr>> VarSizeMap, std::map<std::string, std::string> ReductionVariables, std::map<std::string, std::pair<std::vector<std::string>, std::vector<std::string>>> ReductionAxis,    std::map<std::string, std::vector<std::pair<clang::ValueDecl*,clang::QualType>>> SoA_Member) {
        ShapeMap = VarSizeMap;
        ReductionMap = ReductionVariables;
        ReductionAxisMap = ReductionAxis;

        if (ReductionMap.empty()) {
            std::cout << "there is no reduction" << std::endl;
            ReductionMap["there is no reduction"] = "";
            // std::exit(EXIT_FAILURE);
        }
        std::string varName = varDecl->getNameAsString();
        std::cout << "var: " << varName << std::endl; 
        clang::QualType qualType = varDecl->getType();
        std::vector<tvm::PrimExpr> user_provided_shape; 
        if (VarSizeMap.find(varName) != VarSizeMap.end()) {
            user_provided_shape = VarSizeMap[varName];
        }
        VarTypeMap[varName] = qualType;

        if (const clang::DecayedType* decayedType = dyn_cast<clang::DecayedType>(qualType.getTypePtr())) {
            // 원본 배열 타입 얻기
            clang::QualType originalArrayType = decayedType->getOriginalType();
            
            originalArrayType.dump();
            //raise error
            // llvm::errs() << "Error: Unsupported array type\n";
            // 배열의 최종 원소 타입 추출
            clang::QualType elementType = originalArrayType;
            while (const clang::ArrayType* arrayType = dyn_cast<clang::ArrayType>(elementType.getTypePtr())) {
                elementType = arrayType->getElementType();
            }

            // 배열의 모양(shape) 추출          
            std::vector<tvm::PrimExpr> shape = GetShape(originalArrayType);
            if (!user_provided_shape.empty() && !AreShapesEqual(shape, user_provided_shape)) {
                llvm::errs() << "Error: User-provided shape does not match the actual shape of the array\n";
                std::exit(EXIT_FAILURE);;
            }
            // 최종 원소의 데이터 타입 얻기
            tvm::DataType dtype = GetDataType(elementType);
            
            std::cout << "var: " << varName << " dtype: " << dtype << std::endl;

            // 버퍼 선언
            tvm::tir::Buffer buffer = tvm::tir::decl_buffer(shape, dtype, varName);
            // input_params.push_back(buffer->data);
            tvm::tir::Var var(varName,tvm::DataType::Handle());

            // input_param_tmp[varName] = buffer->data;
            input_param_tmp[varName] = var;
            input_param_buffer_tmp[var] = buffer;
            BufferMap[varName] = buffer;
        }
        else if (qualType->isArrayType()) {
            std::vector<tvm::PrimExpr> shape = GetShape(qualType);
            if (!AreShapesEqual(shape, user_provided_shape)) {
                llvm::errs() << "Error: User-provided shape does not match the actual shape of the array\n";
                std::exit(EXIT_FAILURE);
            }
            auto elementType = clang::QualType(qualType->getArrayElementTypeNoTypeQual(), 0);

            while (elementType->isArrayType()) {
                elementType = clang::QualType(elementType->getArrayElementTypeNoTypeQual(),0);  // 배열의 내부 요소 타입 추출
            }

            tvm::DataType dtype = GetDataType(elementType);
            tvm::tir::Buffer buffer = tvm::tir::decl_buffer(shape, dtype, varName);
            // input_params.push_back(buffer->data);
            tvm::tir::Var var(varName,tvm::DataType::Handle());
            input_param_tmp[varName] = var;
            input_param_buffer_tmp[var] = buffer;

            // input_param_tmp[varName] = buffer->data;
            // input_param_buffer_tmp[buffer->data] = buffer;
            BufferMap[varName] = buffer;
        } 
        // else if (qualType->isPointerType()) {
        //     std::vector<tvm::PrimExpr> shape = GetShape(qualType);
            
        //     // shape가 비어 있으면 'Any' 타입을 사용
        //     if (shape.empty()) {
        //         tvm::tir::Var m("m", tvm::DataType::Int(32));
        //         shape.push_back(m);
        //         // shape.push_back(tvm::tir::Any());
        //     }

        //     clang::QualType pointeeType = qualType->getPointeeType();
            
      
        //     // 이중 포인터 처리
        //     if (pointeeType->isPointerType()) {
        //         tvm::tir::Var m("m", tvm::DataType::Int(32));
        //         tvm::tir::Var n("n", tvm::DataType::Int(32));

        //         // std::vector<tvm::PrimExpr> doublePointerShape = {tvm::tir::Any(), tvm::tir::Any()};
        //         std::vector<tvm::PrimExpr> doublePointerShape = {m, n};
        //         clang::QualType innerPointeeType = pointeeType->getPointeeType();
        //         tvm::DataType dtype = GetDataType(innerPointeeType);
                
        //         // 이중 포인터용 버퍼 선언
        //         tvm::tir::Buffer buffer = tvm::tir::decl_buffer(doublePointerShape, dtype, varName);
                
        //         // input_param_tmp[varName] = buffer->data;
        //         // input_param_buffer_tmp[buffer->data] = buffer;
        //         tvm::tir::Var var(varName,tvm::DataType::Handle());
        //         input_param_tmp[varName] = var;
        //         input_param_buffer_tmp[var] = buffer;
        //         BufferMap[varName] = buffer;
        //     } 
        //     // 단일 포인터 처리
        //     else {
        //         tvm::DataType dtype = GetDataType(pointeeType);
        //         tvm::tir::Buffer buffer = tvm::tir::decl_buffer(shape, dtype, varName);
                
        //         // input_param_tmp[varName] = buffer->data;
        //         // input_param_buffer_tmp[buffer->data] = buffer;
        //         tvm::tir::Var var(varName,tvm::DataType::Handle());
        //         input_param_tmp[varName] = var;
        //         input_param_buffer_tmp[var] = buffer;
        //         BufferMap[varName] = buffer;
        //     }
        // }

        else if (qualType->isPointerType()) {
            if (user_provided_shape.empty()) {
                // 포인터 변수의 경우, shape가 비어 있으면 동적 크기로 처리
                std::vector<tvm::PrimExpr> initialShape; // 초기 shape 설정
                tvm::tir::Var initialSizeVar("size_" + varName, tvm::DataType::Int(32));
                initialShape.push_back(initialSizeVar);

                // 첫 번째 포인터 처리를 시작으로 버퍼 생성
                tvm::tir::Buffer buffer = CreateNestedBuffer(qualType, varName, initialShape);

                // 생성된 버퍼와 관련 변수를 저장
                tvm::tir::Var var(varName, tvm::DataType::Handle());
                input_param_tmp[varName] = var;
                input_param_buffer_tmp[var] = buffer;
                BufferMap[varName] = buffer;
            }
            else {
                // 사용자가 제공한 shape를 사용하여 버퍼 생성
                //element type 추출
                clang::QualType elementType = qualType->getPointeeType();
                tvm::DataType dtype = GetDataType(elementType);
                tvm::tir::Buffer buffer = tvm::tir::decl_buffer(user_provided_shape, dtype, varName);
                // input_params.push_back(buffer->data);
                tvm::tir::Var var(varName,tvm::DataType::Handle());
                input_param_tmp[varName] = var;
                input_param_buffer_tmp[var] = buffer;

                // input_param_tmp[varName] = buffer->data;
                // input_param_buffer_tmp[buffer->data] = buffer;
                BufferMap[varName] = buffer;
            }
        } else if (qualType->isStructureType()) {

              for (int i = 0; i < SoA_Member[varName].size(); i++) {
                  // 멤버 이름 생성 (구조체 변수명 + 필드명)
                  std::string memberName = varName + "." + SoA_Member[varName][i].first->getNameAsString();
                  std::cout << "memberName: " << memberName << std::endl;
                  clang::QualType memberType =SoA_Member[varName][i].first->getType();
                  clang::QualType elementType = SoA_Member[varName][i].second;
                  // 멤버 변수 처리 (배열, 구조체, 기타 타입)
                  if (memberType->isArrayType()) {
                      // 배열 멤버 처리
                      std::vector<tvm::PrimExpr> shape = GetShape(elementType);

                      tvm::DataType dtype = GetDataType(clang::QualType(memberType->getArrayElementTypeNoTypeQual(), 0));
                      
                      tvm::tir::Buffer buffer = tvm::tir::decl_buffer(shape, dtype, memberName);

                      tvm::tir::Var var(memberName, tvm::DataType::Handle());
                      
                      input_param_tmp[memberName] = var;
                      input_param_buffer_tmp[var] = buffer;
                      BufferMap[memberName] = buffer;

                  } else if (memberType->isPointerType()) { 
                      std::vector<tvm::PrimExpr> shape = GetShape(elementType);

                      tvm::DataType dtype = GetDataType(memberType);
                      
                      tvm::tir::Buffer buffer = tvm::tir::decl_buffer(shape, dtype, memberName);

                      tvm::tir::Var var(memberName, tvm::DataType::Handle());
                      
                      input_param_tmp[memberName] = var;
                      input_param_buffer_tmp[var] = buffer;
                      BufferMap[memberName] = buffer;
                  }
                  else {
                      // 기타 멤버 처리
                      tvm::DataType dtype = GetDataType(memberType);
                      tvm::tir::Buffer buffer = tvm::tir::decl_buffer({1}, dtype, memberName);
                      tvm::tir::Var var(memberName, tvm::DataType::Handle());   
                      input_param_tmp[memberName] = var;
                      input_param_buffer_tmp[var] = buffer;
                      BufferMap[memberName] = buffer;
                  }
              }  
      }
        else {
          tvm::DataType dtype = GetDataType(qualType);

          // 변수의 데이터 타입이 스칼라(`int` 또는 `float`)인 경우 처리
          // 길이 1의 버퍼 생성
          tvm::Array<tvm::PrimExpr> shape = {1};
         
      
          tvm::tir::Var var(varName,dtype);

          // 함수의 입력 파라미터에 추가
          // input_params.push_back(var);
          input_param_tmp[varName] = var;

          // `input_param_buffer`에 매핑
          tvm::tir::Buffer buffer = tvm::tir::decl_buffer(
              shape,                         // 버퍼의 shape (길이 1)
              dtype,                         // 데이터 타입 (int 또는 float)
              varName
          );
          input_param_buffer_tmp[var] = buffer;
          change_var[var] = false;
          

          // `BufferMap` 또는 `BufferMap`에 버퍼 저장
          BufferMap[varName] = buffer;
      }      
    }
    struct VarCompare {
        bool operator()(const tvm::tir::Var& a, const tvm::tir::Var& b) const {
            // tvm::runtime::ObjectRef의 operator<를 사용하여 비교
            const tvm::runtime::ObjectRef& a_ref = static_cast<const tvm::runtime::ObjectRef&>(a);
            const tvm::runtime::ObjectRef& b_ref = static_cast<const tvm::runtime::ObjectRef&>(b);
            return a_ref < b_ref;
        }
    };
    bool VarEqual(const tvm::tir::Var& a, const tvm::tir::Var& b) {
        return a.operator->() == b.operator->();
    }
    // 추가적으로 필요한 메서드 구현
    std::map<std::string, tvm::tir::Buffer> BufferMap;

    std::map<std::string, tvm::tir::Var> IndexVarMap;
    std::map<std::string, tvm::tir::Var> IndexVar_OffsetMap;
    // original type
    std::map<std::string, clang::QualType> VarTypeMap;

    std::map<tvm::tir::Var, tvm::tir::Buffer, VarCompare> input_param_buffer_tmp;
    std::map<std::string, tvm::tir::Var> input_param_tmp;
    std::map<tvm::tir::Var, bool, VarCompare> change_var;
    std::vector<tvm::tir::Stmt> alloc_stmts;
    tvm::Array<tvm::tir::Buffer> alloc_buffers_array;
    std::vector<std::string> declared_vars;

    
    tvm::runtime::Map<tvm::tir::Var, tvm::tir::Buffer> input_param_buffer = {};
    tvm::runtime::Array<tvm::tir::Var> input_params = {};
    tvm::runtime::Array<tvm::tir::Var> input_buffer = {};
    
    std::map<std::string,std::vector<tvm::PrimExpr>> ShapeMap;
    std::map<std::string, std::string> ReductionMap;
    std::map<std::string, std::pair<std::vector<std::string>, std::vector<std::string>>> ReductionAxisMap;
    std::map<std::string, std::pair<tvm::tir::Var ,tvm::Range>> ReductionMetaData;
    
    std::map<std::string, std::vector<int>> ReductionInitLoc;
    std::map<std::string, tvm::tir::Stmt> ReductionInitStmt;
    
    std::string is_reduction_loop = "";
    std::string current_loop_index = "";
    std::map<int,std::vector<tvm::tir::MatchBufferRegion>> PointerInitMap;
    std::vector<std::string> NestedForloopIndex;
    int block_name_count = 0;
    std::map<std::string, std::pair<int,int>> index_name_count;

    int for_count = 0;
  private:

    // 데이터 타입 추출
    tvm::DataType GetDataType(const clang::QualType &qualType) {
        if (qualType->isIntegerType()) {
          return tvm::DataType::Int(32);
            // return qualType->isSignedIntegerType() ? tvm::DataType::Int(32) : tvm::DataType::UInt(32);
        } else if (qualType->isDoubleType()) {
            return tvm::DataType::Float(64);
        } else if (qualType->isFloatingType()) {
            return tvm::DataType::Float(32);
        } else if (qualType->isPointerType()) {
            clang::QualType pointeeType = qualType->getPointeeType();
            return GetDataType(pointeeType);
        } else if (qualType->isBooleanType()) {
            return tvm::DataType::Bool();
        } else if (qualType->isArrayType()) {
            const clang::Type *type = qualType.getTypePtr(); // Get the raw Type pointer
            if (const clang::ArrayType *arrayType = llvm::dyn_cast<clang::ArrayType>(type)) {
                // Get the element type of the array
                clang::QualType elementType = arrayType->getElementType();
                // Recursively call GetDataType to determine the data type of the element
                return GetDataType(elementType);
            } else {
                throw std::runtime_error("Failed to cast Type to ArrayType.");
            }
        }else if (qualType->isConstantArrayType()) {
            const clang::Type *type = qualType.getTypePtr();
            if (const clang::ConstantArrayType *constArrayType = llvm::dyn_cast<clang::ConstantArrayType>(type)) {
                // Get the element type of the constant array
                clang::QualType elementType = constArrayType->getElementType();
                return GetDataType(elementType);
            } else {
                throw std::runtime_error("Failed to cast Type to ConstantArrayType.");
            }
        } else {
            throw std::runtime_error("Unhandled QualType.");
        }
    }

    // 차원 정보 추출
    std::vector<tvm::PrimExpr> GetShape(const clang::QualType &qualType) {
        std::vector<tvm::PrimExpr> shape;
        const clang::ArrayType* arrayType = qualType->getAsArrayTypeUnsafe();
        while (arrayType) {
            auto size = static_cast<const clang::ConstantArrayType*>(arrayType)->getSize().getZExtValue();
            shape.push_back(tvm::IntImm(tvm::DataType::Int(32), size));
            arrayType = arrayType->getElementType()->getAsArrayTypeUnsafe();
        }
        return shape;
    }
};


void LowerPrimFunc(tvm::tir::PrimFunc& func) {
    // 1. PrimFunc를 IRModule로 변환
    tvm::IRModule mod = tvm::IRModule::FromExpr(func);

    // 2. Lowering 과정에서 사용되는 Pass 리스트 생성
    tvm::Array<tvm::transform::Pass> passes = {
        // tvm::tir::transform::InjectPrefetch(),    // 메모리 접근 최적화
        // tvm::tir::transform::StorageFlatten(64, tvm::runtime::String("global")), // 메모리 평탄화
        // tvm::tir::transform::LowerThreadAllreduce(), // AllReduce 최적화
        // tvm::tir::transform::PerfectlyNestedLoops(), // 중첩 루프 최적화
        // tvm::tir::transform::ResolveWAR(),
        tvm::tir::transform::Simplify(),          // 코드 단순화
        // tvm::tir::transform::LoopPartition(),     // 루프 분할
        // tvm::tir::transform::LowerIntrin(),       // Intrinsics 변환
        // tvm::tir::transform::InstrumentBoundCheckers(), // 경계 검사
    };

    // 3. Sequential을 통해 Pass들을 적용
    tvm::transform::Sequential seq(passes);
    mod = seq(mod);  // IRModule에 Pass 적용

    // 4. 변환된 PrimFunc 추출
    func = tvm::Downcast<tvm::tir::PrimFunc>(mod->Lookup("main"+std::to_string(EmitAutotuneOMPParallelDirectiveCallCount)));

    // 최적화된 PrimFunc 출력
    std::cout << "Optimized PrimFunc:\n";
    std::cout << func << std::endl;
}



void processCapturedStmt(const CapturedStmt *CS, std::string MainFilePath, std::map<std::string,std::vector<tvm::PrimExpr>> VarSizeMap, std::map<std::string, std::string> ReductionVariables, std::map<std::string, std::pair<std::vector<std::string>, std::vector<std::string>>> ReductionAxis,    std::map<std::string, std::vector<std::pair<clang::ValueDecl*,clang::QualType>>> SoA_Member, std::vector<std::string> PrivateVarList) {
    TIRGeneratingVisitor Visitor;
    llvm::errs() << "CapturedStmt\n";
    for (auto &Capture : CS->captures()) {
        if (Capture.capturesVariable()) {
            const clang::VarDecl *capturedVar = Capture.getCapturedVar();
            //print capturedVar
            llvm::errs() << "capturedVar: " << capturedVar->getNameAsString() << "\n";
            Visitor.processVariable(capturedVar, VarSizeMap, ReductionVariables, ReductionAxis, SoA_Member);
        }
    }
    llvm ::errs() << "finish processVariable\n";
    Visitor.processIndexVariable(CS->getCapturedStmt());

    llvm::errs() << "finish processIndexVariable\n";
  

    size_t pos = MainFilePath.find_last_of('/');
    std::string directory = (pos != std::string::npos) ? MainFilePath.substr(0, pos) : MainFilePath; 

    tvm::tir::PrimFunc func = Visitor.VisitChild(CS->getCapturedStmt(), MainFilePath, PrivateVarList);

    LowerPrimFunc(func);

    std::ostringstream oss;
    oss << func;
    std::string func_str = oss.str();

    // T.reads와 T.writes 패턴을 삭제
    std::istringstream input_stream(func_str);
    std::ostringstream output_stream;
    std::string line;

    while (std::getline(input_stream, line)) {
        // T.read 또는 T.write 키워드를 포함한 줄 삭제
        if (line.find("T.reads") == std::string::npos && line.find("T.writes") == std::string::npos) {
            output_stream << line << "\n";  // 필터링된 줄만 출력 스트림에 추가
        }
    }

    // 결과 출력
    std::string modified_func_str = output_stream.str();
    std::cout << modified_func_str << std::endl;


    llvm ::errs() << "finish VisitChild\n";
    // std::string library_path = MainFilePath + "_preprocess_tvm.so";
    std::string tir_script_path = MainFilePath + "_tvm_prim_func.txt";
    // std::string output_so_path = directory + "_tvm_prim_func.so";
    llvm ::errs() << "finish VisitChild\n";
    std::ofstream outFile;
    if (EmitAutotuneOMPParallelDirectiveCallCount == 0) {
        outFile.open(tir_script_path, std::ios::out); // 새로 생성 (기존 내용 덮어쓰기)
        if (outFile.is_open()) {
            outFile << modified_func_str;
            std::cout << "PrimFunc saved to prim_func.txt (new file created)" << std::endl;
        } else {
            std::cerr << "Error: Could not open file for writing." << std::endl;
            return;
        }
    } else {
        outFile.open(tir_script_path, std::ios::app); // 이어서 작성
        if (outFile.is_open()) {
            outFile << modified_func_str;
            std::cout << "PrimFunc appended to prim_func.txt" << std::endl;
        } else {
            std::cerr << "Error: Could not open file for appending." << std::endl;
            return;
        }
    }

    EmitAutotuneOMPParallelDirectiveCallCount++;
    
    // std::string command = "python /root/llvm-project/TIR_to_so.py --library_path " + library_path + " --tir_script_path " + tir_script_path + " --output_so_path " + output_so_path;
    // llvm::errs() << "command: " << command << "\n"; 
    // system(command.c_str());
  
    
    // llvmir =tirtollvm(func)

    // Visitor.VisitReturnStmt(const_cast<CapturedStmt *>(CS));
    // Visitor.TraverseStmt(const_cast<CapturedStmt *>(CS));
    // Visitor.visitAllchildStmt(Visitor.root);
    // // PrintCapturedStmt(CS);
    // Visitor.printAllForStmts(Visitor.root);
    // bool found = false;
    // traverseAndPrintSingleStmt(CS->getCapturedStmt(), found);

    // tvm::tir::PrimFunc result;
    // bool isForStmt = false;

    // std::vector<std::vector<std::string>> matrix;
    // traverseAndConvertstruct(CS->getCapturedStmt(), 0, 0, -1, matrix);
    // printMatrixHierarchically(matrix, 0, -1);
    // // tvm::tir::Stmt tir_stmt = CreateTIRStmtFromMatrix(matrix, 0, -1);

    // // Output the TIR statement (for debugging purposes)
    // // std::cout << tir_stmt << std::endl;
    // tvm::tir::PrimFunc result = CreateMainFunc() ;
    // std::cout << result << std::endl;

    // // if (found) {
    // //     // Print the TIR
    // //     std::cout << result << std::endl;
    // // }
}


llvm::Function *
CodeGenFunction::GenerateOpenMPCapturedStmtFunction(const CapturedStmt &S,
                                                    SourceLocation Loc) {
  assert(
      CapturedStmtInfo &&
      "CapturedStmtInfo should be set when generating the captured function");
  const CapturedDecl *CD = S.getCapturedDecl();
  // Build the argument list.
  bool NeedWrapperFunction =
      getDebugInfo() && CGM.getCodeGenOpts().hasReducedDebugInfo();
  FunctionArgList Args;
  llvm::MapVector<const Decl *, std::pair<const VarDecl *, Address>> LocalAddrs;
  llvm::DenseMap<const Decl *, std::pair<const Expr *, llvm::Value *>> VLASizes;
  SmallString<256> Buffer;
  llvm::raw_svector_ostream Out(Buffer);
  Out << CapturedStmtInfo->getHelperName();
  if (NeedWrapperFunction)
    Out << "_debug__";
  FunctionOptions FO(&S, !NeedWrapperFunction, /*RegisterCastedArgsOnly=*/false,
                     Out.str(), Loc);
  llvm::Function *F = emitOutlinedFunctionPrologue(*this, Args, LocalAddrs,
                                                   VLASizes, CXXThisValue, FO);
  // F->print(llvm::errs());
  // CD->dumpColor();
  CodeGenFunction::OMPPrivateScope LocalScope(*this);
  for (const auto &LocalAddrPair : LocalAddrs) {
    if (LocalAddrPair.second.first) {
      LocalScope.addPrivate(LocalAddrPair.second.first,
                            LocalAddrPair.second.second);
    }
  }
  (void)LocalScope.Privatize();
  for (const auto &VLASizePair : VLASizes)
    VLASizeMap[VLASizePair.second.first] = VLASizePair.second.second;
  PGO.assignRegionCounters(GlobalDecl(CD), F);
  // F->print(llvm::errs());
  //juseong_checkpoint
  CapturedStmtInfo->EmitBody(*this, CD->getBody());
  // F->print(llvm::errs());
  (void)LocalScope.ForceCleanup();
  FinishFunction(CD->getBodyRBrace());
  if (!NeedWrapperFunction)
    return F;

  FunctionOptions WrapperFO(&S, /*UIntPtrCastRequired=*/true,
                            /*RegisterCastedArgsOnly=*/true,
                            CapturedStmtInfo->getHelperName(), Loc);
  CodeGenFunction WrapperCGF(CGM, /*suppressNewContext=*/true);
  WrapperCGF.CapturedStmtInfo = CapturedStmtInfo;
  Args.clear();
  LocalAddrs.clear();
  VLASizes.clear();
  llvm::Function *WrapperF =
      emitOutlinedFunctionPrologue(WrapperCGF, Args, LocalAddrs, VLASizes,
                                   WrapperCGF.CXXThisValue, WrapperFO);
  llvm::SmallVector<llvm::Value *, 4> CallArgs;
  auto *PI = F->arg_begin();
  for (const auto *Arg : Args) {
    llvm::Value *CallArg;
    auto I = LocalAddrs.find(Arg);
    if (I != LocalAddrs.end()) {
      LValue LV = WrapperCGF.MakeAddrLValue(
          I->second.second,
          I->second.first ? I->second.first->getType() : Arg->getType(),
          AlignmentSource::Decl);
      if (LV.getType()->isAnyComplexType())
        LV.setAddress(LV.getAddress().withElementType(PI->getType()));
      CallArg = WrapperCGF.EmitLoadOfScalar(LV, S.getBeginLoc());
    } else {
      auto EI = VLASizes.find(Arg);
      if (EI != VLASizes.end()) {
        CallArg = EI->second.second;
      } else {
        LValue LV =
            WrapperCGF.MakeAddrLValue(WrapperCGF.GetAddrOfLocalVar(Arg),
                                      Arg->getType(), AlignmentSource::Decl);
        CallArg = WrapperCGF.EmitLoadOfScalar(LV, S.getBeginLoc());
      }
    }
    CallArgs.emplace_back(WrapperCGF.EmitFromMemory(CallArg, Arg->getType()));
    ++PI;
  }
  CGM.getOpenMPRuntime().emitOutlinedFunctionCall(WrapperCGF, Loc, F, CallArgs);
  WrapperCGF.FinishFunction();
  return WrapperF;
}


llvm::Function *
CodeGenFunction::GenerateOpenMPCapturedStmtFunctionAutotune(const CapturedStmt &S,
                                                    SourceLocation Loc) {
  assert(
      CapturedStmtInfo &&
      "CapturedStmtInfo should be set when generating the captured function");
  // CapturedStmtInfo가 설정되어 있는지 확인 (설정되지 않았다면 에러 메시지 출력)

  const CapturedDecl *CD = S.getCapturedDecl();
  // CapturedDecl 객체를 가져옴

  // Build the argument list.
  bool NeedWrapperFunction =
      getDebugInfo() && CGM.getCodeGenOpts().hasReducedDebugInfo();
  // 디버그 정보가 필요하고, 간소화된 디버그 정보를 사용해야 하는 경우 Wrapper 함수가 필요

  FunctionArgList Args;
  llvm::MapVector<const Decl *, std::pair<const VarDecl *, Address>> LocalAddrs;
  llvm::DenseMap<const Decl *, std::pair<const Expr *, llvm::Value *>> VLASizes;
  // 함수 인자 리스트, 지역 변수 주소 맵, 가변 길이 배열 크기 맵 초기화

  SmallString<256> Buffer;
  llvm::raw_svector_ostream Out(Buffer);
  Out << CapturedStmtInfo->getHelperName();
  // Helper 함수 이름을 버퍼에 출력

  if (NeedWrapperFunction)
    Out << "_debug__";
  // 디버그 정보가 필요하면 이름에 "_debug__" 추가

  FunctionOptions FO(&S, !NeedWrapperFunction, /*RegisterCastedArgsOnly=*/false,
                     Out.str(), Loc);
  // FunctionOptions 객체 생성

  llvm::Function *F = emitOutlinedFunctionPrologue(*this, Args, LocalAddrs,
                                                   VLASizes, CXXThisValue, FO);
  // 주 함수의 프로로그 생성 및 함수 객체 반환

  // llvm::errs() << "Generated function:\n";
  // F->print(llvm::errs());
  // 생성된 함수 디버그 출력

  CodeGenFunction::OMPPrivateScope LocalScope(*this);
  for (const auto &LocalAddrPair : LocalAddrs) {
    if (LocalAddrPair.second.first) {
      LocalScope.addPrivate(LocalAddrPair.second.first,
                            LocalAddrPair.second.second);
    }
  }
  // 지역 변수 주소들을 OMPPrivateScope에 추가

  (void)LocalScope.Privatize();
  for (const auto &VLASizePair : VLASizes)
    VLASizeMap[VLASizePair.second.first] = VLASizePair.second.second;
  // 가변 길이 배열 크기들을 VLASizeMap에 추가

  PGO.assignRegionCounters(GlobalDecl(CD), F);
  // PGO(Program Global Optimizer)에서 지역 카운터 할당



  CapturedStmtInfo->EmitBody(*this, CD->getBody());
  // 캡처된 구문의 본문을 생성
  llvm::errs() << CD->getBody();

  // llvm::errs() << "Generated function:\n";
  // F->print(llvm::errs());
  
  (void)LocalScope.ForceCleanup();
  FinishFunction(CD->getBodyRBrace());
  // 함수 종료 처리 및 클린업


  if (!NeedWrapperFunction){
    // llvm::errs() << "Generated function:\n";
    // F->print(llvm::errs());
    return F;
  }
  // Wrapper 함수가 필요하지 않다면 생성된 함수 반환

  FunctionOptions WrapperFO(&S, /*UIntPtrCastRequired=*/true,
                            /*RegisterCastedArgsOnly=*/true,
                            CapturedStmtInfo->getHelperName(), Loc);
  // Wrapper 함수 옵션 설정

  CodeGenFunction WrapperCGF(CGM, /*suppressNewContext=*/true);
  WrapperCGF.CapturedStmtInfo = CapturedStmtInfo;
  // Wrapper 함수 CodeGenFunction 객체 생성 및 초기화

  Args.clear();
  LocalAddrs.clear();
  VLASizes.clear();
  // 인자 리스트 및 맵 초기화

  llvm::Function *WrapperF =
      emitOutlinedFunctionPrologue(WrapperCGF, Args, LocalAddrs, VLASizes,
                                   WrapperCGF.CXXThisValue, WrapperFO);
  // Wrapper 함수의 프로로그 생성 및 함수 객체 반환

  llvm::SmallVector<llvm::Value *, 4> CallArgs;
  auto *PI = F->arg_begin();
  for (const auto *Arg : Args) {
    llvm::Value *CallArg;
    auto I = LocalAddrs.find(Arg);
    if (I != LocalAddrs.end()) {
      LValue LV = WrapperCGF.MakeAddrLValue(
          I->second.second,
          I->second.first ? I->second.first->getType() : Arg->getType(),
          AlignmentSource::Decl);
      if (LV.getType()->isAnyComplexType())
        LV.setAddress(LV.getAddress().withElementType(PI->getType()));
      CallArg = WrapperCGF.EmitLoadOfScalar(LV, S.getBeginLoc());
    } else {
      auto EI = VLASizes.find(Arg);
      if (EI != VLASizes.end()) {
        CallArg = EI->second.second;
      } else {
        LValue LV =
            WrapperCGF.MakeAddrLValue(WrapperCGF.GetAddrOfLocalVar(Arg),
                                      Arg->getType(), AlignmentSource::Decl);
        CallArg = WrapperCGF.EmitLoadOfScalar(LV, S.getBeginLoc());
      }
    }
    CallArgs.emplace_back(WrapperCGF.EmitFromMemory(CallArg, Arg->getType()));
    ++PI;
  }
  // Wrapper 함수의 인자 리스트를 설정하고, 원래 함수 호출을 위한 인자들 준비

  CGM.getOpenMPRuntime().emitOutlinedFunctionCall(WrapperCGF, Loc, F, CallArgs);
  // OpenMP 런타임에서 Wrapper 함수로 원래 함수 호출

  WrapperCGF.FinishFunction();
  return WrapperF;
  // Wrapper 함수 종료 처리 및 반환
}
//===----------------------------------------------------------------------===//
//                              OpenMP Directive Emission
//===----------------------------------------------------------------------===//
void CodeGenFunction::EmitOMPAggregateAssign(
    Address DestAddr, Address SrcAddr, QualType OriginalType,
    const llvm::function_ref<void(Address, Address)> CopyGen) {
  // Perform element-by-element initialization.
  QualType ElementTy;

  // Drill down to the base element type on both arrays.
  const ArrayType *ArrayTy = OriginalType->getAsArrayTypeUnsafe();
  llvm::Value *NumElements = emitArrayLength(ArrayTy, ElementTy, DestAddr);
  SrcAddr = SrcAddr.withElementType(DestAddr.getElementType());

  llvm::Value *SrcBegin = SrcAddr.emitRawPointer(*this);
  llvm::Value *DestBegin = DestAddr.emitRawPointer(*this);
  // Cast from pointer to array type to pointer to single element.
  llvm::Value *DestEnd = Builder.CreateInBoundsGEP(DestAddr.getElementType(),
                                                   DestBegin, NumElements);

  // The basic structure here is a while-do loop.
  llvm::BasicBlock *BodyBB = createBasicBlock("omp.arraycpy.body");
  llvm::BasicBlock *DoneBB = createBasicBlock("omp.arraycpy.done");
  llvm::Value *IsEmpty =
      Builder.CreateICmpEQ(DestBegin, DestEnd, "omp.arraycpy.isempty");
  Builder.CreateCondBr(IsEmpty, DoneBB, BodyBB);

  // Enter the loop body, making that address the current address.
  llvm::BasicBlock *EntryBB = Builder.GetInsertBlock();
  EmitBlock(BodyBB);

  CharUnits ElementSize = getContext().getTypeSizeInChars(ElementTy);

  llvm::PHINode *SrcElementPHI =
      Builder.CreatePHI(SrcBegin->getType(), 2, "omp.arraycpy.srcElementPast");
  SrcElementPHI->addIncoming(SrcBegin, EntryBB);
  Address SrcElementCurrent =
      Address(SrcElementPHI, SrcAddr.getElementType(),
              SrcAddr.getAlignment().alignmentOfArrayElement(ElementSize));

  llvm::PHINode *DestElementPHI = Builder.CreatePHI(
      DestBegin->getType(), 2, "omp.arraycpy.destElementPast");
  DestElementPHI->addIncoming(DestBegin, EntryBB);
  Address DestElementCurrent =
      Address(DestElementPHI, DestAddr.getElementType(),
              DestAddr.getAlignment().alignmentOfArrayElement(ElementSize));

  // Emit copy.
  CopyGen(DestElementCurrent, SrcElementCurrent);

  // Shift the address forward by one element.
  llvm::Value *DestElementNext =
      Builder.CreateConstGEP1_32(DestAddr.getElementType(), DestElementPHI,
                                 /*Idx0=*/1, "omp.arraycpy.dest.element");
  llvm::Value *SrcElementNext =
      Builder.CreateConstGEP1_32(SrcAddr.getElementType(), SrcElementPHI,
                                 /*Idx0=*/1, "omp.arraycpy.src.element");
  // Check whether we've reached the end.
  llvm::Value *Done =
      Builder.CreateICmpEQ(DestElementNext, DestEnd, "omp.arraycpy.done");
  Builder.CreateCondBr(Done, DoneBB, BodyBB);
  DestElementPHI->addIncoming(DestElementNext, Builder.GetInsertBlock());
  SrcElementPHI->addIncoming(SrcElementNext, Builder.GetInsertBlock());

  // Done.
  EmitBlock(DoneBB, /*IsFinished=*/true);
}

void CodeGenFunction::EmitOMPCopy(QualType OriginalType, Address DestAddr,
                                  Address SrcAddr, const VarDecl *DestVD,
                                  const VarDecl *SrcVD, const Expr *Copy) {
  if (OriginalType->isArrayType()) {
    const auto *BO = dyn_cast<BinaryOperator>(Copy);
    if (BO && BO->getOpcode() == BO_Assign) {
      // Perform simple memcpy for simple copying.
      LValue Dest = MakeAddrLValue(DestAddr, OriginalType);
      LValue Src = MakeAddrLValue(SrcAddr, OriginalType);
      EmitAggregateAssign(Dest, Src, OriginalType);
    } else {
      // For arrays with complex element types perform element by element
      // copying.
      EmitOMPAggregateAssign(
          DestAddr, SrcAddr, OriginalType,
          [this, Copy, SrcVD, DestVD](Address DestElement, Address SrcElement) {
            // Working with the single array element, so have to remap
            // destination and source variables to corresponding array
            // elements.
            CodeGenFunction::OMPPrivateScope Remap(*this);
            Remap.addPrivate(DestVD, DestElement);
            Remap.addPrivate(SrcVD, SrcElement);
            (void)Remap.Privatize();
            EmitIgnoredExpr(Copy);
          });
    }
  } else {
    // Remap pseudo source variable to private copy.
    CodeGenFunction::OMPPrivateScope Remap(*this);
    Remap.addPrivate(SrcVD, SrcAddr);
    Remap.addPrivate(DestVD, DestAddr);
    (void)Remap.Privatize();
    // Emit copying of the whole variable.
    EmitIgnoredExpr(Copy);
  }
}

bool CodeGenFunction::EmitOMPFirstprivateClause(const OMPExecutableDirective &D,
                                                OMPPrivateScope &PrivateScope) {
  if (!HaveInsertPoint())
    return false;
  bool DeviceConstTarget =
      getLangOpts().OpenMPIsTargetDevice &&
      isOpenMPTargetExecutionDirective(D.getDirectiveKind());
  bool FirstprivateIsLastprivate = false;
  llvm::DenseMap<const VarDecl *, OpenMPLastprivateModifier> Lastprivates;
  for (const auto *C : D.getClausesOfKind<OMPLastprivateClause>()) {
    for (const auto *D : C->varlists())
      Lastprivates.try_emplace(
          cast<VarDecl>(cast<DeclRefExpr>(D)->getDecl())->getCanonicalDecl(),
          C->getKind());
  }
  llvm::DenseSet<const VarDecl *> EmittedAsFirstprivate;
  llvm::SmallVector<OpenMPDirectiveKind, 4> CaptureRegions;
  getOpenMPCaptureRegions(CaptureRegions, D.getDirectiveKind());
  // Force emission of the firstprivate copy if the directive does not emit
  // outlined function, like omp for, omp simd, omp distribute etc.
  bool MustEmitFirstprivateCopy =
      CaptureRegions.size() == 1 && CaptureRegions.back() == OMPD_unknown;
  for (const auto *C : D.getClausesOfKind<OMPFirstprivateClause>()) {
    const auto *IRef = C->varlist_begin();
    const auto *InitsRef = C->inits().begin();
    for (const Expr *IInit : C->private_copies()) {
      const auto *OrigVD = cast<VarDecl>(cast<DeclRefExpr>(*IRef)->getDecl());
      bool ThisFirstprivateIsLastprivate =
          Lastprivates.count(OrigVD->getCanonicalDecl()) > 0;
      const FieldDecl *FD = CapturedStmtInfo->lookup(OrigVD);
      const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(IInit)->getDecl());
      if (!MustEmitFirstprivateCopy && !ThisFirstprivateIsLastprivate && FD &&
          !FD->getType()->isReferenceType() &&
          (!VD || !VD->hasAttr<OMPAllocateDeclAttr>())) {
        EmittedAsFirstprivate.insert(OrigVD->getCanonicalDecl());
        ++IRef;
        ++InitsRef;
        continue;
      }
      // Do not emit copy for firstprivate constant variables in target regions,
      // captured by reference.
      if (DeviceConstTarget && OrigVD->getType().isConstant(getContext()) &&
          FD && FD->getType()->isReferenceType() &&
          (!VD || !VD->hasAttr<OMPAllocateDeclAttr>())) {
        EmittedAsFirstprivate.insert(OrigVD->getCanonicalDecl());
        ++IRef;
        ++InitsRef;
        continue;
      }
      FirstprivateIsLastprivate =
          FirstprivateIsLastprivate || ThisFirstprivateIsLastprivate;
      if (EmittedAsFirstprivate.insert(OrigVD->getCanonicalDecl()).second) {
        const auto *VDInit =
            cast<VarDecl>(cast<DeclRefExpr>(*InitsRef)->getDecl());
        bool IsRegistered;
        DeclRefExpr DRE(getContext(), const_cast<VarDecl *>(OrigVD),
                        /*RefersToEnclosingVariableOrCapture=*/FD != nullptr,
                        (*IRef)->getType(), VK_LValue, (*IRef)->getExprLoc());
        LValue OriginalLVal;
        if (!FD) {
          // Check if the firstprivate variable is just a constant value.
          ConstantEmission CE = tryEmitAsConstant(&DRE);
          if (CE && !CE.isReference()) {
            // Constant value, no need to create a copy.
            ++IRef;
            ++InitsRef;
            continue;
          }
          if (CE && CE.isReference()) {
            OriginalLVal = CE.getReferenceLValue(*this, &DRE);
          } else {
            assert(!CE && "Expected non-constant firstprivate.");
            OriginalLVal = EmitLValue(&DRE);
          }
        } else {
          OriginalLVal = EmitLValue(&DRE);
        }
        QualType Type = VD->getType();
        if (Type->isArrayType()) {
          // Emit VarDecl with copy init for arrays.
          // Get the address of the original variable captured in current
          // captured region.
          AutoVarEmission Emission = EmitAutoVarAlloca(*VD);
          const Expr *Init = VD->getInit();
          if (!isa<CXXConstructExpr>(Init) || isTrivialInitializer(Init)) {
            // Perform simple memcpy.
            LValue Dest = MakeAddrLValue(Emission.getAllocatedAddress(), Type);
            EmitAggregateAssign(Dest, OriginalLVal, Type);
          } else {
            EmitOMPAggregateAssign(
                Emission.getAllocatedAddress(), OriginalLVal.getAddress(), Type,
                [this, VDInit, Init](Address DestElement, Address SrcElement) {
                  // Clean up any temporaries needed by the
                  // initialization.
                  RunCleanupsScope InitScope(*this);
                  // Emit initialization for single element.
                  setAddrOfLocalVar(VDInit, SrcElement);
                  EmitAnyExprToMem(Init, DestElement,
                                   Init->getType().getQualifiers(),
                                   /*IsInitializer*/ false);
                  LocalDeclMap.erase(VDInit);
                });
          }
          EmitAutoVarCleanups(Emission);
          IsRegistered =
              PrivateScope.addPrivate(OrigVD, Emission.getAllocatedAddress());
        } else {
          Address OriginalAddr = OriginalLVal.getAddress();
          // Emit private VarDecl with copy init.
          // Remap temp VDInit variable to the address of the original
          // variable (for proper handling of captured global variables).
          setAddrOfLocalVar(VDInit, OriginalAddr);
          EmitDecl(*VD);
          LocalDeclMap.erase(VDInit);
          Address VDAddr = GetAddrOfLocalVar(VD);
          if (ThisFirstprivateIsLastprivate &&
              Lastprivates[OrigVD->getCanonicalDecl()] ==
                  OMPC_LASTPRIVATE_conditional) {
            // Create/init special variable for lastprivate conditionals.
            llvm::Value *V =
                EmitLoadOfScalar(MakeAddrLValue(VDAddr, (*IRef)->getType(),
                                                AlignmentSource::Decl),
                                 (*IRef)->getExprLoc());
            VDAddr = CGM.getOpenMPRuntime().emitLastprivateConditionalInit(
                *this, OrigVD);
            EmitStoreOfScalar(V, MakeAddrLValue(VDAddr, (*IRef)->getType(),
                                                AlignmentSource::Decl));
            LocalDeclMap.erase(VD);
            setAddrOfLocalVar(VD, VDAddr);
          }
          IsRegistered = PrivateScope.addPrivate(OrigVD, VDAddr);
        }
        assert(IsRegistered &&
               "firstprivate var already registered as private");
        // Silence the warning about unused variable.
        (void)IsRegistered;
      }
      ++IRef;
      ++InitsRef;
    }
  }
  return FirstprivateIsLastprivate && !EmittedAsFirstprivate.empty();
}

void CodeGenFunction::EmitOMPPrivateClause(
    const OMPExecutableDirective &D,
    CodeGenFunction::OMPPrivateScope &PrivateScope) {
  if (!HaveInsertPoint())
    return;
  llvm::DenseSet<const VarDecl *> EmittedAsPrivate;
  for (const auto *C : D.getClausesOfKind<OMPPrivateClause>()) {
    auto IRef = C->varlist_begin();
    for (const Expr *IInit : C->private_copies()) {
      const auto *OrigVD = cast<VarDecl>(cast<DeclRefExpr>(*IRef)->getDecl());
      if (EmittedAsPrivate.insert(OrigVD->getCanonicalDecl()).second) {
        const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(IInit)->getDecl());
        EmitDecl(*VD);
        // Emit private VarDecl with copy init.
        bool IsRegistered =
            PrivateScope.addPrivate(OrigVD, GetAddrOfLocalVar(VD));
        assert(IsRegistered && "private var already registered as private");
        // Silence the warning about unused variable.
        (void)IsRegistered;
      }
      ++IRef;
    }
  }
}

bool CodeGenFunction::EmitOMPCopyinClause(const OMPExecutableDirective &D) {
  if (!HaveInsertPoint())
    return false;
  // threadprivate_var1 = master_threadprivate_var1;
  // operator=(threadprivate_var2, master_threadprivate_var2);
  // ...
  // __kmpc_barrier(&loc, global_tid);
  llvm::DenseSet<const VarDecl *> CopiedVars;
  llvm::BasicBlock *CopyBegin = nullptr, *CopyEnd = nullptr;
  for (const auto *C : D.getClausesOfKind<OMPCopyinClause>()) {
    auto IRef = C->varlist_begin();
    auto ISrcRef = C->source_exprs().begin();
    auto IDestRef = C->destination_exprs().begin();
    for (const Expr *AssignOp : C->assignment_ops()) {
      const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(*IRef)->getDecl());
      QualType Type = VD->getType();
      if (CopiedVars.insert(VD->getCanonicalDecl()).second) {
        // Get the address of the master variable. If we are emitting code with
        // TLS support, the address is passed from the master as field in the
        // captured declaration.
        Address MasterAddr = Address::invalid();
        if (getLangOpts().OpenMPUseTLS &&
            getContext().getTargetInfo().isTLSSupported()) {
          assert(CapturedStmtInfo->lookup(VD) &&
                 "Copyin threadprivates should have been captured!");
          DeclRefExpr DRE(getContext(), const_cast<VarDecl *>(VD), true,
                          (*IRef)->getType(), VK_LValue, (*IRef)->getExprLoc());
          MasterAddr = EmitLValue(&DRE).getAddress();
          LocalDeclMap.erase(VD);
        } else {
          MasterAddr =
              Address(VD->isStaticLocal() ? CGM.getStaticLocalDeclAddress(VD)
                                          : CGM.GetAddrOfGlobal(VD),
                      CGM.getTypes().ConvertTypeForMem(VD->getType()),
                      getContext().getDeclAlign(VD));
        }
        // Get the address of the threadprivate variable.
        Address PrivateAddr = EmitLValue(*IRef).getAddress();
        if (CopiedVars.size() == 1) {
          // At first check if current thread is a master thread. If it is, no
          // need to copy data.
          CopyBegin = createBasicBlock("copyin.not.master");
          CopyEnd = createBasicBlock("copyin.not.master.end");
          // TODO: Avoid ptrtoint conversion.
          auto *MasterAddrInt = Builder.CreatePtrToInt(
              MasterAddr.emitRawPointer(*this), CGM.IntPtrTy);
          auto *PrivateAddrInt = Builder.CreatePtrToInt(
              PrivateAddr.emitRawPointer(*this), CGM.IntPtrTy);
          Builder.CreateCondBr(
              Builder.CreateICmpNE(MasterAddrInt, PrivateAddrInt), CopyBegin,
              CopyEnd);
          EmitBlock(CopyBegin);
        }
        const auto *SrcVD =
            cast<VarDecl>(cast<DeclRefExpr>(*ISrcRef)->getDecl());
        const auto *DestVD =
            cast<VarDecl>(cast<DeclRefExpr>(*IDestRef)->getDecl());
        EmitOMPCopy(Type, PrivateAddr, MasterAddr, DestVD, SrcVD, AssignOp);
      }
      ++IRef;
      ++ISrcRef;
      ++IDestRef;
    }
  }
  if (CopyEnd) {
    // Exit out of copying procedure for non-master thread.
    EmitBlock(CopyEnd, /*IsFinished=*/true);
    return true;
  }
  return false;
}

bool CodeGenFunction::EmitOMPLastprivateClauseInit(
    const OMPExecutableDirective &D, OMPPrivateScope &PrivateScope) {
  if (!HaveInsertPoint())
    return false;
  bool HasAtLeastOneLastprivate = false;
  llvm::DenseSet<const VarDecl *> SIMDLCVs;
  if (isOpenMPSimdDirective(D.getDirectiveKind())) {
    const auto *LoopDirective = cast<OMPLoopDirective>(&D);
    for (const Expr *C : LoopDirective->counters()) {
      SIMDLCVs.insert(
          cast<VarDecl>(cast<DeclRefExpr>(C)->getDecl())->getCanonicalDecl());
    }
  }
  llvm::DenseSet<const VarDecl *> AlreadyEmittedVars;
  for (const auto *C : D.getClausesOfKind<OMPLastprivateClause>()) {
    HasAtLeastOneLastprivate = true;
    if (isOpenMPTaskLoopDirective(D.getDirectiveKind()) &&
        !getLangOpts().OpenMPSimd)
      break;
    const auto *IRef = C->varlist_begin();
    const auto *IDestRef = C->destination_exprs().begin();
    for (const Expr *IInit : C->private_copies()) {
      // Keep the address of the original variable for future update at the end
      // of the loop.
      const auto *OrigVD = cast<VarDecl>(cast<DeclRefExpr>(*IRef)->getDecl());
      // Taskloops do not require additional initialization, it is done in
      // runtime support library.
      if (AlreadyEmittedVars.insert(OrigVD->getCanonicalDecl()).second) {
        const auto *DestVD =
            cast<VarDecl>(cast<DeclRefExpr>(*IDestRef)->getDecl());
        DeclRefExpr DRE(getContext(), const_cast<VarDecl *>(OrigVD),
                        /*RefersToEnclosingVariableOrCapture=*/
                        CapturedStmtInfo->lookup(OrigVD) != nullptr,
                        (*IRef)->getType(), VK_LValue, (*IRef)->getExprLoc());
        PrivateScope.addPrivate(DestVD, EmitLValue(&DRE).getAddress());
        // Check if the variable is also a firstprivate: in this case IInit is
        // not generated. Initialization of this variable will happen in codegen
        // for 'firstprivate' clause.
        if (IInit && !SIMDLCVs.count(OrigVD->getCanonicalDecl())) {
          const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(IInit)->getDecl());
          Address VDAddr = Address::invalid();
          if (C->getKind() == OMPC_LASTPRIVATE_conditional) {
            VDAddr = CGM.getOpenMPRuntime().emitLastprivateConditionalInit(
                *this, OrigVD);
            setAddrOfLocalVar(VD, VDAddr);
          } else {
            // Emit private VarDecl with copy init.
            EmitDecl(*VD);
            VDAddr = GetAddrOfLocalVar(VD);
          }
          bool IsRegistered = PrivateScope.addPrivate(OrigVD, VDAddr);
          assert(IsRegistered &&
                 "lastprivate var already registered as private");
          (void)IsRegistered;
        }
      }
      ++IRef;
      ++IDestRef;
    }
  }
  return HasAtLeastOneLastprivate;
}

void CodeGenFunction::EmitOMPLastprivateClauseFinal(
    const OMPExecutableDirective &D, bool NoFinals,
    llvm::Value *IsLastIterCond) {
  if (!HaveInsertPoint())
    return;
  // Emit following code:
  // if (<IsLastIterCond>) {
  //   orig_var1 = private_orig_var1;
  //   ...
  //   orig_varn = private_orig_varn;
  // }
  llvm::BasicBlock *ThenBB = nullptr;
  llvm::BasicBlock *DoneBB = nullptr;
  if (IsLastIterCond) {
    // Emit implicit barrier if at least one lastprivate conditional is found
    // and this is not a simd mode.
    if (!getLangOpts().OpenMPSimd &&
        llvm::any_of(D.getClausesOfKind<OMPLastprivateClause>(),
                     [](const OMPLastprivateClause *C) {
                       return C->getKind() == OMPC_LASTPRIVATE_conditional;
                     })) {
      CGM.getOpenMPRuntime().emitBarrierCall(*this, D.getBeginLoc(),
                                             OMPD_unknown,
                                             /*EmitChecks=*/false,
                                             /*ForceSimpleCall=*/true);
    }
    ThenBB = createBasicBlock(".omp.lastprivate.then");
    DoneBB = createBasicBlock(".omp.lastprivate.done");
    Builder.CreateCondBr(IsLastIterCond, ThenBB, DoneBB);
    EmitBlock(ThenBB);
  }
  llvm::DenseSet<const VarDecl *> AlreadyEmittedVars;
  llvm::DenseMap<const VarDecl *, const Expr *> LoopCountersAndUpdates;
  if (const auto *LoopDirective = dyn_cast<OMPLoopDirective>(&D)) {
    auto IC = LoopDirective->counters().begin();
    for (const Expr *F : LoopDirective->finals()) {
      const auto *D =
          cast<VarDecl>(cast<DeclRefExpr>(*IC)->getDecl())->getCanonicalDecl();
      if (NoFinals)
        AlreadyEmittedVars.insert(D);
      else
        LoopCountersAndUpdates[D] = F;
      ++IC;
    }
  }
  for (const auto *C : D.getClausesOfKind<OMPLastprivateClause>()) {
    auto IRef = C->varlist_begin();
    auto ISrcRef = C->source_exprs().begin();
    auto IDestRef = C->destination_exprs().begin();
    for (const Expr *AssignOp : C->assignment_ops()) {
      const auto *PrivateVD =
          cast<VarDecl>(cast<DeclRefExpr>(*IRef)->getDecl());
      QualType Type = PrivateVD->getType();
      const auto *CanonicalVD = PrivateVD->getCanonicalDecl();
      if (AlreadyEmittedVars.insert(CanonicalVD).second) {
        // If lastprivate variable is a loop control variable for loop-based
        // directive, update its value before copyin back to original
        // variable.
        if (const Expr *FinalExpr = LoopCountersAndUpdates.lookup(CanonicalVD))
          EmitIgnoredExpr(FinalExpr);
        const auto *SrcVD =
            cast<VarDecl>(cast<DeclRefExpr>(*ISrcRef)->getDecl());
        const auto *DestVD =
            cast<VarDecl>(cast<DeclRefExpr>(*IDestRef)->getDecl());
        // Get the address of the private variable.
        Address PrivateAddr = GetAddrOfLocalVar(PrivateVD);
        if (const auto *RefTy = PrivateVD->getType()->getAs<ReferenceType>())
          PrivateAddr = Address(
              Builder.CreateLoad(PrivateAddr),
              CGM.getTypes().ConvertTypeForMem(RefTy->getPointeeType()),
              CGM.getNaturalTypeAlignment(RefTy->getPointeeType()));
        // Store the last value to the private copy in the last iteration.
        if (C->getKind() == OMPC_LASTPRIVATE_conditional)
          CGM.getOpenMPRuntime().emitLastprivateConditionalFinalUpdate(
              *this, MakeAddrLValue(PrivateAddr, (*IRef)->getType()), PrivateVD,
              (*IRef)->getExprLoc());
        // Get the address of the original variable.
        Address OriginalAddr = GetAddrOfLocalVar(DestVD);
        EmitOMPCopy(Type, OriginalAddr, PrivateAddr, DestVD, SrcVD, AssignOp);
      }
      ++IRef;
      ++ISrcRef;
      ++IDestRef;
    }
    if (const Expr *PostUpdate = C->getPostUpdateExpr())
      EmitIgnoredExpr(PostUpdate);
  }
  if (IsLastIterCond)
    EmitBlock(DoneBB, /*IsFinished=*/true);
}

void CodeGenFunction::EmitOMPReductionClauseInit(
    const OMPExecutableDirective &D,
    CodeGenFunction::OMPPrivateScope &PrivateScope, bool ForInscan) {
  if (!HaveInsertPoint())
    return;
  SmallVector<const Expr *, 4> Shareds;
  SmallVector<const Expr *, 4> Privates;
  SmallVector<const Expr *, 4> ReductionOps;
  SmallVector<const Expr *, 4> LHSs;
  SmallVector<const Expr *, 4> RHSs;
  OMPTaskDataTy Data;
  SmallVector<const Expr *, 4> TaskLHSs;
  SmallVector<const Expr *, 4> TaskRHSs;
  for (const auto *C : D.getClausesOfKind<OMPReductionClause>()) {
    if (ForInscan != (C->getModifier() == OMPC_REDUCTION_inscan))
      continue;
    Shareds.append(C->varlist_begin(), C->varlist_end());
    Privates.append(C->privates().begin(), C->privates().end());
    ReductionOps.append(C->reduction_ops().begin(), C->reduction_ops().end());
    LHSs.append(C->lhs_exprs().begin(), C->lhs_exprs().end());
    RHSs.append(C->rhs_exprs().begin(), C->rhs_exprs().end());
    if (C->getModifier() == OMPC_REDUCTION_task) {
      Data.ReductionVars.append(C->privates().begin(), C->privates().end());
      Data.ReductionOrigs.append(C->varlist_begin(), C->varlist_end());
      Data.ReductionCopies.append(C->privates().begin(), C->privates().end());
      Data.ReductionOps.append(C->reduction_ops().begin(),
                               C->reduction_ops().end());
      TaskLHSs.append(C->lhs_exprs().begin(), C->lhs_exprs().end());
      TaskRHSs.append(C->rhs_exprs().begin(), C->rhs_exprs().end());
    }
  }
  ReductionCodeGen RedCG(Shareds, Shareds, Privates, ReductionOps);
  unsigned Count = 0;
  auto *ILHS = LHSs.begin();
  auto *IRHS = RHSs.begin();
  auto *IPriv = Privates.begin();
  for (const Expr *IRef : Shareds) {
    const auto *PrivateVD = cast<VarDecl>(cast<DeclRefExpr>(*IPriv)->getDecl());
    // Emit private VarDecl with reduction init.
    RedCG.emitSharedOrigLValue(*this, Count);
    RedCG.emitAggregateType(*this, Count);
    AutoVarEmission Emission = EmitAutoVarAlloca(*PrivateVD);
    RedCG.emitInitialization(*this, Count, Emission.getAllocatedAddress(),
                             RedCG.getSharedLValue(Count).getAddress(),
                             [&Emission](CodeGenFunction &CGF) {
                               CGF.EmitAutoVarInit(Emission);
                               return true;
                             });
    EmitAutoVarCleanups(Emission);
    Address BaseAddr = RedCG.adjustPrivateAddress(
        *this, Count, Emission.getAllocatedAddress());
    bool IsRegistered =
        PrivateScope.addPrivate(RedCG.getBaseDecl(Count), BaseAddr);
    assert(IsRegistered && "private var already registered as private");
    // Silence the warning about unused variable.
    (void)IsRegistered;

    const auto *LHSVD = cast<VarDecl>(cast<DeclRefExpr>(*ILHS)->getDecl());
    const auto *RHSVD = cast<VarDecl>(cast<DeclRefExpr>(*IRHS)->getDecl());
    QualType Type = PrivateVD->getType();
    bool isaOMPArraySectionExpr = isa<ArraySectionExpr>(IRef);
    if (isaOMPArraySectionExpr && Type->isVariablyModifiedType()) {
      // Store the address of the original variable associated with the LHS
      // implicit variable.
      PrivateScope.addPrivate(LHSVD, RedCG.getSharedLValue(Count).getAddress());
      PrivateScope.addPrivate(RHSVD, GetAddrOfLocalVar(PrivateVD));
    } else if ((isaOMPArraySectionExpr && Type->isScalarType()) ||
               isa<ArraySubscriptExpr>(IRef)) {
      // Store the address of the original variable associated with the LHS
      // implicit variable.
      PrivateScope.addPrivate(LHSVD, RedCG.getSharedLValue(Count).getAddress());
      PrivateScope.addPrivate(RHSVD,
                              GetAddrOfLocalVar(PrivateVD).withElementType(
                                  ConvertTypeForMem(RHSVD->getType())));
    } else {
      QualType Type = PrivateVD->getType();
      bool IsArray = getContext().getAsArrayType(Type) != nullptr;
      Address OriginalAddr = RedCG.getSharedLValue(Count).getAddress();
      // Store the address of the original variable associated with the LHS
      // implicit variable.
      if (IsArray) {
        OriginalAddr =
            OriginalAddr.withElementType(ConvertTypeForMem(LHSVD->getType()));
      }
      PrivateScope.addPrivate(LHSVD, OriginalAddr);
      PrivateScope.addPrivate(
          RHSVD, IsArray ? GetAddrOfLocalVar(PrivateVD).withElementType(
                               ConvertTypeForMem(RHSVD->getType()))
                         : GetAddrOfLocalVar(PrivateVD));
    }
    ++ILHS;
    ++IRHS;
    ++IPriv;
    ++Count;
  }
  if (!Data.ReductionVars.empty()) {
    Data.IsReductionWithTaskMod = true;
    Data.IsWorksharingReduction =
        isOpenMPWorksharingDirective(D.getDirectiveKind());
    llvm::Value *ReductionDesc = CGM.getOpenMPRuntime().emitTaskReductionInit(
        *this, D.getBeginLoc(), TaskLHSs, TaskRHSs, Data);
    const Expr *TaskRedRef = nullptr;
    switch (D.getDirectiveKind()) {
    case OMPD_parallel:
      TaskRedRef = cast<OMPParallelDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_for:
      TaskRedRef = cast<OMPForDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_sections:
      TaskRedRef = cast<OMPSectionsDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_parallel_for:
      TaskRedRef = cast<OMPParallelForDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_autotune:
      TaskRedRef = cast<OMPAutotuneDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_autotune_for:
      TaskRedRef = cast<OMPAutotuneForDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_parallel_master:
      TaskRedRef =
          cast<OMPParallelMasterDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_parallel_sections:
      TaskRedRef =
          cast<OMPParallelSectionsDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_target_parallel:
      TaskRedRef =
          cast<OMPTargetParallelDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_target_parallel_for:
      TaskRedRef =
          cast<OMPTargetParallelForDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_distribute_parallel_for:
      TaskRedRef =
          cast<OMPDistributeParallelForDirective>(D).getTaskReductionRefExpr();
      break;
    case OMPD_teams_distribute_parallel_for:
      TaskRedRef = cast<OMPTeamsDistributeParallelForDirective>(D)
                       .getTaskReductionRefExpr();
      break;
    case OMPD_target_teams_distribute_parallel_for:
      TaskRedRef = cast<OMPTargetTeamsDistributeParallelForDirective>(D)
                       .getTaskReductionRefExpr();
      break;
    case OMPD_simd:
    case OMPD_for_simd:
    case OMPD_section:
    case OMPD_single:
    case OMPD_master:
    case OMPD_critical:
    case OMPD_parallel_for_simd:
    case OMPD_task:
    case OMPD_taskyield:
    case OMPD_error:
    case OMPD_barrier:
    case OMPD_taskwait:
    case OMPD_taskgroup:
    case OMPD_flush:
    case OMPD_depobj:
    case OMPD_scan:
    case OMPD_ordered:
    case OMPD_atomic:
    case OMPD_teams:
    case OMPD_target:
    case OMPD_cancellation_point:
    case OMPD_cancel:
    case OMPD_target_data:
    case OMPD_target_enter_data:
    case OMPD_target_exit_data:
    case OMPD_taskloop:
    case OMPD_taskloop_simd:
    case OMPD_master_taskloop:
    case OMPD_master_taskloop_simd:
    case OMPD_parallel_master_taskloop:
    case OMPD_parallel_master_taskloop_simd:
    case OMPD_distribute:
    case OMPD_target_update:
    case OMPD_distribute_parallel_for_simd:
    case OMPD_distribute_simd:
    case OMPD_target_parallel_for_simd:
    case OMPD_target_simd:
    case OMPD_teams_distribute:
    case OMPD_teams_distribute_simd:
    case OMPD_teams_distribute_parallel_for_simd:
    case OMPD_target_teams:
    case OMPD_target_teams_distribute:
    case OMPD_target_teams_distribute_parallel_for_simd:
    case OMPD_target_teams_distribute_simd:
    case OMPD_declare_target:
    case OMPD_end_declare_target:
    case OMPD_threadprivate:
    case OMPD_allocate:
    case OMPD_declare_reduction:
    case OMPD_declare_mapper:
    case OMPD_declare_simd:
    case OMPD_requires:
    case OMPD_declare_variant:
    case OMPD_begin_declare_variant:
    case OMPD_end_declare_variant:
    case OMPD_unknown:
    default:
      llvm_unreachable("Enexpected directive with task reductions.");
    }

    const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(TaskRedRef)->getDecl());
    EmitVarDecl(*VD);
    EmitStoreOfScalar(ReductionDesc, GetAddrOfLocalVar(VD),
                      /*Volatile=*/false, TaskRedRef->getType());
  }
}

void CodeGenFunction::EmitOMPReductionClauseFinal(
    const OMPExecutableDirective &D, const OpenMPDirectiveKind ReductionKind) {
  if (!HaveInsertPoint())
    return;
  llvm::SmallVector<const Expr *, 8> Privates;
  llvm::SmallVector<const Expr *, 8> LHSExprs;
  llvm::SmallVector<const Expr *, 8> RHSExprs;
  llvm::SmallVector<const Expr *, 8> ReductionOps;
  bool HasAtLeastOneReduction = false;
  bool IsReductionWithTaskMod = false;
  for (const auto *C : D.getClausesOfKind<OMPReductionClause>()) {
    // Do not emit for inscan reductions.
    if (C->getModifier() == OMPC_REDUCTION_inscan)
      continue;
    HasAtLeastOneReduction = true;
    Privates.append(C->privates().begin(), C->privates().end());
    LHSExprs.append(C->lhs_exprs().begin(), C->lhs_exprs().end());
    RHSExprs.append(C->rhs_exprs().begin(), C->rhs_exprs().end());
    ReductionOps.append(C->reduction_ops().begin(), C->reduction_ops().end());
    IsReductionWithTaskMod =
        IsReductionWithTaskMod || C->getModifier() == OMPC_REDUCTION_task;
  }
  if (HasAtLeastOneReduction) {
    if (IsReductionWithTaskMod) {
      CGM.getOpenMPRuntime().emitTaskReductionFini(
          *this, D.getBeginLoc(),
          isOpenMPWorksharingDirective(D.getDirectiveKind()));
    }
    bool TeamsLoopCanBeParallel = false;
    if (auto *TTLD = dyn_cast<OMPTargetTeamsGenericLoopDirective>(&D))
      TeamsLoopCanBeParallel = TTLD->canBeParallelFor();
    bool WithNowait = D.getSingleClause<OMPNowaitClause>() ||
                      isOpenMPParallelDirective(D.getDirectiveKind()) ||
                      TeamsLoopCanBeParallel || ReductionKind == OMPD_simd;
    bool SimpleReduction = ReductionKind == OMPD_simd;
    // Emit nowait reduction if nowait clause is present or directive is a
    // parallel directive (it always has implicit barrier).
    CGM.getOpenMPRuntime().emitReduction(
        *this, D.getEndLoc(), Privates, LHSExprs, RHSExprs, ReductionOps,
        {WithNowait, SimpleReduction, ReductionKind});
  }
}

static void emitPostUpdateForReductionClause(
    CodeGenFunction &CGF, const OMPExecutableDirective &D,
    const llvm::function_ref<llvm::Value *(CodeGenFunction &)> CondGen) {
  if (!CGF.HaveInsertPoint())
    return;
  llvm::BasicBlock *DoneBB = nullptr;
  for (const auto *C : D.getClausesOfKind<OMPReductionClause>()) {
    if (const Expr *PostUpdate = C->getPostUpdateExpr()) {
      if (!DoneBB) {
        if (llvm::Value *Cond = CondGen(CGF)) {
          // If the first post-update expression is found, emit conditional
          // block if it was requested.
          llvm::BasicBlock *ThenBB = CGF.createBasicBlock(".omp.reduction.pu");
          DoneBB = CGF.createBasicBlock(".omp.reduction.pu.done");
          CGF.Builder.CreateCondBr(Cond, ThenBB, DoneBB);
          CGF.EmitBlock(ThenBB);
        }
      }
      CGF.EmitIgnoredExpr(PostUpdate);
    }
  }
  if (DoneBB)
    CGF.EmitBlock(DoneBB, /*IsFinished=*/true);
}

namespace {
/// Codegen lambda for appending distribute lower and upper bounds to outlined
/// parallel function. This is necessary for combined constructs such as
/// 'distribute parallel for'
typedef llvm::function_ref<void(CodeGenFunction &,
                                const OMPExecutableDirective &,
                                llvm::SmallVectorImpl<llvm::Value *> &)>
    CodeGenBoundParametersTy;
} // anonymous namespace

static void
checkForLastprivateConditionalUpdate(CodeGenFunction &CGF,
                                     const OMPExecutableDirective &S) {
  if (CGF.getLangOpts().OpenMP < 50)
    return;
  llvm::DenseSet<CanonicalDeclPtr<const VarDecl>> PrivateDecls;
  for (const auto *C : S.getClausesOfKind<OMPReductionClause>()) {
    for (const Expr *Ref : C->varlists()) {
      if (!Ref->getType()->isScalarType())
        continue;
      const auto *DRE = dyn_cast<DeclRefExpr>(Ref->IgnoreParenImpCasts());
      if (!DRE)
        continue;
      PrivateDecls.insert(cast<VarDecl>(DRE->getDecl()));
      CGF.CGM.getOpenMPRuntime().checkAndEmitLastprivateConditional(CGF, Ref);
    }
  }
  for (const auto *C : S.getClausesOfKind<OMPLastprivateClause>()) {
    for (const Expr *Ref : C->varlists()) {
      if (!Ref->getType()->isScalarType())
        continue;
      const auto *DRE = dyn_cast<DeclRefExpr>(Ref->IgnoreParenImpCasts());
      if (!DRE)
        continue;
      PrivateDecls.insert(cast<VarDecl>(DRE->getDecl()));
      CGF.CGM.getOpenMPRuntime().checkAndEmitLastprivateConditional(CGF, Ref);
    }
  }
  for (const auto *C : S.getClausesOfKind<OMPLinearClause>()) {
    for (const Expr *Ref : C->varlists()) {
      if (!Ref->getType()->isScalarType())
        continue;
      const auto *DRE = dyn_cast<DeclRefExpr>(Ref->IgnoreParenImpCasts());
      if (!DRE)
        continue;
      PrivateDecls.insert(cast<VarDecl>(DRE->getDecl()));
      CGF.CGM.getOpenMPRuntime().checkAndEmitLastprivateConditional(CGF, Ref);
    }
  }
  // Privates should ne analyzed since they are not captured at all.
  // Task reductions may be skipped - tasks are ignored.
  // Firstprivates do not return value but may be passed by reference - no need
  // to check for updated lastprivate conditional.
  for (const auto *C : S.getClausesOfKind<OMPFirstprivateClause>()) {
    for (const Expr *Ref : C->varlists()) {
      if (!Ref->getType()->isScalarType())
        continue;
      const auto *DRE = dyn_cast<DeclRefExpr>(Ref->IgnoreParenImpCasts());
      if (!DRE)
        continue;
      PrivateDecls.insert(cast<VarDecl>(DRE->getDecl()));
    }
  }
  CGF.CGM.getOpenMPRuntime().checkAndEmitSharedLastprivateConditional(
      CGF, S, PrivateDecls);
}

static void emitCommonOMPParallelDirective(
    CodeGenFunction &CGF, const OMPExecutableDirective &S,
    OpenMPDirectiveKind InnermostKind, const RegionCodeGenTy &CodeGen,
    const CodeGenBoundParametersTy &CodeGenBoundParameters) {
  const CapturedStmt *CS = S.getCapturedStmt(OMPD_parallel);
  llvm::Value *NumThreads = nullptr;
  llvm::Function *OutlinedFn =
      CGF.CGM.getOpenMPRuntime().emitParallelOutlinedFunction(
          CGF, S, *CS->getCapturedDecl()->param_begin(), InnermostKind,
          CodeGen);
  if (const auto *NumThreadsClause = S.getSingleClause<OMPNumThreadsClause>()) {
    CodeGenFunction::RunCleanupsScope NumThreadsScope(CGF);
    NumThreads = CGF.EmitScalarExpr(NumThreadsClause->getNumThreads(),
                                    /*IgnoreResultAssign=*/true);
    CGF.CGM.getOpenMPRuntime().emitNumThreadsClause(
        CGF, NumThreads, NumThreadsClause->getBeginLoc());
  }
  if (const auto *ProcBindClause = S.getSingleClause<OMPProcBindClause>()) {
    CodeGenFunction::RunCleanupsScope ProcBindScope(CGF);
    CGF.CGM.getOpenMPRuntime().emitProcBindClause(
        CGF, ProcBindClause->getProcBindKind(), ProcBindClause->getBeginLoc());
  }
  const Expr *IfCond = nullptr;
  for (const auto *C : S.getClausesOfKind<OMPIfClause>()) {
    if (C->getNameModifier() == OMPD_unknown ||
        C->getNameModifier() == OMPD_parallel) {
      IfCond = C->getCondition();
      break;
    }
  }

  OMPParallelScope Scope(CGF, S);
  llvm::SmallVector<llvm::Value *, 16> CapturedVars;
  // Combining 'distribute' with 'for' requires sharing each 'distribute' chunk
  // lower and upper bounds with the pragma 'for' chunking mechanism.
  // The following lambda takes care of appending the lower and upper bound
  // parameters when necessary
  CodeGenBoundParameters(CGF, S, CapturedVars);
  CGF.GenerateOpenMPCapturedVars(*CS, CapturedVars);
  CGF.CGM.getOpenMPRuntime().emitParallelCall(CGF, S.getBeginLoc(), OutlinedFn,
                                              CapturedVars, IfCond, NumThreads);
}
class ReductionAnalyzer : public clang::RecursiveASTVisitor<ReductionAnalyzer> {
public:
    explicit ReductionAnalyzer(std::map<std::string, std::string> &ReductionopMap)
        : ReductionopMap(ReductionopMap) {} 
    std::map<std::string, std::pair<std::vector<std::string>, std::vector<std::string>>> ReductionVarMap;
    std::map<std::string, std::string> &ReductionopMap;

    // Traverse for loops and track nested loops
    bool TraverseForStmt(clang::ForStmt *For) {
        if (auto *Init = For->getInit()) {
            if (auto *DeclStmt = llvm::dyn_cast<clang::DeclStmt>(Init)) {
                for (auto *Decl : DeclStmt->decls()) {
                    if (auto *Var = llvm::dyn_cast<clang::VarDecl>(Decl)) {
                        llvm::outs() << "Loop variable: " << Var->getName() << "\n";
                        AllLoopVars.insert(Var);
                        LoopVarStack.push_back(Var);
                    }
                }
            }
            else if (auto *BinaryOp = llvm::dyn_cast<clang::BinaryOperator>(Init)) {
                if (auto *LHSVar = getBaseVarDecl(BinaryOp->getLHS())) {
                    llvm::outs() << "Loop variable (BinaryOperator): " << LHSVar->getName() << "\n";
                    AllLoopVars.insert(LHSVar);
                    LoopVarStack.push_back(LHSVar);
                }
            }
        }

        // Traverse the loop body recursively
        RecursiveASTVisitor::TraverseForStmt(For);

        // After the loop body is processed, pop the loop variable
        if (!LoopVarStack.empty()) {
            LoopVarStack.pop_back();
        }
        return true;
    }

    // Visit binary operators to detect reductions
    bool VisitBinaryOperator(clang::BinaryOperator *BinOp) {
        if (!BinOp)
            return true;

        // Detect plain assignments (e.g., y[i] = 0;)
        if (auto *LHS = BinOp->getLHS()) {
            if (auto *LHSVar = getBaseVarDecl(LHS)) {
                for (const auto *LoopVar : LoopVarStack) {
                    if (LHSVar == LoopVar) {
                        llvm::outs() << "Skipping BinaryOperator, LHS is in LoopVarStack: " 
                                    << LHSVar->getName() << "\n";
                        return true;
                    }
                }
            }
        }
        if (BinOp->getOpcode() == clang::BO_Assign) {
            if (isPotentialReduction(BinOp)) {
                handleReduction(BinOp);
            } else {
                handleInitialization(BinOp);
            }
        }

        // Detect compound assignments (e.g., +=, *=, etc.)
        if (BinOp->isCompoundAssignmentOp()) {
            handleReduction(BinOp);
        }

        return true;
    }

private:

    // All loop variables encountered
    std::set<const clang::VarDecl *> AllLoopVars;

    // Stack to track nested loops
    std::vector<const clang::VarDecl *> LoopVarStack;

    // Map of loop variables to reinitialized variables
    std::unordered_map<const clang::VarDecl*, std::set<const clang::VarDecl*>> ReinitVarsInLoop;

    // Map to store reduction variables and their associated axes

    // Handle initialization (e.g., y[i] = 0;)
    void handleInitialization(clang::BinaryOperator *BinOp) {
        if (const clang::VarDecl *LHSVar = getBaseVarDecl(BinOp->getLHS())) {
            if (!LoopVarStack.empty()) {
                const clang::VarDecl *CurrentLoop = LoopVarStack.back();
                ReinitVarsInLoop[CurrentLoop].insert(LHSVar);
                llvm::outs() << "Initialization detected: " << LHSVar->getName()
                             << " in loop: " << CurrentLoop->getName() << "\n";
            }
        }
    }

    // Handle reduction operations (e.g., y[j] += A[j][i] or y[j] = y[j] + A[j][i])
    void handleReduction(clang::BinaryOperator *BinOp) {
        if (const clang::VarDecl *LHSVar = getBaseVarDecl(BinOp->getLHS())) {
            // ReductionopMap에서 LHSVar의 이름으로 연관된 연산자 확인
            auto it = ReductionopMap.find(LHSVar->getName().str());
            if (it == ReductionopMap.end()) {
                llvm::outs() << "[SKIP] No reduction operation found for variable: " << LHSVar->getName() << "\n";
                return; // 해당 변수에 대한 reduction 연산이 정의되어 있지 않으면 무시
            }

            // ReductionopMap에서 정의된 연산자
            std::string expectedOp = it->second; // 예: "+", "*", ...

            // LHS에 적용된 실제 연산자를 확인
            std::string actualOp;
            if (BinOp->isCompoundAssignmentOp()) {
                // 복합 연산(`+=`, `*=` 등)일 경우 기본 연산자로 변환
                actualOp = BinOp->getOpcodeStr().str();
                actualOp.pop_back(); // 마지막 '=' 제거 (예: `+=` → `+`)
            } else if (BinOp->getOpcode() == clang::BO_Assign) {
                // `=` 연산일 경우 LHS가 RHS에서 다시 참조되는지 확인
                if (auto *InnerBinOp = llvm::dyn_cast<clang::BinaryOperator>(BinOp->getRHS())) {
                    // InnerBinOp->getLHS(), InnerBinOp->getRHS() 둘다 binary operator인 경우
                    if (auto *LHSBinOp = llvm::dyn_cast<clang::BinaryOperator>(InnerBinOp->getLHS())) {
                      if (auto *RHSBinOp = llvm::dyn_cast<clang::BinaryOperator>(InnerBinOp->getRHS())) {
                          llvm::outs() << "[SKIP] Operation mismatch for variable: " << LHSVar->getName()
                                                << ", expected: " << expectedOp << ", actual: " << actualOp << "\n";
                                    return;
                      }
                    }
                    // RHS의 연산자가 LHSVar와 연관된지 확인
                    if (referencesVar(InnerBinOp->getLHS(), LHSVar) || referencesVar(InnerBinOp->getRHS(), LHSVar)) {
                        actualOp = InnerBinOp->getOpcodeStr().str(); // RHS 연산자 추출
                    }
                }
            }

            // 실제 연산자가 expectedOp와 일치하지 않으면 무시
            actualOp = "operator" + actualOp;
            if (expectedOp != actualOp) {
                llvm::outs() << "[SKIP] Operation mismatch for variable: " << LHSVar->getName()
                            << ", expected: " << expectedOp << ", actual: " << actualOp << "\n";
                return;
            }

            int count = 0;
            std::string keyname_for_axis = LHSVar->getName().str();
            while (ReductionVarMap.find(keyname_for_axis) != ReductionVarMap.end()) {
                keyname_for_axis = LHSVar->getName().str() +"@"+std::to_string(count);
                count++;
            }
            ReductionopMap[keyname_for_axis] = it->second;

            llvm::outs() << "Processing reduction for variable: " << LHSVar->getName()
                        << ", operation: " << actualOp << "\n";

            // RHS에서 loop 변수 추출
            auto RHSLoopVars = getLoopVars(BinOp->getRHS());

            // LHS에서 loop 변수 추출
            auto LHSLoopVars = getLoopVars(BinOp->getLHS());
            for (const auto *LoopVar : LHSLoopVars) {
                llvm::outs() << "LHS Loop variable: " << LoopVar->getName() << "\n";
                ReductionVarMap[keyname_for_axis].first.push_back(LoopVar->getName().str());
            }

            // Reduction axis 식별
            for (const auto *LoopVar : RHSLoopVars) {
                if (LHSLoopVars.find(LoopVar) == LHSLoopVars.end()) {
                    // LHSVar가 현재 루프에서 재초기화되었는지 확인
                    if (isReinitializedInLoop(LHSVar, LoopVar)) {
                        llvm::outs() << "[SKIP] Reinitialized: " << LHSVar->getName()
                                    << " in loop: " << LoopVar->getName() << "\n";

                        // ReductionVarMap에 추가
                        if (std::find(ReductionVarMap[keyname_for_axis].first.begin(),
                                      ReductionVarMap[keyname_for_axis].first.end(),
                                      LoopVar->getName().str()) == ReductionVarMap[keyname_for_axis].first.end()) {
                            ReductionVarMap[keyname_for_axis].first.push_back(LoopVar->getName().str());
                        }
                    } else {
                        llvm::outs() << "Reduction axis detected: " << LoopVar->getName() << "\n";

                        // Reduction axis를 ReductionVarMap에 저장
                        ReductionVarMap[keyname_for_axis].second.push_back(LoopVar->getName().str());
                    }
                } else {
                    llvm::outs() << "[SKIP] Loop variable '" << LoopVar->getName()
                                << "' is in LHS; not a reduction axis.\n";
                    if (std::find(ReductionVarMap[keyname_for_axis].first.begin(),
                                  ReductionVarMap[keyname_for_axis].first.end(),
                                  LoopVar->getName().str()) == ReductionVarMap[keyname_for_axis].first.end()) {
                        ReductionVarMap[keyname_for_axis].first.push_back(LoopVar->getName().str());
                    }
                }
            }
        }
    }

    // Check if a variable is reinitialized in the current loop
    bool isReinitializedInLoop(const clang::VarDecl *Var, const clang::VarDecl *LoopVar) {
        auto It = ReinitVarsInLoop.find(LoopVar);
        if (It != ReinitVarsInLoop.end()) {
            return It->second.find(Var) != It->second.end();
        }
        return false;
    }

    // Determine if the assignment is a potential reduction
    bool isPotentialReduction(clang::BinaryOperator *BinOp) {
        if (auto *LHSVar = getBaseVarDecl(BinOp->getLHS())) {
            if (auto *RHSExpr = BinOp->getRHS()) {
                // Check if the LHS variable is referenced in the RHS expression
                return referencesVar(RHSExpr, LHSVar);
            }
        }
        return false;
    }

    // Get loop variables referenced in an expression
    std::set<const clang::VarDecl*> getLoopVars(clang::Expr *E) {
        std::set<const clang::VarDecl*> LoopVars;
        collectLoopVars(E, LoopVars);
        return LoopVars;
    }

    void collectLoopVars(clang::Expr *E, std::set<const clang::VarDecl*> &LoopVars) {
        if (!E) return;
        E = E->IgnoreParenCasts();

        if (auto *DRE = llvm::dyn_cast<clang::DeclRefExpr>(E)) {
            const clang::VarDecl *Var = llvm::dyn_cast<clang::VarDecl>(DRE->getDecl());
            if (Var && AllLoopVars.find(Var) != AllLoopVars.end()) {
                std::cout << "Var: " << Var->getName().str() << std::endl;
                LoopVars.insert(Var);
            }
        }

        for (auto *Child : E->children()) {
            if (auto *ChildExpr = llvm::dyn_cast<clang::Expr>(Child)) {
                collectLoopVars(ChildExpr, LoopVars);
            }
        }
    }

    // Check if a variable is referenced in an expression
    bool referencesVar(clang::Expr *E, const clang::VarDecl *Var) {
        if (!E) return false;
        E = E->IgnoreParenCasts();

        if (auto *DRE = llvm::dyn_cast<clang::DeclRefExpr>(E)) {
            return DRE->getDecl()->getCanonicalDecl() == Var->getCanonicalDecl();
        }

        for (auto *Child : E->children()) {
            if (auto *ChildExpr = llvm::dyn_cast<clang::Expr>(Child)) {
                if (referencesVar(ChildExpr, Var)) {
                    return true;
                }
            }
        }
        return false;
    }

    // Get the base variable from LHS
    const clang::VarDecl* getBaseVarDecl(clang::Expr *E) {
        if (!E) return nullptr;

        // Ignore parentheses and casts
        E = E->IgnoreParenCasts();

        // Check for DeclRefExpr
        if (auto *DRE = llvm::dyn_cast<clang::DeclRefExpr>(E)) {
            return llvm::dyn_cast<clang::VarDecl>(DRE->getDecl());
        }

        // Check for ArraySubscriptExpr and recurse on its base
        if (auto *ASE = llvm::dyn_cast<clang::ArraySubscriptExpr>(E)) {
            return getBaseVarDecl(ASE->getBase());
        }

        return nullptr;
    }
};

static void emitAutotuneDirective(
    CodeGenFunction &CGF, const OMPExecutableDirective &S,
    OpenMPDirectiveKind InnermostKind, const RegionCodeGenTy &CodeGen,
    const CodeGenBoundParametersTy &CodeGenBoundParameters) {
  S.dumpColor();
  const CapturedStmt *CS = S.getCapturedStmt(OMPD_autotune_for);
  llvm::errs()  << "captured statement\n"  ;

  auto& Manager = StructInfoManager::getInstance();
  std::vector<std::string> VarNames;
  std::vector<clang::QualType> VarTypes;
  std::vector<clang::QualType> VarSizes_user_provided;
  std::vector<std::string> VarSizes_user_provided_str;
  std::map<std::string, std::string> ReductionVariables;
  std::map<std::string, std::vector<std::pair<clang::ValueDecl*,clang::QualType>>> SoA_Names; 
  std::vector<std::string> PrivateVarNames;
  
  S.dumpColor();
  for (auto *Clause : S.clauses()) {
        if (auto *ArrSizeClause = dyn_cast<OMPTvmArrSizeClause>(Clause)) {
            llvm::outs() << "Found OMPTvm_arr_sizeClause:\n";
            
            // Clause 내에 포함된 Expr들 출력
            for (auto *Child : ArrSizeClause->children()) {
                if (auto *DRE = dyn_cast<DeclRefExpr>(Child)) {
                    llvm::outs() << "DeclRefExpr: " 
                                 << DRE->getDecl()->getName() << "\n";
                    VarNames.push_back(DRE->getDecl()->getName().str());
                    VarTypes.push_back(DRE->getType());
                  
                } else if (auto *ILE = dyn_cast<InitListExpr>(Child)) {
                    llvm::outs() << "InitListExpr: " << ILE->getType().getAsString() << "\n";

                    VarSizes_user_provided.push_back(ILE->getType());
                }
            }
        }
        //map clause
       if (auto *MapClause = dyn_cast<OMPMapClause>(Clause)) {
          llvm::outs() << "=== Found OMPMapClause ===\n";

          for (auto *Expr : MapClause->varlists()) {
              llvm::outs() << "Processing mapped expression:\n";
              Expr->dump();

              clang::Expr *Cur = Expr;
              clang::DeclRefExpr *FoundDRE = nullptr;
              std::vector<int> dim_sizes;

              // Bottom-up traversal: unwrap expression layers
              while (Cur) {
                  if (auto *ASE = dyn_cast<ArraySectionExpr>(Cur)) {
                      if (auto *Len = dyn_cast_or_null<IntegerLiteral>(ASE->getLength())) {
                          dim_sizes.push_back(Len->getValue().getSExtValue());
                      }
                      Cur = ASE->getBase();

                  } else if (auto *ASE = dyn_cast<ArraySubscriptExpr>(Cur)) {
                      // ArraySubscriptExpr doesn't expose length, but index might be useful
                      if (auto *Idx = dyn_cast<IntegerLiteral>(ASE->getIdx())) {
                          dim_sizes.push_back(Idx->getValue().getSExtValue());
                      }
                      Cur = ASE->getBase();

                  } else if (auto *Cast = dyn_cast<ImplicitCastExpr>(Cur)) {
                      Cur = Cast->getSubExpr();

                  } else if (auto *DRE = dyn_cast<DeclRefExpr>(Cur)) {
                      clang::QualType qt = DRE->getType();

                      clang::QualType typeToCheck = qt;
                      if (typeToCheck->isPointerType()) {
                          typeToCheck = typeToCheck->getPointeeType();
                      }

                      // isStructureType() 대신 getAsRecordDecl()을 사용합니다.
                      // 이 방법이 struct 선언 정보 전체에 접근하는 정석적인 방법입니다.
                      if (const clang::RecordDecl *RD = typeToCheck->getAsRecordDecl()) {
                          
                          // isStruct()로 한번 더 확인하여 class나 union이 아닌지 명확히 할 수 있습니다.
                          if (RD->isStruct()) {
                              llvm::outs() << "Underlying type '" << typeToCheck.getAsString() 
                                          << "' is a struct. Analyzing members...\n";

                              // RecordDecl의 fields() 메소드로 모든 멤버를 순회합니다.
                              for (const clang::FieldDecl *Field : RD->fields()) {
                                  // 각 멤버(FieldDecl)의 이름과 타입을 가져옵니다.
                                  std::string fieldName = Field->getNameAsString();
                                  clang::QualType fieldType = Field->getType();

                                  llvm::outs() << "  - Member: " << fieldName 
                                              << ", Type: " << fieldType.getAsString() << "\n";
                              }
                          }
                      } 

                      FoundDRE = DRE;
                      break;

                  } else {
                      break;  // Unknown Expr type
                  }
              }

              // 처리 결과 저장
              if (FoundDRE) {
                  std::string VarName = FoundDRE->getDecl()->getName().str();
                  llvm::outs() << "Mapped variable: " << VarName << "\n";
                  VarNames.push_back(VarName);
                  VarTypes.push_back(FoundDRE->getType());

                  // 크기는 reverse (안쪽부터 수집되었으므로)
                  std::reverse(dim_sizes.begin(), dim_sizes.end());

                  std::string SizeStr = "{";
                  for (size_t i = 0; i < dim_sizes.size(); ++i) {
                      SizeStr += std::to_string(dim_sizes[i]);
                      if (i + 1 < dim_sizes.size()) SizeStr += ", ";
                  }
                  SizeStr += "}";
                  llvm::outs() << "User-provided shape: " << SizeStr << "\n";
                  
                  VarSizes_user_provided_str.push_back(SizeStr);
                  // TODO: InitListExpr 생성해서 저장하고 싶다면 dim_sizes 기반으로 생성 가능
                  // VarSizes_user_provided.push_back(...) 

              } else {
                  llvm::outs() << "Warning: Could not find DeclRefExpr in mapped expression.\n";
                }
            }
        }

         if (auto *TvmStructClause = dyn_cast<OMPTvmStructInfoClause>(Clause)) {
          llvm::outs() << "Found OMP_struct_infoClause:\n";
          std::vector<clang::QualType> Struct_Type;
          for (auto *Child : TvmStructClause->children()) {
            if (auto *ILE = dyn_cast<InitListExpr>(Child)) {
              llvm::outs() << "InitListExpr: " << ILE->getType().getAsString() << "\n";
              Struct_Type.push_back(ILE->getType());
            }
            //IntegerLiteral
            if (auto *IL = dyn_cast<IntegerLiteral>(Child)) {
              llvm::outs() << "IntegerLiteral: " << IL->getValue().getSExtValue() << "\n";
              Struct_Type.push_back(IL->getType());
            }
          }
          int i = 0;
          for (auto *Child : TvmStructClause->children()) {
            // 구조체 멤버 접근
              if (auto *ME = dyn_cast<MemberExpr>(Child)) {
                  if (auto *Base = ME->getBase()) { // MemberExpr의 Base를 탐색
                      if (auto *DRE = dyn_cast<DeclRefExpr>(Base)) {
                          std::string StructName = DRE->getDecl()->getNameAsString();
                          Manager.setStructName(StructName);
                          if(SoA_Names.find(StructName) == SoA_Names.end()){
                            std::pair<clang::ValueDecl*,clang::QualType> pair = std::make_pair(ME->getMemberDecl(),Struct_Type[i]);
                            std::vector<std::pair<clang::ValueDecl*,clang::QualType>> tmp;
                            tmp.push_back(pair);
                            SoA_Names[StructName] = tmp;
                          }
                          else{
                              SoA_Names[StructName].push_back(std::make_pair(ME->getMemberDecl(),Struct_Type[i]));
                          }
                      }
                      
                  }
                  i++;
              } 
              
          }
        }
        if (auto *ReductionClause = dyn_cast<OMPReductionClause>(Clause)) {
            llvm::outs() << "Found OMPReductionClause:\n";

            for (auto *Child : ReductionClause->children()) {
                // Check if the child is an ArraySectionExpr
                 if (auto *ASE = dyn_cast<ArraySectionExpr>(Child)) {
                    llvm::outs() << "ArraySectionExpr found.\n";

                    // 재귀적 탐색을 위한 스택
                    std::vector<Expr *> stack;
                    stack.push_back(ASE);

                    while (!stack.empty()) {
                        Expr *Current = stack.back();
                        stack.pop_back();

                        // DeclRefExpr 발견 시 처리
                        if (auto *DRE = dyn_cast<DeclRefExpr>(Current->IgnoreParenImpCasts())) {
                            llvm::outs() << "DeclRefExpr: " 
                                          << DRE->getDecl()->getName() << "\n";
                            ReductionVariables[DRE->getDecl()->getName().str()] = ReductionClause->getNameInfo().getName().getAsString();
                            continue;
                        }

                        // ArraySectionExpr 발견 시 재귀적으로 탐색
                        if (auto *NestedASE = dyn_cast<ArraySectionExpr>(Current->IgnoreParenImpCasts())) {
                            llvm::outs() << "Nested ArraySectionExpr found.\n";
                            stack.push_back(NestedASE->getBase());
                        } else {
                            llvm::outs() << "Unhandled ExprNode type.\n";
                        }
                    }
                }
                // If the child is directly a DeclRefExpr
                else if (auto *DRE = dyn_cast<DeclRefExpr>(Child)) {
                    llvm::outs() << "Direct DeclRefExpr: " 
                                  << DRE->getDecl()->getName() << "\n";
                    ReductionVariables[DRE->getDecl()->getName().str()] = ReductionClause->getNameInfo().getName().getAsString();
                    // ReductionVariables.push_back(DRE->getDecl()->getName().str());
                }
            }
        }
        //private clause
        if (auto *PrivateClause = dyn_cast<OMPPrivateClause>(Clause)) {
            llvm::outs() << "Found OMPPrivateClause:\n";
            for (auto *Child : PrivateClause->children()) {
                if (auto *DRE = dyn_cast<DeclRefExpr>(Child)) {
                    llvm::outs() << "DeclRefExpr: " 
                                  << DRE->getDecl()->getName() << "\n";
                    PrivateVarNames.push_back(DRE->getDecl()->getName().str());
                }
            }
        }
        //
    }

    //print ReductionVariables
    for (auto &Entry : ReductionVariables) {
        llvm::errs() << "Reduction variable: " << Entry.first << "\n";
        llvm::errs() << "  Reduction operation: " << Entry.second << "\n";
    }
    ReductionAnalyzer Analyzer(ReductionVariables);
    Analyzer.TraverseStmt(const_cast<clang::Stmt*>(CS->getCapturedStmt()));

    //print Analyzer.ReductionVarMap
    for (auto &Entry : Analyzer.ReductionVarMap) {
        llvm::errs() << "Reduction variable: " << Entry.first << "\n";
        for (const auto &Axis : Entry.second.second) {
            llvm::errs() << "  Axis: " << Axis << "\n";
        }
        llvm::errs() << "spatial axis: ";
        for (const auto &Axis : Entry.second.first) {
            llvm::errs() << Axis << " ";
        }
    }
  

  std::map<std::string, std::vector<tvm::PrimExpr>> VarSizeMap;
  
  for (int i = 0; i < VarNames.size(); i++) {
      // std::vector<tvm::PrimExpr> ArraySizes;
      // clang::QualType QT = VarSizes_user_provided[i];

      // while (QT->isArrayType()) {
      //     if (const auto *CAT = llvm::dyn_cast<clang::ConstantArrayType>(QT)) {
      //         auto size = CAT->getSize().getZExtValue();
      //         ArraySizes.push_back(tvm::IntImm(tvm::DataType::Int(32), size));
      //         QT = CAT->getElementType();
      //     } else {
      //         llvm::outs() << "Non-constant size array for variable: " << VarNames[i] << "\n";
      //         break;
      //     }
      // }
      std::string A = VarSizes_user_provided_str[i];
      std::vector<tvm::PrimExpr> ArraySizes;

      // 문자열 전처리: 중괄호 제거
      A.erase(std::remove(A.begin(), A.end(), '{'), A.end());
      A.erase(std::remove(A.begin(), A.end(), '}'), A.end());

      // 파싱하여 IntImm로 변환
      std::istringstream iss(A);
      std::string token;
      while (std::getline(iss, token, ',')) {
          // 앞뒤 공백 제거
          token.erase(0, token.find_first_not_of(" \t"));
          token.erase(token.find_last_not_of(" \t") + 1);

          if (!token.empty()) {
              int dim = std::stoi(token);
              ArraySizes.push_back(tvm::IntImm(tvm::DataType::Int(32), dim));
          }
      }
      


      VarSizeMap[VarNames[i]] = ArraySizes;

      llvm::outs() << "VarName: " << VarNames[i] << "\n";
      for (auto size : ArraySizes) {
          std::cout << size << " ";
      }
      std::cout << std::endl;
  }


  llvm::Value *NumThreads = nullptr;
  //emitParallelOutlinedFunction -> emitParallelOrTeamsOutlinedFunction -> GenerateOpenMPCapturedStmtFunction (juseong)
  llvm::errs()  << "Entering GenerateOpenMPCapturedStmtFunction\n"  ;
  // PrintCapturedStmt(CS);
  // CS->dumpColor();
  // get clause of the captured statement

  const clang::SourceManager &SM = CGF.CGM.getContext().getSourceManager();

  // 메인 소스 파일 ID 가져오기
  clang::FileID MainFileID = SM.getMainFileID();
  const clang::FileEntry *MainFileEntry = SM.getFileEntryForID(MainFileID);

  if (MainFileEntry) {
      llvm::StringRef MainFilePath = MainFileEntry->tryGetRealPathName();
      llvm::errs() << "Main source file path: " << MainFilePath << "\n";
  } else {
      llvm::errs() << "Failed to retrieve main source file path.\n";
  }
  std::string MainFilePath = MainFileEntry->tryGetRealPathName().str();
  processCapturedStmt(CS, MainFilePath, VarSizeMap, ReductionVariables, Analyzer.ReductionVarMap, SoA_Names, PrivateVarNames);
  

  llvm::Function *OutlinedFn =
      CGF.CGM.getOpenMPRuntime().emitAutotuneOutlinedFunction(
          CGF, S, *CS->getCapturedDecl()->param_begin(), InnermostKind,
          CodeGen);

  if (const auto *NumThreadsClause = S.getSingleClause<OMPNumThreadsClause>()) {
    CodeGenFunction::RunCleanupsScope NumThreadsScope(CGF);
    NumThreads = CGF.EmitScalarExpr(NumThreadsClause->getNumThreads(),
                                    /*IgnoreResultAssign=*/true);
    CGF.CGM.getOpenMPRuntime().emitNumThreadsClause(
        CGF, NumThreads, NumThreadsClause->getBeginLoc());
  }
  if (const auto *ProcBindClause = S.getSingleClause<OMPProcBindClause>()) {
    CodeGenFunction::RunCleanupsScope ProcBindScope(CGF);
    CGF.CGM.getOpenMPRuntime().emitProcBindClause(
        CGF, ProcBindClause->getProcBindKind(), ProcBindClause->getBeginLoc());
  }
  const Expr *IfCond = nullptr;
  for (const auto *C : S.getClausesOfKind<OMPIfClause>()) {
    if (C->getNameModifier() == OMPD_unknown ||
        C->getNameModifier() == OMPD_parallel) {
      IfCond = C->getCondition();
      break;
    }
  }

  OMPParallelScope Scope(CGF, S);
  llvm::SmallVector<llvm::Value *, 16> CapturedVars;
  // Combining 'distribute' with 'for' requires sharing each 'distribute' chunk
  // lower and upper bounds with the pragma 'for' chunking mechanism.
  // The following lambda takes care of appending the lower and upper bound
  // parameters when necessary
  CodeGenBoundParameters(CGF, S, CapturedVars);
  CGF.GenerateOpenMPCapturedVars(*CS, CapturedVars);
  // llvm::errs() << "CodeGenFunction state:\n";
  // llvm::errs() << "Current Function: " << (CGF.CurFn ? CGF.CurFn->getName() : "None") << "\n";
  // llvm::errs() << "Current Block: " << (CGF.Builder.GetInsertBlock() ? CGF.Builder.GetInsertBlock()->getName() : "None") << "\n";
  // llvm::errs() << "Generated function CGF.CurFn before:\n";
  // CGF.CurFn->print(llvm::errs());

  CGF.CGM.getOpenMPRuntime().emitParallelCall(CGF, S.getBeginLoc(), OutlinedFn,
                                              CapturedVars, IfCond, NumThreads);
  // llvm::errs() << "Generated function CGF.CurFn after:\n";
  // CGF.CurFn->print(llvm::errs());
  // print OutlinedFn
  // llvm::errs() << "Generated function OutlinedFn:\n";
  // OutlinedFn->print(llvm::errs());

  
}

static bool isAllocatableDecl(const VarDecl *VD) {
  const VarDecl *CVD = VD->getCanonicalDecl();
  if (!CVD->hasAttr<OMPAllocateDeclAttr>())
    return false;
  const auto *AA = CVD->getAttr<OMPAllocateDeclAttr>();
  // Use the default allocation.
  return !((AA->getAllocatorType() == OMPAllocateDeclAttr::OMPDefaultMemAlloc ||
            AA->getAllocatorType() == OMPAllocateDeclAttr::OMPNullMemAlloc) &&
           !AA->getAllocator());
}

static void emitEmptyBoundParameters(CodeGenFunction &,
                                     const OMPExecutableDirective &,
                                     llvm::SmallVectorImpl<llvm::Value *> &) {}

static void emitOMPCopyinClause(CodeGenFunction &CGF,
                                const OMPExecutableDirective &S) {
  bool Copyins = CGF.EmitOMPCopyinClause(S);
  if (Copyins) {
    // Emit implicit barrier to synchronize threads and avoid data races on
    // propagation master's thread values of threadprivate variables to local
    // instances of that variables of all other implicit threads.
    CGF.CGM.getOpenMPRuntime().emitBarrierCall(
        CGF, S.getBeginLoc(), OMPD_unknown, /*EmitChecks=*/false,
        /*ForceSimpleCall=*/true);
  }
}

Address CodeGenFunction::OMPBuilderCBHelpers::getAddressOfLocalVariable(
    CodeGenFunction &CGF, const VarDecl *VD) {
  CodeGenModule &CGM = CGF.CGM;
  auto &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();

  if (!VD)
    return Address::invalid();
  const VarDecl *CVD = VD->getCanonicalDecl();
  if (!isAllocatableDecl(CVD))
    return Address::invalid();
  llvm::Value *Size;
  CharUnits Align = CGM.getContext().getDeclAlign(CVD);
  if (CVD->getType()->isVariablyModifiedType()) {
    Size = CGF.getTypeSize(CVD->getType());
    // Align the size: ((size + align - 1) / align) * align
    Size = CGF.Builder.CreateNUWAdd(
        Size, CGM.getSize(Align - CharUnits::fromQuantity(1)));
    Size = CGF.Builder.CreateUDiv(Size, CGM.getSize(Align));
    Size = CGF.Builder.CreateNUWMul(Size, CGM.getSize(Align));
  } else {
    CharUnits Sz = CGM.getContext().getTypeSizeInChars(CVD->getType());
    Size = CGM.getSize(Sz.alignTo(Align));
  }

  const auto *AA = CVD->getAttr<OMPAllocateDeclAttr>();
  assert(AA->getAllocator() &&
         "Expected allocator expression for non-default allocator.");
  llvm::Value *Allocator = CGF.EmitScalarExpr(AA->getAllocator());
  // According to the standard, the original allocator type is a enum (integer).
  // Convert to pointer type, if required.
  if (Allocator->getType()->isIntegerTy())
    Allocator = CGF.Builder.CreateIntToPtr(Allocator, CGM.VoidPtrTy);
  else if (Allocator->getType()->isPointerTy())
    Allocator = CGF.Builder.CreatePointerBitCastOrAddrSpaceCast(Allocator,
                                                                CGM.VoidPtrTy);

  llvm::Value *Addr = OMPBuilder.createOMPAlloc(
      CGF.Builder, Size, Allocator,
      getNameWithSeparators({CVD->getName(), ".void.addr"}, ".", "."));
  llvm::CallInst *FreeCI =
      OMPBuilder.createOMPFree(CGF.Builder, Addr, Allocator);

  CGF.EHStack.pushCleanup<OMPAllocateCleanupTy>(NormalAndEHCleanup, FreeCI);
  Addr = CGF.Builder.CreatePointerBitCastOrAddrSpaceCast(
      Addr,
      CGF.ConvertTypeForMem(CGM.getContext().getPointerType(CVD->getType())),
      getNameWithSeparators({CVD->getName(), ".addr"}, ".", "."));
  return Address(Addr, CGF.ConvertTypeForMem(CVD->getType()), Align);
}

Address CodeGenFunction::OMPBuilderCBHelpers::getAddrOfThreadPrivate(
    CodeGenFunction &CGF, const VarDecl *VD, Address VDAddr,
    SourceLocation Loc) {
  CodeGenModule &CGM = CGF.CGM;
  if (CGM.getLangOpts().OpenMPUseTLS &&
      CGM.getContext().getTargetInfo().isTLSSupported())
    return VDAddr;

  llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();

  llvm::Type *VarTy = VDAddr.getElementType();
  llvm::Value *Data =
      CGF.Builder.CreatePointerCast(VDAddr.emitRawPointer(CGF), CGM.Int8PtrTy);
  llvm::ConstantInt *Size = CGM.getSize(CGM.GetTargetTypeStoreSize(VarTy));
  std::string Suffix = getNameWithSeparators({"cache", ""});
  llvm::Twine CacheName = Twine(CGM.getMangledName(VD)).concat(Suffix);

  llvm::CallInst *ThreadPrivateCacheCall =
      OMPBuilder.createCachedThreadPrivate(CGF.Builder, Data, Size, CacheName);

  return Address(ThreadPrivateCacheCall, CGM.Int8Ty, VDAddr.getAlignment());
}

std::string CodeGenFunction::OMPBuilderCBHelpers::getNameWithSeparators(
    ArrayRef<StringRef> Parts, StringRef FirstSeparator, StringRef Separator) {
  SmallString<128> Buffer;
  llvm::raw_svector_ostream OS(Buffer);
  StringRef Sep = FirstSeparator;
  for (StringRef Part : Parts) {
    OS << Sep << Part;
    Sep = Separator;
  }
  return OS.str().str();
}

void CodeGenFunction::OMPBuilderCBHelpers::EmitOMPInlinedRegionBody(
    CodeGenFunction &CGF, const Stmt *RegionBodyStmt, InsertPointTy AllocaIP,
    InsertPointTy CodeGenIP, Twine RegionName) {
  CGBuilderTy &Builder = CGF.Builder;
  Builder.restoreIP(CodeGenIP);
  llvm::BasicBlock *FiniBB = splitBBWithSuffix(Builder, /*CreateBranch=*/false,
                                               "." + RegionName + ".after");

  {
    OMPBuilderCBHelpers::InlinedRegionBodyRAII IRB(CGF, AllocaIP, *FiniBB);
    CGF.EmitStmt(RegionBodyStmt);
  }

  if (Builder.saveIP().isSet())
    Builder.CreateBr(FiniBB);
}

void CodeGenFunction::OMPBuilderCBHelpers::EmitOMPOutlinedRegionBody(
    CodeGenFunction &CGF, const Stmt *RegionBodyStmt, InsertPointTy AllocaIP,
    InsertPointTy CodeGenIP, Twine RegionName) {
  CGBuilderTy &Builder = CGF.Builder;
  Builder.restoreIP(CodeGenIP);
  llvm::BasicBlock *FiniBB = splitBBWithSuffix(Builder, /*CreateBranch=*/false,
                                               "." + RegionName + ".after");

  {
    OMPBuilderCBHelpers::OutlinedRegionBodyRAII IRB(CGF, AllocaIP, *FiniBB);
    CGF.EmitStmt(RegionBodyStmt);
  }

  if (Builder.saveIP().isSet())
    Builder.CreateBr(FiniBB);
}

void CodeGenFunction::EmitOMPParallelDirective(const OMPParallelDirective &S) {
  if (CGM.getLangOpts().OpenMPIRBuilder) {
    llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
    // Check if we have any if clause associated with the directive.
    llvm::Value *IfCond = nullptr;
    if (const auto *C = S.getSingleClause<OMPIfClause>())
      IfCond = EmitScalarExpr(C->getCondition(),
                              /*IgnoreResultAssign=*/true);

    llvm::Value *NumThreads = nullptr;
    if (const auto *NumThreadsClause = S.getSingleClause<OMPNumThreadsClause>())
      NumThreads = EmitScalarExpr(NumThreadsClause->getNumThreads(),
                                  /*IgnoreResultAssign=*/true);

    ProcBindKind ProcBind = OMP_PROC_BIND_default;
    if (const auto *ProcBindClause = S.getSingleClause<OMPProcBindClause>())
      ProcBind = ProcBindClause->getProcBindKind();

    using InsertPointTy = llvm::OpenMPIRBuilder::InsertPointTy;

    // The cleanup callback that finalizes all variabels at the given location,
    // thus calls destructors etc.
    auto FiniCB = [this](InsertPointTy IP) {
      OMPBuilderCBHelpers::FinalizeOMPRegion(*this, IP);
    };

    // Privatization callback that performs appropriate action for
    // shared/private/firstprivate/lastprivate/copyin/... variables.
    //
    // TODO: This defaults to shared right now.
    auto PrivCB = [](InsertPointTy AllocaIP, InsertPointTy CodeGenIP,
                     llvm::Value &, llvm::Value &Val, llvm::Value *&ReplVal) {
      // The next line is appropriate only for variables (Val) with the
      // data-sharing attribute "shared".
      ReplVal = &Val;

      return CodeGenIP;
    };

    const CapturedStmt *CS = S.getCapturedStmt(OMPD_parallel);
    const Stmt *ParallelRegionBodyStmt = CS->getCapturedStmt();

    auto BodyGenCB = [&, this](InsertPointTy AllocaIP,
                               InsertPointTy CodeGenIP) {
      OMPBuilderCBHelpers::EmitOMPOutlinedRegionBody(
          *this, ParallelRegionBodyStmt, AllocaIP, CodeGenIP, "parallel");
    };

    CGCapturedStmtInfo CGSI(*CS, CR_OpenMP);
    CodeGenFunction::CGCapturedStmtRAII CapInfoRAII(*this, &CGSI);
    llvm::OpenMPIRBuilder::InsertPointTy AllocaIP(
        AllocaInsertPt->getParent(), AllocaInsertPt->getIterator());
    Builder.restoreIP(
        OMPBuilder.createParallel(Builder, AllocaIP, BodyGenCB, PrivCB, FiniCB,
                                  IfCond, NumThreads, ProcBind, S.hasCancel()));
    return;
  }

  // Emit parallel region as a standalone region.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    OMPPrivateScope PrivateScope(CGF);
    emitOMPCopyinClause(CGF, S);
    (void)CGF.EmitOMPFirstprivateClause(S, PrivateScope);
    CGF.EmitOMPPrivateClause(S, PrivateScope);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.EmitStmt(S.getCapturedStmt(OMPD_parallel)->getCapturedStmt());
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_parallel);
  };
  {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    emitCommonOMPParallelDirective(*this, S, OMPD_parallel, CodeGen,
                                   emitEmptyBoundParameters);
    emitPostUpdateForReductionClause(*this, S,
                                     [](CodeGenFunction &) { return nullptr; });
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

void CodeGenFunction::EmitOMPMetaDirective(const OMPMetaDirective &S) {
  EmitStmt(S.getIfStmt());
}

namespace {
/// RAII to handle scopes for loop transformation directives.
class OMPTransformDirectiveScopeRAII {
  OMPLoopScope *Scope = nullptr;
  CodeGenFunction::CGCapturedStmtInfo *CGSI = nullptr;
  CodeGenFunction::CGCapturedStmtRAII *CapInfoRAII = nullptr;

  OMPTransformDirectiveScopeRAII(const OMPTransformDirectiveScopeRAII &) =
      delete;
  OMPTransformDirectiveScopeRAII &
  operator=(const OMPTransformDirectiveScopeRAII &) = delete;

public:
  OMPTransformDirectiveScopeRAII(CodeGenFunction &CGF, const Stmt *S) {
    if (const auto *Dir = dyn_cast<OMPLoopBasedDirective>(S)) {
      Scope = new OMPLoopScope(CGF, *Dir);
      CGSI = new CodeGenFunction::CGCapturedStmtInfo(CR_OpenMP);
      CapInfoRAII = new CodeGenFunction::CGCapturedStmtRAII(CGF, CGSI);
    }
  }
  ~OMPTransformDirectiveScopeRAII() {
    if (!Scope)
      return;
    delete CapInfoRAII;
    delete CGSI;
    delete Scope;
  }
};
} // namespace

static void emitBody(CodeGenFunction &CGF, const Stmt *S, const Stmt *NextLoop,
                     int MaxLevel, int Level = 0) {
  assert(Level < MaxLevel && "Too deep lookup during loop body codegen.");
  const Stmt *SimplifiedS = S->IgnoreContainers();
  if (const auto *CS = dyn_cast<CompoundStmt>(SimplifiedS)) {
    PrettyStackTraceLoc CrashInfo(
        CGF.getContext().getSourceManager(), CS->getLBracLoc(),
        "LLVM IR generation of compound statement ('{}')");

    // Keep track of the current cleanup stack depth, including debug scopes.
    CodeGenFunction::LexicalScope Scope(CGF, S->getSourceRange());
    for (const Stmt *CurStmt : CS->body())
      emitBody(CGF, CurStmt, NextLoop, MaxLevel, Level);
    return;
  }
  if (SimplifiedS == NextLoop) {
    if (auto *Dir = dyn_cast<OMPLoopTransformationDirective>(SimplifiedS))
      SimplifiedS = Dir->getTransformedStmt();
    if (const auto *CanonLoop = dyn_cast<OMPCanonicalLoop>(SimplifiedS))
      SimplifiedS = CanonLoop->getLoopStmt();
    if (const auto *For = dyn_cast<ForStmt>(SimplifiedS)) {
      S = For->getBody();
    } else {
      assert(isa<CXXForRangeStmt>(SimplifiedS) &&
             "Expected canonical for loop or range-based for loop.");
      const auto *CXXFor = cast<CXXForRangeStmt>(SimplifiedS);
      CGF.EmitStmt(CXXFor->getLoopVarStmt());
      S = CXXFor->getBody();
    }
    if (Level + 1 < MaxLevel) {
      NextLoop = OMPLoopDirective::tryToFindNextInnerLoop(
          S, /*TryImperfectlyNestedLoops=*/true);
      emitBody(CGF, S, NextLoop, MaxLevel, Level + 1);
      return;
    }
  }
  CGF.EmitStmt(S);
}

void CodeGenFunction::EmitOMPLoopBody(const OMPLoopDirective &D,
                                      JumpDest LoopExit) {
  RunCleanupsScope BodyScope(*this);
  // Update counters values on current iteration.
  for (const Expr *UE : D.updates())
    EmitIgnoredExpr(UE);
  // Update the linear variables.
  // In distribute directives only loop counters may be marked as linear, no
  // need to generate the code for them.
  if (!isOpenMPDistributeDirective(D.getDirectiveKind())) {
    for (const auto *C : D.getClausesOfKind<OMPLinearClause>()) {
      for (const Expr *UE : C->updates())
        EmitIgnoredExpr(UE);
    }
  }

  // On a continue in the body, jump to the end.
  JumpDest Continue = getJumpDestInCurrentScope("omp.body.continue");
  BreakContinueStack.push_back(BreakContinue(LoopExit, Continue));
  for (const Expr *E : D.finals_conditions()) {
    if (!E)
      continue;
    // Check that loop counter in non-rectangular nest fits into the iteration
    // space.
    llvm::BasicBlock *NextBB = createBasicBlock("omp.body.next");
    EmitBranchOnBoolExpr(E, NextBB, Continue.getBlock(),
                         getProfileCount(D.getBody()));
    EmitBlock(NextBB);
  }

  OMPPrivateScope InscanScope(*this);
  EmitOMPReductionClauseInit(D, InscanScope, /*ForInscan=*/true);
  bool IsInscanRegion = InscanScope.Privatize();
  if (IsInscanRegion) {
    // Need to remember the block before and after scan directive
    // to dispatch them correctly depending on the clause used in
    // this directive, inclusive or exclusive. For inclusive scan the natural
    // order of the blocks is used, for exclusive clause the blocks must be
    // executed in reverse order.
    OMPBeforeScanBlock = createBasicBlock("omp.before.scan.bb");
    OMPAfterScanBlock = createBasicBlock("omp.after.scan.bb");
    // No need to allocate inscan exit block, in simd mode it is selected in the
    // codegen for the scan directive.
    if (D.getDirectiveKind() != OMPD_simd && !getLangOpts().OpenMPSimd)
      OMPScanExitBlock = createBasicBlock("omp.exit.inscan.bb");
    OMPScanDispatch = createBasicBlock("omp.inscan.dispatch");
    EmitBranch(OMPScanDispatch);
    EmitBlock(OMPBeforeScanBlock);
  }

  // Emit loop variables for C++ range loops.
  const Stmt *Body =
      D.getInnermostCapturedStmt()->getCapturedStmt()->IgnoreContainers();
  // Emit loop body.
  emitBody(*this, Body,
           OMPLoopBasedDirective::tryToFindNextInnerLoop(
               Body, /*TryImperfectlyNestedLoops=*/true),
           D.getLoopsNumber());

  // Jump to the dispatcher at the end of the loop body.
  if (IsInscanRegion)
    EmitBranch(OMPScanExitBlock);

  // The end (updates/cleanups).
  EmitBlock(Continue.getBlock());
  BreakContinueStack.pop_back();
}

using EmittedClosureTy = std::pair<llvm::Function *, llvm::Value *>;

/// Emit a captured statement and return the function as well as its captured
/// closure context.
static EmittedClosureTy emitCapturedStmtFunc(CodeGenFunction &ParentCGF,
                                             const CapturedStmt *S) {
  LValue CapStruct = ParentCGF.InitCapturedStruct(*S);
  CodeGenFunction CGF(ParentCGF.CGM, /*suppressNewContext=*/true);
  std::unique_ptr<CodeGenFunction::CGCapturedStmtInfo> CSI =
      std::make_unique<CodeGenFunction::CGCapturedStmtInfo>(*S);
  CodeGenFunction::CGCapturedStmtRAII CapInfoRAII(CGF, CSI.get());
  llvm::Function *F = CGF.GenerateCapturedStmtFunction(*S);

  return {F, CapStruct.getPointer(ParentCGF)};
}

/// Emit a call to a previously captured closure.
static llvm::CallInst *
emitCapturedStmtCall(CodeGenFunction &ParentCGF, EmittedClosureTy Cap,
                     llvm::ArrayRef<llvm::Value *> Args) {
  // Append the closure context to the argument.
  SmallVector<llvm::Value *> EffectiveArgs;
  EffectiveArgs.reserve(Args.size() + 1);
  llvm::append_range(EffectiveArgs, Args);
  EffectiveArgs.push_back(Cap.second);

  return ParentCGF.Builder.CreateCall(Cap.first, EffectiveArgs);
}

llvm::CanonicalLoopInfo *
CodeGenFunction::EmitOMPCollapsedCanonicalLoopNest(const Stmt *S, int Depth) {
  assert(Depth == 1 && "Nested loops with OpenMPIRBuilder not yet implemented");

  // The caller is processing the loop-associated directive processing the \p
  // Depth loops nested in \p S. Put the previous pending loop-associated
  // directive to the stack. If the current loop-associated directive is a loop
  // transformation directive, it will push its generated loops onto the stack
  // such that together with the loops left here they form the combined loop
  // nest for the parent loop-associated directive.
  int ParentExpectedOMPLoopDepth = ExpectedOMPLoopDepth;
  ExpectedOMPLoopDepth = Depth;

  EmitStmt(S);
  assert(OMPLoopNestStack.size() >= (size_t)Depth && "Found too few loops");

  // The last added loop is the outermost one.
  llvm::CanonicalLoopInfo *Result = OMPLoopNestStack.back();

  // Pop the \p Depth loops requested by the call from that stack and restore
  // the previous context.
  OMPLoopNestStack.pop_back_n(Depth);
  ExpectedOMPLoopDepth = ParentExpectedOMPLoopDepth;

  return Result;
}

void CodeGenFunction::EmitOMPCanonicalLoop(const OMPCanonicalLoop *S) {
  const Stmt *SyntacticalLoop = S->getLoopStmt();
  if (!getLangOpts().OpenMPIRBuilder) {
    // Ignore if OpenMPIRBuilder is not enabled.
    EmitStmt(SyntacticalLoop);
    return;
  }

  LexicalScope ForScope(*this, S->getSourceRange());

  // Emit init statements. The Distance/LoopVar funcs may reference variable
  // declarations they contain.
  const Stmt *BodyStmt;
  if (const auto *For = dyn_cast<ForStmt>(SyntacticalLoop)) {
    if (const Stmt *InitStmt = For->getInit())
      EmitStmt(InitStmt);
    BodyStmt = For->getBody();
  } else if (const auto *RangeFor =
                 dyn_cast<CXXForRangeStmt>(SyntacticalLoop)) {
    if (const DeclStmt *RangeStmt = RangeFor->getRangeStmt())
      EmitStmt(RangeStmt);
    if (const DeclStmt *BeginStmt = RangeFor->getBeginStmt())
      EmitStmt(BeginStmt);
    if (const DeclStmt *EndStmt = RangeFor->getEndStmt())
      EmitStmt(EndStmt);
    if (const DeclStmt *LoopVarStmt = RangeFor->getLoopVarStmt())
      EmitStmt(LoopVarStmt);
    BodyStmt = RangeFor->getBody();
  } else
    llvm_unreachable("Expected for-stmt or range-based for-stmt");

  // Emit closure for later use. By-value captures will be captured here.
  const CapturedStmt *DistanceFunc = S->getDistanceFunc();
  EmittedClosureTy DistanceClosure = emitCapturedStmtFunc(*this, DistanceFunc);
  const CapturedStmt *LoopVarFunc = S->getLoopVarFunc();
  EmittedClosureTy LoopVarClosure = emitCapturedStmtFunc(*this, LoopVarFunc);

  // Call the distance function to get the number of iterations of the loop to
  // come.
  QualType LogicalTy = DistanceFunc->getCapturedDecl()
                           ->getParam(0)
                           ->getType()
                           .getNonReferenceType();
  RawAddress CountAddr = CreateMemTemp(LogicalTy, ".count.addr");
  emitCapturedStmtCall(*this, DistanceClosure, {CountAddr.getPointer()});
  llvm::Value *DistVal = Builder.CreateLoad(CountAddr, ".count");

  // Emit the loop structure.
  llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
  auto BodyGen = [&, this](llvm::OpenMPIRBuilder::InsertPointTy CodeGenIP,
                           llvm::Value *IndVar) {
    Builder.restoreIP(CodeGenIP);

    // Emit the loop body: Convert the logical iteration number to the loop
    // variable and emit the body.
    const DeclRefExpr *LoopVarRef = S->getLoopVarRef();
    LValue LCVal = EmitLValue(LoopVarRef);
    Address LoopVarAddress = LCVal.getAddress();
    emitCapturedStmtCall(*this, LoopVarClosure,
                         {LoopVarAddress.emitRawPointer(*this), IndVar});

    RunCleanupsScope BodyScope(*this);
    EmitStmt(BodyStmt);
  };
  llvm::CanonicalLoopInfo *CL =
      OMPBuilder.createCanonicalLoop(Builder, BodyGen, DistVal);

  // Finish up the loop.
  Builder.restoreIP(CL->getAfterIP());
  ForScope.ForceCleanup();

  // Remember the CanonicalLoopInfo for parent AST nodes consuming it.
  OMPLoopNestStack.push_back(CL);
}

void CodeGenFunction::EmitOMPInnerLoop(
    const OMPExecutableDirective &S, bool RequiresCleanup, const Expr *LoopCond,
    const Expr *IncExpr,
    const llvm::function_ref<void(CodeGenFunction &)> BodyGen,
    const llvm::function_ref<void(CodeGenFunction &)> PostIncGen) {
  auto LoopExit = getJumpDestInCurrentScope("omp.inner.for.end");

  // Start the loop with a block that tests the condition.
  auto CondBlock = createBasicBlock("omp.inner.for.cond");
  EmitBlock(CondBlock);
  const SourceRange R = S.getSourceRange();

  // If attributes are attached, push to the basic block with them.
  const auto &OMPED = cast<OMPExecutableDirective>(S);
  const CapturedStmt *ICS = OMPED.getInnermostCapturedStmt();
  const Stmt *SS = ICS->getCapturedStmt();
  const AttributedStmt *AS = dyn_cast_or_null<AttributedStmt>(SS);
  OMPLoopNestStack.clear();
  if (AS)
    LoopStack.push(CondBlock, CGM.getContext(), CGM.getCodeGenOpts(),
                   AS->getAttrs(), SourceLocToDebugLoc(R.getBegin()),
                   SourceLocToDebugLoc(R.getEnd()));
  else
    LoopStack.push(CondBlock, SourceLocToDebugLoc(R.getBegin()),
                   SourceLocToDebugLoc(R.getEnd()));

  // If there are any cleanups between here and the loop-exit scope,
  // create a block to stage a loop exit along.
  llvm::BasicBlock *ExitBlock = LoopExit.getBlock();
  if (RequiresCleanup)
    ExitBlock = createBasicBlock("omp.inner.for.cond.cleanup");

  llvm::BasicBlock *LoopBody = createBasicBlock("omp.inner.for.body");

  // Emit condition.
  EmitBranchOnBoolExpr(LoopCond, LoopBody, ExitBlock, getProfileCount(&S));
  if (ExitBlock != LoopExit.getBlock()) {
    EmitBlock(ExitBlock);
    EmitBranchThroughCleanup(LoopExit);
  }

  EmitBlock(LoopBody);
  incrementProfileCounter(&S);

  // Create a block for the increment.
  JumpDest Continue = getJumpDestInCurrentScope("omp.inner.for.inc");
  BreakContinueStack.push_back(BreakContinue(LoopExit, Continue));

  BodyGen(*this);

  // Emit "IV = IV + 1" and a back-edge to the condition block.
  EmitBlock(Continue.getBlock());
  EmitIgnoredExpr(IncExpr);
  PostIncGen(*this);
  BreakContinueStack.pop_back();
  EmitBranch(CondBlock);
  LoopStack.pop();
  // Emit the fall-through block.
  EmitBlock(LoopExit.getBlock());
}

bool CodeGenFunction::EmitOMPLinearClauseInit(const OMPLoopDirective &D) {
  if (!HaveInsertPoint())
    return false;
  // Emit inits for the linear variables.
  bool HasLinears = false;
  for (const auto *C : D.getClausesOfKind<OMPLinearClause>()) {
    for (const Expr *Init : C->inits()) {
      HasLinears = true;
      const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(Init)->getDecl());
      if (const auto *Ref =
              dyn_cast<DeclRefExpr>(VD->getInit()->IgnoreImpCasts())) {
        AutoVarEmission Emission = EmitAutoVarAlloca(*VD);
        const auto *OrigVD = cast<VarDecl>(Ref->getDecl());
        DeclRefExpr DRE(getContext(), const_cast<VarDecl *>(OrigVD),
                        CapturedStmtInfo->lookup(OrigVD) != nullptr,
                        VD->getInit()->getType(), VK_LValue,
                        VD->getInit()->getExprLoc());
        EmitExprAsInit(
            &DRE, VD,
            MakeAddrLValue(Emission.getAllocatedAddress(), VD->getType()),
            /*capturedByInit=*/false);
        EmitAutoVarCleanups(Emission);
      } else {
        EmitVarDecl(*VD);
      }
    }
    // Emit the linear steps for the linear clauses.
    // If a step is not constant, it is pre-calculated before the loop.
    if (const auto *CS = cast_or_null<BinaryOperator>(C->getCalcStep()))
      if (const auto *SaveRef = cast<DeclRefExpr>(CS->getLHS())) {
        EmitVarDecl(*cast<VarDecl>(SaveRef->getDecl()));
        // Emit calculation of the linear step.
        EmitIgnoredExpr(CS);
      }
  }
  return HasLinears;
}

void CodeGenFunction::EmitOMPLinearClauseFinal(
    const OMPLoopDirective &D,
    const llvm::function_ref<llvm::Value *(CodeGenFunction &)> CondGen) {
  if (!HaveInsertPoint())
    return;
  llvm::BasicBlock *DoneBB = nullptr;
  // Emit the final values of the linear variables.
  for (const auto *C : D.getClausesOfKind<OMPLinearClause>()) {
    auto IC = C->varlist_begin();
    for (const Expr *F : C->finals()) {
      if (!DoneBB) {
        if (llvm::Value *Cond = CondGen(*this)) {
          // If the first post-update expression is found, emit conditional
          // block if it was requested.
          llvm::BasicBlock *ThenBB = createBasicBlock(".omp.linear.pu");
          DoneBB = createBasicBlock(".omp.linear.pu.done");
          Builder.CreateCondBr(Cond, ThenBB, DoneBB);
          EmitBlock(ThenBB);
        }
      }
      const auto *OrigVD = cast<VarDecl>(cast<DeclRefExpr>(*IC)->getDecl());
      DeclRefExpr DRE(getContext(), const_cast<VarDecl *>(OrigVD),
                      CapturedStmtInfo->lookup(OrigVD) != nullptr,
                      (*IC)->getType(), VK_LValue, (*IC)->getExprLoc());
      Address OrigAddr = EmitLValue(&DRE).getAddress();
      CodeGenFunction::OMPPrivateScope VarScope(*this);
      VarScope.addPrivate(OrigVD, OrigAddr);
      (void)VarScope.Privatize();
      EmitIgnoredExpr(F);
      ++IC;
    }
    if (const Expr *PostUpdate = C->getPostUpdateExpr())
      EmitIgnoredExpr(PostUpdate);
  }
  if (DoneBB)
    EmitBlock(DoneBB, /*IsFinished=*/true);
}

static void emitAlignedClause(CodeGenFunction &CGF,
                              const OMPExecutableDirective &D) {
  if (!CGF.HaveInsertPoint())
    return;
  for (const auto *Clause : D.getClausesOfKind<OMPAlignedClause>()) {
    llvm::APInt ClauseAlignment(64, 0);
    if (const Expr *AlignmentExpr = Clause->getAlignment()) {
      auto *AlignmentCI =
          cast<llvm::ConstantInt>(CGF.EmitScalarExpr(AlignmentExpr));
      ClauseAlignment = AlignmentCI->getValue();
    }
    for (const Expr *E : Clause->varlists()) {
      llvm::APInt Alignment(ClauseAlignment);
      if (Alignment == 0) {
        // OpenMP [2.8.1, Description]
        // If no optional parameter is specified, implementation-defined default
        // alignments for SIMD instructions on the target platforms are assumed.
        Alignment =
            CGF.getContext()
                .toCharUnitsFromBits(CGF.getContext().getOpenMPDefaultSimdAlign(
                    E->getType()->getPointeeType()))
                .getQuantity();
      }
      assert((Alignment == 0 || Alignment.isPowerOf2()) &&
             "alignment is not power of 2");
      if (Alignment != 0) {
        llvm::Value *PtrValue = CGF.EmitScalarExpr(E);
        CGF.emitAlignmentAssumption(
            PtrValue, E, /*No second loc needed*/ SourceLocation(),
            llvm::ConstantInt::get(CGF.getLLVMContext(), Alignment));
      }
    }
  }
}

void CodeGenFunction::EmitOMPPrivateLoopCounters(
    const OMPLoopDirective &S, CodeGenFunction::OMPPrivateScope &LoopScope) {
  if (!HaveInsertPoint())
    return;
  auto I = S.private_counters().begin();
  for (const Expr *E : S.counters()) {
    const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl());
    const auto *PrivateVD = cast<VarDecl>(cast<DeclRefExpr>(*I)->getDecl());
    // Emit var without initialization.
    AutoVarEmission VarEmission = EmitAutoVarAlloca(*PrivateVD);
    EmitAutoVarCleanups(VarEmission);
    LocalDeclMap.erase(PrivateVD);
    (void)LoopScope.addPrivate(VD, VarEmission.getAllocatedAddress());
    if (LocalDeclMap.count(VD) || CapturedStmtInfo->lookup(VD) ||
        VD->hasGlobalStorage()) {
      DeclRefExpr DRE(getContext(), const_cast<VarDecl *>(VD),
                      LocalDeclMap.count(VD) || CapturedStmtInfo->lookup(VD),
                      E->getType(), VK_LValue, E->getExprLoc());
      (void)LoopScope.addPrivate(PrivateVD, EmitLValue(&DRE).getAddress());
    } else {
      (void)LoopScope.addPrivate(PrivateVD, VarEmission.getAllocatedAddress());
    }
    ++I;
  }
  // Privatize extra loop counters used in loops for ordered(n) clauses.
  for (const auto *C : S.getClausesOfKind<OMPOrderedClause>()) {
    if (!C->getNumForLoops())
      continue;
    for (unsigned I = S.getLoopsNumber(), E = C->getLoopNumIterations().size();
         I < E; ++I) {
      const auto *DRE = cast<DeclRefExpr>(C->getLoopCounter(I));
      const auto *VD = cast<VarDecl>(DRE->getDecl());
      // Override only those variables that can be captured to avoid re-emission
      // of the variables declared within the loops.
      if (DRE->refersToEnclosingVariableOrCapture()) {
        (void)LoopScope.addPrivate(
            VD, CreateMemTemp(DRE->getType(), VD->getName()));
      }
    }
  }
}

static void emitPreCond(CodeGenFunction &CGF, const OMPLoopDirective &S,
                        const Expr *Cond, llvm::BasicBlock *TrueBlock,
                        llvm::BasicBlock *FalseBlock, uint64_t TrueCount) {
  if (!CGF.HaveInsertPoint())
    return;
  {
    CodeGenFunction::OMPPrivateScope PreCondScope(CGF);
    CGF.EmitOMPPrivateLoopCounters(S, PreCondScope);
    (void)PreCondScope.Privatize();
    // Get initial values of real counters.
    for (const Expr *I : S.inits()) {
      CGF.EmitIgnoredExpr(I);
    }
  }
  // Create temp loop control variables with their init values to support
  // non-rectangular loops.
  CodeGenFunction::OMPMapVars PreCondVars;
  for (const Expr *E : S.dependent_counters()) {
    if (!E)
      continue;
    assert(!E->getType().getNonReferenceType()->isRecordType() &&
           "dependent counter must not be an iterator.");
    const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl());
    Address CounterAddr =
        CGF.CreateMemTemp(VD->getType().getNonReferenceType());
    (void)PreCondVars.setVarAddr(CGF, VD, CounterAddr);
  }
  (void)PreCondVars.apply(CGF);
  for (const Expr *E : S.dependent_inits()) {
    if (!E)
      continue;
    CGF.EmitIgnoredExpr(E);
  }
  // Check that loop is executed at least one time.
  CGF.EmitBranchOnBoolExpr(Cond, TrueBlock, FalseBlock, TrueCount);
  PreCondVars.restore(CGF);
}

void CodeGenFunction::EmitOMPLinearClause(
    const OMPLoopDirective &D, CodeGenFunction::OMPPrivateScope &PrivateScope) {
  if (!HaveInsertPoint())
    return;
  llvm::DenseSet<const VarDecl *> SIMDLCVs;
  if (isOpenMPSimdDirective(D.getDirectiveKind())) {
    const auto *LoopDirective = cast<OMPLoopDirective>(&D);
    for (const Expr *C : LoopDirective->counters()) {
      SIMDLCVs.insert(
          cast<VarDecl>(cast<DeclRefExpr>(C)->getDecl())->getCanonicalDecl());
    }
  }
  for (const auto *C : D.getClausesOfKind<OMPLinearClause>()) {
    auto CurPrivate = C->privates().begin();
    for (const Expr *E : C->varlists()) {
      const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl());
      const auto *PrivateVD =
          cast<VarDecl>(cast<DeclRefExpr>(*CurPrivate)->getDecl());
      if (!SIMDLCVs.count(VD->getCanonicalDecl())) {
        // Emit private VarDecl with copy init.
        EmitVarDecl(*PrivateVD);
        bool IsRegistered =
            PrivateScope.addPrivate(VD, GetAddrOfLocalVar(PrivateVD));
        assert(IsRegistered && "linear var already registered as private");
        // Silence the warning about unused variable.
        (void)IsRegistered;
      } else {
        EmitVarDecl(*PrivateVD);
      }
      ++CurPrivate;
    }
  }
}

static void emitSimdlenSafelenClause(CodeGenFunction &CGF,
                                     const OMPExecutableDirective &D) {
  if (!CGF.HaveInsertPoint())
    return;
  if (const auto *C = D.getSingleClause<OMPSimdlenClause>()) {
    RValue Len = CGF.EmitAnyExpr(C->getSimdlen(), AggValueSlot::ignored(),
                                 /*ignoreResult=*/true);
    auto *Val = cast<llvm::ConstantInt>(Len.getScalarVal());
    CGF.LoopStack.setVectorizeWidth(Val->getZExtValue());
    // In presence of finite 'safelen', it may be unsafe to mark all
    // the memory instructions parallel, because loop-carried
    // dependences of 'safelen' iterations are possible.
    CGF.LoopStack.setParallel(!D.getSingleClause<OMPSafelenClause>());
  } else if (const auto *C = D.getSingleClause<OMPSafelenClause>()) {
    RValue Len = CGF.EmitAnyExpr(C->getSafelen(), AggValueSlot::ignored(),
                                 /*ignoreResult=*/true);
    auto *Val = cast<llvm::ConstantInt>(Len.getScalarVal());
    CGF.LoopStack.setVectorizeWidth(Val->getZExtValue());
    // In presence of finite 'safelen', it may be unsafe to mark all
    // the memory instructions parallel, because loop-carried
    // dependences of 'safelen' iterations are possible.
    CGF.LoopStack.setParallel(/*Enable=*/false);
  }
}

void CodeGenFunction::EmitOMPSimdInit(const OMPLoopDirective &D) {
  // Walk clauses and process safelen/lastprivate.
  LoopStack.setParallel(/*Enable=*/true);
  LoopStack.setVectorizeEnable();
  emitSimdlenSafelenClause(*this, D);
  if (const auto *C = D.getSingleClause<OMPOrderClause>())
    if (C->getKind() == OMPC_ORDER_concurrent)
      LoopStack.setParallel(/*Enable=*/true);
  if ((D.getDirectiveKind() == OMPD_simd ||
       (getLangOpts().OpenMPSimd &&
        isOpenMPSimdDirective(D.getDirectiveKind()))) &&
      llvm::any_of(D.getClausesOfKind<OMPReductionClause>(),
                   [](const OMPReductionClause *C) {
                     return C->getModifier() == OMPC_REDUCTION_inscan;
                   }))
    // Disable parallel access in case of prefix sum.
    LoopStack.setParallel(/*Enable=*/false);
}

void CodeGenFunction::EmitOMPSimdFinal(
    const OMPLoopDirective &D,
    const llvm::function_ref<llvm::Value *(CodeGenFunction &)> CondGen) {
  if (!HaveInsertPoint())
    return;
  llvm::BasicBlock *DoneBB = nullptr;
  auto IC = D.counters().begin();
  auto IPC = D.private_counters().begin();
  for (const Expr *F : D.finals()) {
    const auto *OrigVD = cast<VarDecl>(cast<DeclRefExpr>((*IC))->getDecl());
    const auto *PrivateVD = cast<VarDecl>(cast<DeclRefExpr>((*IPC))->getDecl());
    const auto *CED = dyn_cast<OMPCapturedExprDecl>(OrigVD);
    if (LocalDeclMap.count(OrigVD) || CapturedStmtInfo->lookup(OrigVD) ||
        OrigVD->hasGlobalStorage() || CED) {
      if (!DoneBB) {
        if (llvm::Value *Cond = CondGen(*this)) {
          // If the first post-update expression is found, emit conditional
          // block if it was requested.
          llvm::BasicBlock *ThenBB = createBasicBlock(".omp.final.then");
          DoneBB = createBasicBlock(".omp.final.done");
          Builder.CreateCondBr(Cond, ThenBB, DoneBB);
          EmitBlock(ThenBB);
        }
      }
      Address OrigAddr = Address::invalid();
      if (CED) {
        OrigAddr = EmitLValue(CED->getInit()->IgnoreImpCasts()).getAddress();
      } else {
        DeclRefExpr DRE(getContext(), const_cast<VarDecl *>(PrivateVD),
                        /*RefersToEnclosingVariableOrCapture=*/false,
                        (*IPC)->getType(), VK_LValue, (*IPC)->getExprLoc());
        OrigAddr = EmitLValue(&DRE).getAddress();
      }
      OMPPrivateScope VarScope(*this);
      VarScope.addPrivate(OrigVD, OrigAddr);
      (void)VarScope.Privatize();
      EmitIgnoredExpr(F);
    }
    ++IC;
    ++IPC;
  }
  if (DoneBB)
    EmitBlock(DoneBB, /*IsFinished=*/true);
}

static void emitOMPLoopBodyWithStopPoint(CodeGenFunction &CGF,
                                         const OMPLoopDirective &S,
                                         CodeGenFunction::JumpDest LoopExit) {
  CGF.EmitOMPLoopBody(S, LoopExit);
  CGF.EmitStopPoint(&S);
}

/// Emit a helper variable and return corresponding lvalue.
static LValue EmitOMPHelperVar(CodeGenFunction &CGF,
                               const DeclRefExpr *Helper) {
  auto VDecl = cast<VarDecl>(Helper->getDecl());
  CGF.EmitVarDecl(*VDecl);
  return CGF.EmitLValue(Helper);
}

static void emitCommonSimdLoop(CodeGenFunction &CGF, const OMPLoopDirective &S,
                               const RegionCodeGenTy &SimdInitGen,
                               const RegionCodeGenTy &BodyCodeGen) {
  auto &&ThenGen = [&S, &SimdInitGen, &BodyCodeGen](CodeGenFunction &CGF,
                                                    PrePostActionTy &) {
    CGOpenMPRuntime::NontemporalDeclsRAII NontemporalsRegion(CGF.CGM, S);
    CodeGenFunction::OMPLocalDeclMapRAII Scope(CGF);
    SimdInitGen(CGF);

    BodyCodeGen(CGF);
  };
  auto &&ElseGen = [&BodyCodeGen](CodeGenFunction &CGF, PrePostActionTy &) {
    CodeGenFunction::OMPLocalDeclMapRAII Scope(CGF);
    CGF.LoopStack.setVectorizeEnable(/*Enable=*/false);

    BodyCodeGen(CGF);
  };
  const Expr *IfCond = nullptr;
  if (isOpenMPSimdDirective(S.getDirectiveKind())) {
    for (const auto *C : S.getClausesOfKind<OMPIfClause>()) {
      if (CGF.getLangOpts().OpenMP >= 50 &&
          (C->getNameModifier() == OMPD_unknown ||
           C->getNameModifier() == OMPD_simd)) {
        IfCond = C->getCondition();
        break;
      }
    }
  }
  if (IfCond) {
    CGF.CGM.getOpenMPRuntime().emitIfClause(CGF, IfCond, ThenGen, ElseGen);
  } else {
    RegionCodeGenTy ThenRCG(ThenGen);
    ThenRCG(CGF);
  }
}

static void emitOMPSimdRegion(CodeGenFunction &CGF, const OMPLoopDirective &S,
                              PrePostActionTy &Action) {
  Action.Enter(CGF);
  assert(isOpenMPSimdDirective(S.getDirectiveKind()) &&
         "Expected simd directive");
  OMPLoopScope PreInitScope(CGF, S);
  // if (PreCond) {
  //   for (IV in 0..LastIteration) BODY;
  //   <Final counter/linear vars updates>;
  // }
  //
  if (isOpenMPDistributeDirective(S.getDirectiveKind()) ||
      isOpenMPWorksharingDirective(S.getDirectiveKind()) ||
      isOpenMPTaskLoopDirective(S.getDirectiveKind())) {
    (void)EmitOMPHelperVar(CGF, cast<DeclRefExpr>(S.getLowerBoundVariable()));
    (void)EmitOMPHelperVar(CGF, cast<DeclRefExpr>(S.getUpperBoundVariable()));
  }

  // Emit: if (PreCond) - begin.
  // If the condition constant folds and can be elided, avoid emitting the
  // whole loop.
  bool CondConstant;
  llvm::BasicBlock *ContBlock = nullptr;
  if (CGF.ConstantFoldsToSimpleInteger(S.getPreCond(), CondConstant)) {
    if (!CondConstant)
      return;
  } else {
    llvm::BasicBlock *ThenBlock = CGF.createBasicBlock("simd.if.then");
    ContBlock = CGF.createBasicBlock("simd.if.end");
    emitPreCond(CGF, S, S.getPreCond(), ThenBlock, ContBlock,
                CGF.getProfileCount(&S));
    CGF.EmitBlock(ThenBlock);
    CGF.incrementProfileCounter(&S);
  }

  // Emit the loop iteration variable.
  const Expr *IVExpr = S.getIterationVariable();
  const auto *IVDecl = cast<VarDecl>(cast<DeclRefExpr>(IVExpr)->getDecl());
  CGF.EmitVarDecl(*IVDecl);
  CGF.EmitIgnoredExpr(S.getInit());

  // Emit the iterations count variable.
  // If it is not a variable, Sema decided to calculate iterations count on
  // each iteration (e.g., it is foldable into a constant).
  if (const auto *LIExpr = dyn_cast<DeclRefExpr>(S.getLastIteration())) {
    CGF.EmitVarDecl(*cast<VarDecl>(LIExpr->getDecl()));
    // Emit calculation of the iterations count.
    CGF.EmitIgnoredExpr(S.getCalcLastIteration());
  }

  emitAlignedClause(CGF, S);
  (void)CGF.EmitOMPLinearClauseInit(S);
  {
    CodeGenFunction::OMPPrivateScope LoopScope(CGF);
    CGF.EmitOMPPrivateClause(S, LoopScope);
    CGF.EmitOMPPrivateLoopCounters(S, LoopScope);
    CGF.EmitOMPLinearClause(S, LoopScope);
    CGF.EmitOMPReductionClauseInit(S, LoopScope);
    CGOpenMPRuntime::LastprivateConditionalRAII LPCRegion(
        CGF, S, CGF.EmitLValue(S.getIterationVariable()));
    bool HasLastprivateClause = CGF.EmitOMPLastprivateClauseInit(S, LoopScope);
    (void)LoopScope.Privatize();
    if (isOpenMPTargetExecutionDirective(S.getDirectiveKind()))
      CGF.CGM.getOpenMPRuntime().adjustTargetSpecificDataForLambdas(CGF, S);

    emitCommonSimdLoop(
        CGF, S,
        [&S](CodeGenFunction &CGF, PrePostActionTy &) {
          CGF.EmitOMPSimdInit(S);
        },
        [&S, &LoopScope](CodeGenFunction &CGF, PrePostActionTy &) {
          CGF.EmitOMPInnerLoop(
              S, LoopScope.requiresCleanups(), S.getCond(), S.getInc(),
              [&S](CodeGenFunction &CGF) {
                emitOMPLoopBodyWithStopPoint(CGF, S,
                                             CodeGenFunction::JumpDest());
              },
              [](CodeGenFunction &) {});
        });
    CGF.EmitOMPSimdFinal(S, [](CodeGenFunction &) { return nullptr; });
    // Emit final copy of the lastprivate variables at the end of loops.
    if (HasLastprivateClause)
      CGF.EmitOMPLastprivateClauseFinal(S, /*NoFinals=*/true);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_simd);
    emitPostUpdateForReductionClause(CGF, S,
                                     [](CodeGenFunction &) { return nullptr; });
    LoopScope.restoreMap();
    CGF.EmitOMPLinearClauseFinal(S, [](CodeGenFunction &) { return nullptr; });
  }
  // Emit: if (PreCond) - end.
  if (ContBlock) {
    CGF.EmitBranch(ContBlock);
    CGF.EmitBlock(ContBlock, true);
  }
}

static bool isSupportedByOpenMPIRBuilder(const OMPSimdDirective &S) {
  // Check for unsupported clauses
  for (OMPClause *C : S.clauses()) {
    // Currently only order, simdlen and safelen clauses are supported
    if (!(isa<OMPSimdlenClause>(C) || isa<OMPSafelenClause>(C) ||
          isa<OMPOrderClause>(C) || isa<OMPAlignedClause>(C)))
      return false;
  }

  // Check if we have a statement with the ordered directive.
  // Visit the statement hierarchy to find a compound statement
  // with a ordered directive in it.
  if (const auto *CanonLoop = dyn_cast<OMPCanonicalLoop>(S.getRawStmt())) {
    if (const Stmt *SyntacticalLoop = CanonLoop->getLoopStmt()) {
      for (const Stmt *SubStmt : SyntacticalLoop->children()) {
        if (!SubStmt)
          continue;
        if (const CompoundStmt *CS = dyn_cast<CompoundStmt>(SubStmt)) {
          for (const Stmt *CSSubStmt : CS->children()) {
            if (!CSSubStmt)
              continue;
            if (isa<OMPOrderedDirective>(CSSubStmt)) {
              return false;
            }
          }
        }
      }
    }
  }
  return true;
}
static llvm::MapVector<llvm::Value *, llvm::Value *>
GetAlignedMapping(const OMPSimdDirective &S, CodeGenFunction &CGF) {
  llvm::MapVector<llvm::Value *, llvm::Value *> AlignedVars;
  for (const auto *Clause : S.getClausesOfKind<OMPAlignedClause>()) {
    llvm::APInt ClauseAlignment(64, 0);
    if (const Expr *AlignmentExpr = Clause->getAlignment()) {
      auto *AlignmentCI =
          cast<llvm::ConstantInt>(CGF.EmitScalarExpr(AlignmentExpr));
      ClauseAlignment = AlignmentCI->getValue();
    }
    for (const Expr *E : Clause->varlists()) {
      llvm::APInt Alignment(ClauseAlignment);
      if (Alignment == 0) {
        // OpenMP [2.8.1, Description]
        // If no optional parameter is specified, implementation-defined default
        // alignments for SIMD instructions on the target platforms are assumed.
        Alignment =
            CGF.getContext()
                .toCharUnitsFromBits(CGF.getContext().getOpenMPDefaultSimdAlign(
                    E->getType()->getPointeeType()))
                .getQuantity();
      }
      assert((Alignment == 0 || Alignment.isPowerOf2()) &&
             "alignment is not power of 2");
      llvm::Value *PtrValue = CGF.EmitScalarExpr(E);
      AlignedVars[PtrValue] = CGF.Builder.getInt64(Alignment.getSExtValue());
    }
  }
  return AlignedVars;
}

void CodeGenFunction::EmitOMPSimdDirective(const OMPSimdDirective &S) {
  bool UseOMPIRBuilder =
      CGM.getLangOpts().OpenMPIRBuilder && isSupportedByOpenMPIRBuilder(S);
  if (UseOMPIRBuilder) {
    auto &&CodeGenIRBuilder = [this, &S, UseOMPIRBuilder](CodeGenFunction &CGF,
                                                          PrePostActionTy &) {
      // Use the OpenMPIRBuilder if enabled.
      if (UseOMPIRBuilder) {
        llvm::MapVector<llvm::Value *, llvm::Value *> AlignedVars =
            GetAlignedMapping(S, CGF);
        // Emit the associated statement and get its loop representation.
        const Stmt *Inner = S.getRawStmt();
        llvm::CanonicalLoopInfo *CLI =
            EmitOMPCollapsedCanonicalLoopNest(Inner, 1);

        llvm::OpenMPIRBuilder &OMPBuilder =
            CGM.getOpenMPRuntime().getOMPBuilder();
        // Add SIMD specific metadata
        llvm::ConstantInt *Simdlen = nullptr;
        if (const auto *C = S.getSingleClause<OMPSimdlenClause>()) {
          RValue Len =
              this->EmitAnyExpr(C->getSimdlen(), AggValueSlot::ignored(),
                                /*ignoreResult=*/true);
          auto *Val = cast<llvm::ConstantInt>(Len.getScalarVal());
          Simdlen = Val;
        }
        llvm::ConstantInt *Safelen = nullptr;
        if (const auto *C = S.getSingleClause<OMPSafelenClause>()) {
          RValue Len =
              this->EmitAnyExpr(C->getSafelen(), AggValueSlot::ignored(),
                                /*ignoreResult=*/true);
          auto *Val = cast<llvm::ConstantInt>(Len.getScalarVal());
          Safelen = Val;
        }
        llvm::omp::OrderKind Order = llvm::omp::OrderKind::OMP_ORDER_unknown;
        if (const auto *C = S.getSingleClause<OMPOrderClause>()) {
          if (C->getKind() == OpenMPOrderClauseKind ::OMPC_ORDER_concurrent) {
            Order = llvm::omp::OrderKind::OMP_ORDER_concurrent;
          }
        }
        // Add simd metadata to the collapsed loop. Do not generate
        // another loop for if clause. Support for if clause is done earlier.
        OMPBuilder.applySimd(CLI, AlignedVars,
                             /*IfCond*/ nullptr, Order, Simdlen, Safelen);
        return;
      }
    };
    {
      auto LPCRegion =
          CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
      OMPLexicalScope Scope(*this, S, OMPD_unknown);
      CGM.getOpenMPRuntime().emitInlinedDirective(*this, OMPD_simd,
                                                  CodeGenIRBuilder);
    }
    return;
  }

  ParentLoopDirectiveForScanRegion ScanRegion(*this, S);
  OMPFirstScanLoop = true;
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitOMPSimdRegion(CGF, S, Action);
  };
  {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    OMPLexicalScope Scope(*this, S, OMPD_unknown);
    CGM.getOpenMPRuntime().emitInlinedDirective(*this, OMPD_simd, CodeGen);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

void CodeGenFunction::EmitOMPTileDirective(const OMPTileDirective &S) {
  // Emit the de-sugared statement.
  OMPTransformDirectiveScopeRAII TileScope(*this, &S);
  EmitStmt(S.getTransformedStmt());
}

void CodeGenFunction::EmitOMPUnrollDirective(const OMPUnrollDirective &S) {
  bool UseOMPIRBuilder = CGM.getLangOpts().OpenMPIRBuilder;

  if (UseOMPIRBuilder) {
    auto DL = SourceLocToDebugLoc(S.getBeginLoc());
    const Stmt *Inner = S.getRawStmt();

    // Consume nested loop. Clear the entire remaining loop stack because a
    // fully unrolled loop is non-transformable. For partial unrolling the
    // generated outer loop is pushed back to the stack.
    llvm::CanonicalLoopInfo *CLI = EmitOMPCollapsedCanonicalLoopNest(Inner, 1);
    OMPLoopNestStack.clear();

    llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();

    bool NeedsUnrolledCLI = ExpectedOMPLoopDepth >= 1;
    llvm::CanonicalLoopInfo *UnrolledCLI = nullptr;

    if (S.hasClausesOfKind<OMPFullClause>()) {
      assert(ExpectedOMPLoopDepth == 0);
      OMPBuilder.unrollLoopFull(DL, CLI);
    } else if (auto *PartialClause = S.getSingleClause<OMPPartialClause>()) {
      uint64_t Factor = 0;
      if (Expr *FactorExpr = PartialClause->getFactor()) {
        Factor = FactorExpr->EvaluateKnownConstInt(getContext()).getZExtValue();
        assert(Factor >= 1 && "Only positive factors are valid");
      }
      OMPBuilder.unrollLoopPartial(DL, CLI, Factor,
                                   NeedsUnrolledCLI ? &UnrolledCLI : nullptr);
    } else {
      OMPBuilder.unrollLoopHeuristic(DL, CLI);
    }

    assert((!NeedsUnrolledCLI || UnrolledCLI) &&
           "NeedsUnrolledCLI implies UnrolledCLI to be set");
    if (UnrolledCLI)
      OMPLoopNestStack.push_back(UnrolledCLI);

    return;
  }

  // This function is only called if the unrolled loop is not consumed by any
  // other loop-associated construct. Such a loop-associated construct will have
  // used the transformed AST.

  // Set the unroll metadata for the next emitted loop.
  LoopStack.setUnrollState(LoopAttributes::Enable);

  if (S.hasClausesOfKind<OMPFullClause>()) {
    LoopStack.setUnrollState(LoopAttributes::Full);
  } else if (auto *PartialClause = S.getSingleClause<OMPPartialClause>()) {
    if (Expr *FactorExpr = PartialClause->getFactor()) {
      uint64_t Factor =
          FactorExpr->EvaluateKnownConstInt(getContext()).getZExtValue();
      assert(Factor >= 1 && "Only positive factors are valid");
      LoopStack.setUnrollCount(Factor);
    }
  }

  EmitStmt(S.getAssociatedStmt());
}

void CodeGenFunction::EmitOMPOuterLoop(
    bool DynamicOrOrdered, bool IsMonotonic, const OMPLoopDirective &S,
    CodeGenFunction::OMPPrivateScope &LoopScope,
    const CodeGenFunction::OMPLoopArguments &LoopArgs,
    const CodeGenFunction::CodeGenLoopTy &CodeGenLoop,
    const CodeGenFunction::CodeGenOrderedTy &CodeGenOrdered) {
  CGOpenMPRuntime &RT = CGM.getOpenMPRuntime();

  const Expr *IVExpr = S.getIterationVariable();
  const unsigned IVSize = getContext().getTypeSize(IVExpr->getType());
  const bool IVSigned = IVExpr->getType()->hasSignedIntegerRepresentation();

  JumpDest LoopExit = getJumpDestInCurrentScope("omp.dispatch.end");

  // Start the loop with a block that tests the condition.
  llvm::BasicBlock *CondBlock = createBasicBlock("omp.dispatch.cond");
  EmitBlock(CondBlock);
  const SourceRange R = S.getSourceRange();
  OMPLoopNestStack.clear();
  LoopStack.push(CondBlock, SourceLocToDebugLoc(R.getBegin()),
                 SourceLocToDebugLoc(R.getEnd()));

  llvm::Value *BoolCondVal = nullptr;
  if (!DynamicOrOrdered) {
    // UB = min(UB, GlobalUB) or
    // UB = min(UB, PrevUB) for combined loop sharing constructs (e.g.
    // 'distribute parallel for')
    EmitIgnoredExpr(LoopArgs.EUB);
    // IV = LB
    EmitIgnoredExpr(LoopArgs.Init);
    // IV < UB
    BoolCondVal = EvaluateExprAsBool(LoopArgs.Cond);
  } else {
    BoolCondVal =
        RT.emitForNext(*this, S.getBeginLoc(), IVSize, IVSigned, LoopArgs.IL,
                       LoopArgs.LB, LoopArgs.UB, LoopArgs.ST);
  }

  // If there are any cleanups between here and the loop-exit scope,
  // create a block to stage a loop exit along.
  llvm::BasicBlock *ExitBlock = LoopExit.getBlock();
  if (LoopScope.requiresCleanups())
    ExitBlock = createBasicBlock("omp.dispatch.cleanup");

  llvm::BasicBlock *LoopBody = createBasicBlock("omp.dispatch.body");
  Builder.CreateCondBr(BoolCondVal, LoopBody, ExitBlock);
  if (ExitBlock != LoopExit.getBlock()) {
    EmitBlock(ExitBlock);
    EmitBranchThroughCleanup(LoopExit);
  }
  EmitBlock(LoopBody);

  // Emit "IV = LB" (in case of static schedule, we have already calculated new
  // LB for loop condition and emitted it above).
  if (DynamicOrOrdered)
    EmitIgnoredExpr(LoopArgs.Init);

  // Create a block for the increment.
  JumpDest Continue = getJumpDestInCurrentScope("omp.dispatch.inc");
  BreakContinueStack.push_back(BreakContinue(LoopExit, Continue));

  emitCommonSimdLoop(
      *this, S,
      [&S, IsMonotonic](CodeGenFunction &CGF, PrePostActionTy &) {
        // Generate !llvm.loop.parallel metadata for loads and stores for loops
        // with dynamic/guided scheduling and without ordered clause.
        if (!isOpenMPSimdDirective(S.getDirectiveKind())) {
          CGF.LoopStack.setParallel(!IsMonotonic);
          if (const auto *C = S.getSingleClause<OMPOrderClause>())
            if (C->getKind() == OMPC_ORDER_concurrent)
              CGF.LoopStack.setParallel(/*Enable=*/true);
        } else {
          CGF.EmitOMPSimdInit(S);
        }
      },
      [&S, &LoopArgs, LoopExit, &CodeGenLoop, IVSize, IVSigned, &CodeGenOrdered,
       &LoopScope](CodeGenFunction &CGF, PrePostActionTy &) {
        SourceLocation Loc = S.getBeginLoc();
        // when 'distribute' is not combined with a 'for':
        // while (idx <= UB) { BODY; ++idx; }
        // when 'distribute' is combined with a 'for'
        // (e.g. 'distribute parallel for')
        // while (idx <= UB) { <CodeGen rest of pragma>; idx += ST; }
        CGF.EmitOMPInnerLoop(
            S, LoopScope.requiresCleanups(), LoopArgs.Cond, LoopArgs.IncExpr,
            [&S, LoopExit, &CodeGenLoop](CodeGenFunction &CGF) {
              CodeGenLoop(CGF, S, LoopExit);
            },
            [IVSize, IVSigned, Loc, &CodeGenOrdered](CodeGenFunction &CGF) {
              CodeGenOrdered(CGF, Loc, IVSize, IVSigned);
            });
      });

  EmitBlock(Continue.getBlock());
  BreakContinueStack.pop_back();
  if (!DynamicOrOrdered) {
    // Emit "LB = LB + Stride", "UB = UB + Stride".
    EmitIgnoredExpr(LoopArgs.NextLB);
    EmitIgnoredExpr(LoopArgs.NextUB);
  }

  EmitBranch(CondBlock);
  OMPLoopNestStack.clear();
  LoopStack.pop();
  // Emit the fall-through block.
  EmitBlock(LoopExit.getBlock());

  // Tell the runtime we are done.
  auto &&CodeGen = [DynamicOrOrdered, &S, &LoopArgs](CodeGenFunction &CGF) {
    if (!DynamicOrOrdered)
      CGF.CGM.getOpenMPRuntime().emitForStaticFinish(CGF, S.getEndLoc(),
                                                     LoopArgs.DKind);
  };
  OMPCancelStack.emitExit(*this, S.getDirectiveKind(), CodeGen);
}

void CodeGenFunction::EmitOMPForOuterLoop(
    const OpenMPScheduleTy &ScheduleKind, bool IsMonotonic,
    const OMPLoopDirective &S, OMPPrivateScope &LoopScope, bool Ordered,
    const OMPLoopArguments &LoopArgs,
    const CodeGenDispatchBoundsTy &CGDispatchBounds) {
  CGOpenMPRuntime &RT = CGM.getOpenMPRuntime();

  // Dynamic scheduling of the outer loop (dynamic, guided, auto, runtime).
  const bool DynamicOrOrdered = Ordered || RT.isDynamic(ScheduleKind.Schedule);

  assert((Ordered || !RT.isStaticNonchunked(ScheduleKind.Schedule,
                                            LoopArgs.Chunk != nullptr)) &&
         "static non-chunked schedule does not need outer loop");

  // Emit outer loop.
  //
  // OpenMP [2.7.1, Loop Construct, Description, table 2-1]
  // When schedule(dynamic,chunk_size) is specified, the iterations are
  // distributed to threads in the team in chunks as the threads request them.
  // Each thread executes a chunk of iterations, then requests another chunk,
  // until no chunks remain to be distributed. Each chunk contains chunk_size
  // iterations, except for the last chunk to be distributed, which may have
  // fewer iterations. When no chunk_size is specified, it defaults to 1.
  //
  // When schedule(guided,chunk_size) is specified, the iterations are assigned
  // to threads in the team in chunks as the executing threads request them.
  // Each thread executes a chunk of iterations, then requests another chunk,
  // until no chunks remain to be assigned. For a chunk_size of 1, the size of
  // each chunk is proportional to the number of unassigned iterations divided
  // by the number of threads in the team, decreasing to 1. For a chunk_size
  // with value k (greater than 1), the size of each chunk is determined in the
  // same way, with the restriction that the chunks do not contain fewer than k
  // iterations (except for the last chunk to be assigned, which may have fewer
  // than k iterations).
  //
  // When schedule(auto) is specified, the decision regarding scheduling is
  // delegated to the compiler and/or runtime system. The programmer gives the
  // implementation the freedom to choose any possible mapping of iterations to
  // threads in the team.
  //
  // When schedule(runtime) is specified, the decision regarding scheduling is
  // deferred until run time, and the schedule and chunk size are taken from the
  // run-sched-var ICV. If the ICV is set to auto, the schedule is
  // implementation defined
  //
  // while(__kmpc_dispatch_next(&LB, &UB)) {
  //   idx = LB;
  //   while (idx <= UB) { BODY; ++idx;
  //   __kmpc_dispatch_fini_(4|8)[u](); // For ordered loops only.
  //   } // inner loop
  // }
  //
  // OpenMP [2.7.1, Loop Construct, Description, table 2-1]
  // When schedule(static, chunk_size) is specified, iterations are divided into
  // chunks of size chunk_size, and the chunks are assigned to the threads in
  // the team in a round-robin fashion in the order of the thread number.
  //
  // while(UB = min(UB, GlobalUB), idx = LB, idx < UB) {
  //   while (idx <= UB) { BODY; ++idx; } // inner loop
  //   LB = LB + ST;
  //   UB = UB + ST;
  // }
  //

  const Expr *IVExpr = S.getIterationVariable();
  const unsigned IVSize = getContext().getTypeSize(IVExpr->getType());
  const bool IVSigned = IVExpr->getType()->hasSignedIntegerRepresentation();

  if (DynamicOrOrdered) {
    const std::pair<llvm::Value *, llvm::Value *> DispatchBounds =
        CGDispatchBounds(*this, S, LoopArgs.LB, LoopArgs.UB);
    llvm::Value *LBVal = DispatchBounds.first;
    llvm::Value *UBVal = DispatchBounds.second;
    CGOpenMPRuntime::DispatchRTInput DipatchRTInputValues = {LBVal, UBVal,
                                                             LoopArgs.Chunk};
    RT.emitForDispatchInit(*this, S.getBeginLoc(), ScheduleKind, IVSize,
                           IVSigned, Ordered, DipatchRTInputValues);
  } else {
    CGOpenMPRuntime::StaticRTInput StaticInit(
        IVSize, IVSigned, Ordered, LoopArgs.IL, LoopArgs.LB, LoopArgs.UB,
        LoopArgs.ST, LoopArgs.Chunk);
    RT.emitForStaticInit(*this, S.getBeginLoc(), S.getDirectiveKind(),
                         ScheduleKind, StaticInit);
  }

  auto &&CodeGenOrdered = [Ordered](CodeGenFunction &CGF, SourceLocation Loc,
                                    const unsigned IVSize,
                                    const bool IVSigned) {
    if (Ordered) {
      CGF.CGM.getOpenMPRuntime().emitForOrderedIterationEnd(CGF, Loc, IVSize,
                                                            IVSigned);
    }
  };

  OMPLoopArguments OuterLoopArgs(LoopArgs.LB, LoopArgs.UB, LoopArgs.ST,
                                 LoopArgs.IL, LoopArgs.Chunk, LoopArgs.EUB);
  OuterLoopArgs.IncExpr = S.getInc();
  OuterLoopArgs.Init = S.getInit();
  OuterLoopArgs.Cond = S.getCond();
  OuterLoopArgs.NextLB = S.getNextLowerBound();
  OuterLoopArgs.NextUB = S.getNextUpperBound();
  OuterLoopArgs.DKind = LoopArgs.DKind;
  EmitOMPOuterLoop(DynamicOrOrdered, IsMonotonic, S, LoopScope, OuterLoopArgs,
                   emitOMPLoopBodyWithStopPoint, CodeGenOrdered);
}

static void emitEmptyOrdered(CodeGenFunction &, SourceLocation Loc,
                             const unsigned IVSize, const bool IVSigned) {}

void CodeGenFunction::EmitOMPDistributeOuterLoop(
    OpenMPDistScheduleClauseKind ScheduleKind, const OMPLoopDirective &S,
    OMPPrivateScope &LoopScope, const OMPLoopArguments &LoopArgs,
    const CodeGenLoopTy &CodeGenLoopContent) {

  CGOpenMPRuntime &RT = CGM.getOpenMPRuntime();

  // Emit outer loop.
  // Same behavior as a OMPForOuterLoop, except that schedule cannot be
  // dynamic
  //

  const Expr *IVExpr = S.getIterationVariable();
  const unsigned IVSize = getContext().getTypeSize(IVExpr->getType());
  const bool IVSigned = IVExpr->getType()->hasSignedIntegerRepresentation();

  CGOpenMPRuntime::StaticRTInput StaticInit(
      IVSize, IVSigned, /* Ordered = */ false, LoopArgs.IL, LoopArgs.LB,
      LoopArgs.UB, LoopArgs.ST, LoopArgs.Chunk);
  RT.emitDistributeStaticInit(*this, S.getBeginLoc(), ScheduleKind, StaticInit);

  // for combined 'distribute' and 'for' the increment expression of distribute
  // is stored in DistInc. For 'distribute' alone, it is in Inc.
  Expr *IncExpr;
  if (isOpenMPLoopBoundSharingDirective(S.getDirectiveKind()))
    IncExpr = S.getDistInc();
  else
    IncExpr = S.getInc();

  // this routine is shared by 'omp distribute parallel for' and
  // 'omp distribute': select the right EUB expression depending on the
  // directive
  OMPLoopArguments OuterLoopArgs;
  OuterLoopArgs.LB = LoopArgs.LB;
  OuterLoopArgs.UB = LoopArgs.UB;
  OuterLoopArgs.ST = LoopArgs.ST;
  OuterLoopArgs.IL = LoopArgs.IL;
  OuterLoopArgs.Chunk = LoopArgs.Chunk;
  OuterLoopArgs.EUB = isOpenMPLoopBoundSharingDirective(S.getDirectiveKind())
                          ? S.getCombinedEnsureUpperBound()
                          : S.getEnsureUpperBound();
  OuterLoopArgs.IncExpr = IncExpr;
  OuterLoopArgs.Init = isOpenMPLoopBoundSharingDirective(S.getDirectiveKind())
                           ? S.getCombinedInit()
                           : S.getInit();
  OuterLoopArgs.Cond = isOpenMPLoopBoundSharingDirective(S.getDirectiveKind())
                           ? S.getCombinedCond()
                           : S.getCond();
  OuterLoopArgs.NextLB = isOpenMPLoopBoundSharingDirective(S.getDirectiveKind())
                             ? S.getCombinedNextLowerBound()
                             : S.getNextLowerBound();
  OuterLoopArgs.NextUB = isOpenMPLoopBoundSharingDirective(S.getDirectiveKind())
                             ? S.getCombinedNextUpperBound()
                             : S.getNextUpperBound();
  OuterLoopArgs.DKind = OMPD_distribute;

  EmitOMPOuterLoop(/* DynamicOrOrdered = */ false, /* IsMonotonic = */ false, S,
                   LoopScope, OuterLoopArgs, CodeGenLoopContent,
                   emitEmptyOrdered);
}

static std::pair<LValue, LValue>
emitDistributeParallelForInnerBounds(CodeGenFunction &CGF,
                                     const OMPExecutableDirective &S) {
  const OMPLoopDirective &LS = cast<OMPLoopDirective>(S);
  LValue LB =
      EmitOMPHelperVar(CGF, cast<DeclRefExpr>(LS.getLowerBoundVariable()));
  LValue UB =
      EmitOMPHelperVar(CGF, cast<DeclRefExpr>(LS.getUpperBoundVariable()));

  // When composing 'distribute' with 'for' (e.g. as in 'distribute
  // parallel for') we need to use the 'distribute'
  // chunk lower and upper bounds rather than the whole loop iteration
  // space. These are parameters to the outlined function for 'parallel'
  // and we copy the bounds of the previous schedule into the
  // the current ones.
  LValue PrevLB = CGF.EmitLValue(LS.getPrevLowerBoundVariable());
  LValue PrevUB = CGF.EmitLValue(LS.getPrevUpperBoundVariable());
  llvm::Value *PrevLBVal = CGF.EmitLoadOfScalar(
      PrevLB, LS.getPrevLowerBoundVariable()->getExprLoc());
  PrevLBVal = CGF.EmitScalarConversion(
      PrevLBVal, LS.getPrevLowerBoundVariable()->getType(),
      LS.getIterationVariable()->getType(),
      LS.getPrevLowerBoundVariable()->getExprLoc());
  llvm::Value *PrevUBVal = CGF.EmitLoadOfScalar(
      PrevUB, LS.getPrevUpperBoundVariable()->getExprLoc());
  PrevUBVal = CGF.EmitScalarConversion(
      PrevUBVal, LS.getPrevUpperBoundVariable()->getType(),
      LS.getIterationVariable()->getType(),
      LS.getPrevUpperBoundVariable()->getExprLoc());

  CGF.EmitStoreOfScalar(PrevLBVal, LB);
  CGF.EmitStoreOfScalar(PrevUBVal, UB);

  return {LB, UB};
}

/// if the 'for' loop has a dispatch schedule (e.g. dynamic, guided) then
/// we need to use the LB and UB expressions generated by the worksharing
/// code generation support, whereas in non combined situations we would
/// just emit 0 and the LastIteration expression
/// This function is necessary due to the difference of the LB and UB
/// types for the RT emission routines for 'for_static_init' and
/// 'for_dispatch_init'
static std::pair<llvm::Value *, llvm::Value *>
emitDistributeParallelForDispatchBounds(CodeGenFunction &CGF,
                                        const OMPExecutableDirective &S,
                                        Address LB, Address UB) {
  const OMPLoopDirective &LS = cast<OMPLoopDirective>(S);
  const Expr *IVExpr = LS.getIterationVariable();
  // when implementing a dynamic schedule for a 'for' combined with a
  // 'distribute' (e.g. 'distribute parallel for'), the 'for' loop
  // is not normalized as each team only executes its own assigned
  // distribute chunk
  QualType IteratorTy = IVExpr->getType();
  llvm::Value *LBVal =
      CGF.EmitLoadOfScalar(LB, /*Volatile=*/false, IteratorTy, S.getBeginLoc());
  llvm::Value *UBVal =
      CGF.EmitLoadOfScalar(UB, /*Volatile=*/false, IteratorTy, S.getBeginLoc());
  return {LBVal, UBVal};
}

static void emitDistributeParallelForDistributeInnerBoundParams(
    CodeGenFunction &CGF, const OMPExecutableDirective &S,
    llvm::SmallVectorImpl<llvm::Value *> &CapturedVars) {
  const auto &Dir = cast<OMPLoopDirective>(S);
  LValue LB =
      CGF.EmitLValue(cast<DeclRefExpr>(Dir.getCombinedLowerBoundVariable()));
  llvm::Value *LBCast = CGF.Builder.CreateIntCast(
      CGF.Builder.CreateLoad(LB.getAddress()), CGF.SizeTy, /*isSigned=*/false);
  CapturedVars.push_back(LBCast);
  LValue UB =
      CGF.EmitLValue(cast<DeclRefExpr>(Dir.getCombinedUpperBoundVariable()));

  llvm::Value *UBCast = CGF.Builder.CreateIntCast(
      CGF.Builder.CreateLoad(UB.getAddress()), CGF.SizeTy, /*isSigned=*/false);
  CapturedVars.push_back(UBCast);
}

static void
emitInnerParallelForWhenCombined(CodeGenFunction &CGF,
                                 const OMPLoopDirective &S,
                                 CodeGenFunction::JumpDest LoopExit) {
  auto &&CGInlinedWorksharingLoop = [&S](CodeGenFunction &CGF,
                                         PrePostActionTy &Action) {
    Action.Enter(CGF);
    bool HasCancel = false;
    if (!isOpenMPSimdDirective(S.getDirectiveKind())) {
      if (const auto *D = dyn_cast<OMPTeamsDistributeParallelForDirective>(&S))
        HasCancel = D->hasCancel();
      else if (const auto *D = dyn_cast<OMPDistributeParallelForDirective>(&S))
        HasCancel = D->hasCancel();
      else if (const auto *D =
                   dyn_cast<OMPTargetTeamsDistributeParallelForDirective>(&S))
        HasCancel = D->hasCancel();
    }
    CodeGenFunction::OMPCancelStackRAII CancelRegion(CGF, S.getDirectiveKind(),
                                                     HasCancel);
    CGF.EmitOMPWorksharingLoop(S, S.getPrevEnsureUpperBound(),
                               emitDistributeParallelForInnerBounds,
                               emitDistributeParallelForDispatchBounds);
  };

  emitCommonOMPParallelDirective(
      CGF, S,
      isOpenMPSimdDirective(S.getDirectiveKind()) ? OMPD_for_simd : OMPD_for,
      CGInlinedWorksharingLoop,
      emitDistributeParallelForDistributeInnerBoundParams);
}

void CodeGenFunction::EmitOMPDistributeParallelForDirective(
    const OMPDistributeParallelForDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitInnerParallelForWhenCombined,
                              S.getDistInc());
  };
  OMPLexicalScope Scope(*this, S, OMPD_parallel);
  CGM.getOpenMPRuntime().emitInlinedDirective(*this, OMPD_distribute, CodeGen);
}

void CodeGenFunction::EmitOMPDistributeParallelForSimdDirective(
    const OMPDistributeParallelForSimdDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitInnerParallelForWhenCombined,
                              S.getDistInc());
  };
  OMPLexicalScope Scope(*this, S, OMPD_parallel);
  CGM.getOpenMPRuntime().emitInlinedDirective(*this, OMPD_distribute, CodeGen);
}

void CodeGenFunction::EmitOMPDistributeSimdDirective(
    const OMPDistributeSimdDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitOMPLoopBodyWithStopPoint, S.getInc());
  };
  OMPLexicalScope Scope(*this, S, OMPD_unknown);
  CGM.getOpenMPRuntime().emitInlinedDirective(*this, OMPD_simd, CodeGen);
}

void CodeGenFunction::EmitOMPTargetSimdDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName, const OMPTargetSimdDirective &S) {
  // Emit SPMD target parallel for region as a standalone region.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitOMPSimdRegion(CGF, S, Action);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

void CodeGenFunction::EmitOMPTargetSimdDirective(
    const OMPTargetSimdDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitOMPSimdRegion(CGF, S, Action);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

namespace {
struct ScheduleKindModifiersTy {
  OpenMPScheduleClauseKind Kind;
  OpenMPScheduleClauseModifier M1;
  OpenMPScheduleClauseModifier M2;
  ScheduleKindModifiersTy(OpenMPScheduleClauseKind Kind,
                          OpenMPScheduleClauseModifier M1,
                          OpenMPScheduleClauseModifier M2)
      : Kind(Kind), M1(M1), M2(M2) {}
};
} // namespace

bool CodeGenFunction::EmitOMPWorksharingLoop(
    const OMPLoopDirective &S, Expr *EUB,
    const CodeGenLoopBoundsTy &CodeGenLoopBounds,
    const CodeGenDispatchBoundsTy &CGDispatchBounds) {
  // Emit the loop iteration variable.
  const auto *IVExpr = cast<DeclRefExpr>(S.getIterationVariable());
  const auto *IVDecl = cast<VarDecl>(IVExpr->getDecl());
  EmitVarDecl(*IVDecl);

  // Emit the iterations count variable.
  // If it is not a variable, Sema decided to calculate iterations count on each
  // iteration (e.g., it is foldable into a constant).
  if (const auto *LIExpr = dyn_cast<DeclRefExpr>(S.getLastIteration())) {
    EmitVarDecl(*cast<VarDecl>(LIExpr->getDecl()));
    // Emit calculation of the iterations count.
    EmitIgnoredExpr(S.getCalcLastIteration());
  }

  CGOpenMPRuntime &RT = CGM.getOpenMPRuntime();

  bool HasLastprivateClause;
  // Check pre-condition.
  {
    OMPLoopScope PreInitScope(*this, S);
    // Skip the entire loop if we don't meet the precondition.
    // If the condition constant folds and can be elided, avoid emitting the
    // whole loop.
    bool CondConstant;
    llvm::BasicBlock *ContBlock = nullptr;
    if (ConstantFoldsToSimpleInteger(S.getPreCond(), CondConstant)) {
      if (!CondConstant)
        return false;
    } else {
      llvm::BasicBlock *ThenBlock = createBasicBlock("omp.precond.then");
      ContBlock = createBasicBlock("omp.precond.end");
      emitPreCond(*this, S, S.getPreCond(), ThenBlock, ContBlock,
                  getProfileCount(&S));
      EmitBlock(ThenBlock);
      incrementProfileCounter(&S);
    }

    RunCleanupsScope DoacrossCleanupScope(*this);
    bool Ordered = false;
    if (const auto *OrderedClause = S.getSingleClause<OMPOrderedClause>()) {
      if (OrderedClause->getNumForLoops())
        RT.emitDoacrossInit(*this, S, OrderedClause->getLoopNumIterations());
      else
        Ordered = true;
    }

    llvm::DenseSet<const Expr *> EmittedFinals;
    emitAlignedClause(*this, S);
    bool HasLinears = EmitOMPLinearClauseInit(S);
    // Emit helper vars inits.

    std::pair<LValue, LValue> Bounds = CodeGenLoopBounds(*this, S);
    LValue LB = Bounds.first;
    LValue UB = Bounds.second;
    LValue ST =
        EmitOMPHelperVar(*this, cast<DeclRefExpr>(S.getStrideVariable()));
    LValue IL =
        EmitOMPHelperVar(*this, cast<DeclRefExpr>(S.getIsLastIterVariable()));

    // Emit 'then' code.
    {
      OMPPrivateScope LoopScope(*this);
      if (EmitOMPFirstprivateClause(S, LoopScope) || HasLinears) {
        // Emit implicit barrier to synchronize threads and avoid data races on
        // initialization of firstprivate variables and post-update of
        // lastprivate variables.
        CGM.getOpenMPRuntime().emitBarrierCall(
            *this, S.getBeginLoc(), OMPD_unknown, /*EmitChecks=*/false,
            /*ForceSimpleCall=*/true);
      }
      EmitOMPPrivateClause(S, LoopScope);
      CGOpenMPRuntime::LastprivateConditionalRAII LPCRegion(
          *this, S, EmitLValue(S.getIterationVariable()));
      HasLastprivateClause = EmitOMPLastprivateClauseInit(S, LoopScope);
      EmitOMPReductionClauseInit(S, LoopScope);
      EmitOMPPrivateLoopCounters(S, LoopScope);
      EmitOMPLinearClause(S, LoopScope);
      (void)LoopScope.Privatize();
      if (isOpenMPTargetExecutionDirective(S.getDirectiveKind()))
        CGM.getOpenMPRuntime().adjustTargetSpecificDataForLambdas(*this, S);

      // Detect the loop schedule kind and chunk.
      const Expr *ChunkExpr = nullptr;
      OpenMPScheduleTy ScheduleKind;
      if (const auto *C = S.getSingleClause<OMPScheduleClause>()) {
        ScheduleKind.Schedule = C->getScheduleKind();
        ScheduleKind.M1 = C->getFirstScheduleModifier();
        ScheduleKind.M2 = C->getSecondScheduleModifier();
        ChunkExpr = C->getChunkSize();
      } else {
        // Default behaviour for schedule clause.
        CGM.getOpenMPRuntime().getDefaultScheduleAndChunk(
            *this, S, ScheduleKind.Schedule, ChunkExpr);
      }
      bool HasChunkSizeOne = false;
      llvm::Value *Chunk = nullptr;
      if (ChunkExpr) {
        Chunk = EmitScalarExpr(ChunkExpr);
        Chunk = EmitScalarConversion(Chunk, ChunkExpr->getType(),
                                     S.getIterationVariable()->getType(),
                                     S.getBeginLoc());
        Expr::EvalResult Result;
        if (ChunkExpr->EvaluateAsInt(Result, getContext())) {
          llvm::APSInt EvaluatedChunk = Result.Val.getInt();
          HasChunkSizeOne = (EvaluatedChunk.getLimitedValue() == 1);
        }
      }
      const unsigned IVSize = getContext().getTypeSize(IVExpr->getType());
      const bool IVSigned = IVExpr->getType()->hasSignedIntegerRepresentation();
      // OpenMP 4.5, 2.7.1 Loop Construct, Description.
      // If the static schedule kind is specified or if the ordered clause is
      // specified, and if no monotonic modifier is specified, the effect will
      // be as if the monotonic modifier was specified.
      bool StaticChunkedOne =
          RT.isStaticChunked(ScheduleKind.Schedule,
                             /* Chunked */ Chunk != nullptr) &&
          HasChunkSizeOne &&
          isOpenMPLoopBoundSharingDirective(S.getDirectiveKind());
      bool IsMonotonic =
          Ordered ||
          (ScheduleKind.Schedule == OMPC_SCHEDULE_static &&
           !(ScheduleKind.M1 == OMPC_SCHEDULE_MODIFIER_nonmonotonic ||
             ScheduleKind.M2 == OMPC_SCHEDULE_MODIFIER_nonmonotonic)) ||
          ScheduleKind.M1 == OMPC_SCHEDULE_MODIFIER_monotonic ||
          ScheduleKind.M2 == OMPC_SCHEDULE_MODIFIER_monotonic;
      if ((RT.isStaticNonchunked(ScheduleKind.Schedule,
                                 /* Chunked */ Chunk != nullptr) ||
           StaticChunkedOne) &&
          !Ordered) {
        JumpDest LoopExit =
            getJumpDestInCurrentScope(createBasicBlock("omp.loop.exit"));
        emitCommonSimdLoop(
            *this, S,
            [&S](CodeGenFunction &CGF, PrePostActionTy &) {
              if (isOpenMPSimdDirective(S.getDirectiveKind())) {
                CGF.EmitOMPSimdInit(S);
              } else if (const auto *C = S.getSingleClause<OMPOrderClause>()) {
                if (C->getKind() == OMPC_ORDER_concurrent)
                  CGF.LoopStack.setParallel(/*Enable=*/true);
              }
            },
            [IVSize, IVSigned, Ordered, IL, LB, UB, ST, StaticChunkedOne, Chunk,
             &S, ScheduleKind, LoopExit,
             &LoopScope](CodeGenFunction &CGF, PrePostActionTy &) {
              // OpenMP [2.7.1, Loop Construct, Description, table 2-1]
              // When no chunk_size is specified, the iteration space is divided
              // into chunks that are approximately equal in size, and at most
              // one chunk is distributed to each thread. Note that the size of
              // the chunks is unspecified in this case.
              CGOpenMPRuntime::StaticRTInput StaticInit(
                  IVSize, IVSigned, Ordered, IL.getAddress(), LB.getAddress(),
                  UB.getAddress(), ST.getAddress(),
                  StaticChunkedOne ? Chunk : nullptr);
              CGF.CGM.getOpenMPRuntime().emitForStaticInit(
                  CGF, S.getBeginLoc(), S.getDirectiveKind(), ScheduleKind,
                  StaticInit);
              // UB = min(UB, GlobalUB);
              if (!StaticChunkedOne)
                CGF.EmitIgnoredExpr(S.getEnsureUpperBound());
              // IV = LB;
              CGF.EmitIgnoredExpr(S.getInit());
              // For unchunked static schedule generate:
              //
              // while (idx <= UB) {
              //   BODY;
              //   ++idx;
              // }
              //
              // For static schedule with chunk one:
              //
              // while (IV <= PrevUB) {
              //   BODY;
              //   IV += ST;
              // }
              CGF.EmitOMPInnerLoop(
                  S, LoopScope.requiresCleanups(),
                  StaticChunkedOne ? S.getCombinedParForInDistCond()
                                   : S.getCond(),
                  StaticChunkedOne ? S.getDistInc() : S.getInc(),
                  [&S, LoopExit](CodeGenFunction &CGF) {
                    emitOMPLoopBodyWithStopPoint(CGF, S, LoopExit);
                  },
                  [](CodeGenFunction &) {});
            });
        EmitBlock(LoopExit.getBlock());
        // Tell the runtime we are done.
        auto &&CodeGen = [&S](CodeGenFunction &CGF) {
          CGF.CGM.getOpenMPRuntime().emitForStaticFinish(CGF, S.getEndLoc(),
                                                         OMPD_for);
        };
        OMPCancelStack.emitExit(*this, S.getDirectiveKind(), CodeGen);
      } else {
        // Emit the outer loop, which requests its work chunk [LB..UB] from
        // runtime and runs the inner loop to process it.
        OMPLoopArguments LoopArguments(LB.getAddress(), UB.getAddress(),
                                       ST.getAddress(), IL.getAddress(), Chunk,
                                       EUB);
        LoopArguments.DKind = OMPD_for;
        EmitOMPForOuterLoop(ScheduleKind, IsMonotonic, S, LoopScope, Ordered,
                            LoopArguments, CGDispatchBounds);
      }
      if (isOpenMPSimdDirective(S.getDirectiveKind())) {
        EmitOMPSimdFinal(S, [IL, &S](CodeGenFunction &CGF) {
          return CGF.Builder.CreateIsNotNull(
              CGF.EmitLoadOfScalar(IL, S.getBeginLoc()));
        });
      }
      EmitOMPReductionClauseFinal(
          S, /*ReductionKind=*/isOpenMPSimdDirective(S.getDirectiveKind())
                 ? /*Parallel and Simd*/ OMPD_parallel_for_simd
                 : /*Parallel only*/ OMPD_parallel);
      // Emit post-update of the reduction variables if IsLastIter != 0.
      emitPostUpdateForReductionClause(
          *this, S, [IL, &S](CodeGenFunction &CGF) {
            return CGF.Builder.CreateIsNotNull(
                CGF.EmitLoadOfScalar(IL, S.getBeginLoc()));
          });
      // Emit final copy of the lastprivate variables if IsLastIter != 0.
      if (HasLastprivateClause)
        EmitOMPLastprivateClauseFinal(
            S, isOpenMPSimdDirective(S.getDirectiveKind()),
            Builder.CreateIsNotNull(EmitLoadOfScalar(IL, S.getBeginLoc())));
      LoopScope.restoreMap();
      EmitOMPLinearClauseFinal(S, [IL, &S](CodeGenFunction &CGF) {
        return CGF.Builder.CreateIsNotNull(
            CGF.EmitLoadOfScalar(IL, S.getBeginLoc()));
      });
    }
    DoacrossCleanupScope.ForceCleanup();
    // We're now done with the loop, so jump to the continuation block.
    if (ContBlock) {
      EmitBranch(ContBlock);
      EmitBlock(ContBlock, /*IsFinished=*/true);
    }
  }
  return HasLastprivateClause;
}

/// The following two functions generate expressions for the loop lower
/// and upper bounds in case of static and dynamic (dispatch) schedule
/// of the associated 'for' or 'distribute' loop.
static std::pair<LValue, LValue>
emitForLoopBounds(CodeGenFunction &CGF, const OMPExecutableDirective &S) {
  const auto &LS = cast<OMPLoopDirective>(S);
  LValue LB =
      EmitOMPHelperVar(CGF, cast<DeclRefExpr>(LS.getLowerBoundVariable()));
  LValue UB =
      EmitOMPHelperVar(CGF, cast<DeclRefExpr>(LS.getUpperBoundVariable()));
  return {LB, UB};
}

/// When dealing with dispatch schedules (e.g. dynamic, guided) we do not
/// consider the lower and upper bound expressions generated by the
/// worksharing loop support, but we use 0 and the iteration space size as
/// constants
static std::pair<llvm::Value *, llvm::Value *>
emitDispatchForLoopBounds(CodeGenFunction &CGF, const OMPExecutableDirective &S,
                          Address LB, Address UB) {
  const auto &LS = cast<OMPLoopDirective>(S);
  const Expr *IVExpr = LS.getIterationVariable();
  const unsigned IVSize = CGF.getContext().getTypeSize(IVExpr->getType());
  llvm::Value *LBVal = CGF.Builder.getIntN(IVSize, 0);
  llvm::Value *UBVal = CGF.EmitScalarExpr(LS.getLastIteration());
  return {LBVal, UBVal};
}

/// Emits internal temp array declarations for the directive with inscan
/// reductions.
/// The code is the following:
/// \code
/// size num_iters = <num_iters>;
/// <type> buffer[num_iters];
/// \endcode
static void emitScanBasedDirectiveDecls(
    CodeGenFunction &CGF, const OMPLoopDirective &S,
    llvm::function_ref<llvm::Value *(CodeGenFunction &)> NumIteratorsGen) {
  llvm::Value *OMPScanNumIterations = CGF.Builder.CreateIntCast(
      NumIteratorsGen(CGF), CGF.SizeTy, /*isSigned=*/false);
  SmallVector<const Expr *, 4> Shareds;
  SmallVector<const Expr *, 4> Privates;
  SmallVector<const Expr *, 4> ReductionOps;
  SmallVector<const Expr *, 4> CopyArrayTemps;
  for (const auto *C : S.getClausesOfKind<OMPReductionClause>()) {
    assert(C->getModifier() == OMPC_REDUCTION_inscan &&
           "Only inscan reductions are expected.");
    Shareds.append(C->varlist_begin(), C->varlist_end());
    Privates.append(C->privates().begin(), C->privates().end());
    ReductionOps.append(C->reduction_ops().begin(), C->reduction_ops().end());
    CopyArrayTemps.append(C->copy_array_temps().begin(),
                          C->copy_array_temps().end());
  }
  {
    // Emit buffers for each reduction variables.
    // ReductionCodeGen is required to emit correctly the code for array
    // reductions.
    ReductionCodeGen RedCG(Shareds, Shareds, Privates, ReductionOps);
    unsigned Count = 0;
    auto *ITA = CopyArrayTemps.begin();
    for (const Expr *IRef : Privates) {
      const auto *PrivateVD = cast<VarDecl>(cast<DeclRefExpr>(IRef)->getDecl());
      // Emit variably modified arrays, used for arrays/array sections
      // reductions.
      if (PrivateVD->getType()->isVariablyModifiedType()) {
        RedCG.emitSharedOrigLValue(CGF, Count);
        RedCG.emitAggregateType(CGF, Count);
      }
      CodeGenFunction::OpaqueValueMapping DimMapping(
          CGF,
          cast<OpaqueValueExpr>(
              cast<VariableArrayType>((*ITA)->getType()->getAsArrayTypeUnsafe())
                  ->getSizeExpr()),
          RValue::get(OMPScanNumIterations));
      // Emit temp buffer.
      CGF.EmitVarDecl(*cast<VarDecl>(cast<DeclRefExpr>(*ITA)->getDecl()));
      ++ITA;
      ++Count;
    }
  }
}

/// Copies final inscan reductions values to the original variables.
/// The code is the following:
/// \code
/// <orig_var> = buffer[num_iters-1];
/// \endcode
static void emitScanBasedDirectiveFinals(
    CodeGenFunction &CGF, const OMPLoopDirective &S,
    llvm::function_ref<llvm::Value *(CodeGenFunction &)> NumIteratorsGen) {
  llvm::Value *OMPScanNumIterations = CGF.Builder.CreateIntCast(
      NumIteratorsGen(CGF), CGF.SizeTy, /*isSigned=*/false);
  SmallVector<const Expr *, 4> Shareds;
  SmallVector<const Expr *, 4> LHSs;
  SmallVector<const Expr *, 4> RHSs;
  SmallVector<const Expr *, 4> Privates;
  SmallVector<const Expr *, 4> CopyOps;
  SmallVector<const Expr *, 4> CopyArrayElems;
  for (const auto *C : S.getClausesOfKind<OMPReductionClause>()) {
    assert(C->getModifier() == OMPC_REDUCTION_inscan &&
           "Only inscan reductions are expected.");
    Shareds.append(C->varlist_begin(), C->varlist_end());
    LHSs.append(C->lhs_exprs().begin(), C->lhs_exprs().end());
    RHSs.append(C->rhs_exprs().begin(), C->rhs_exprs().end());
    Privates.append(C->privates().begin(), C->privates().end());
    CopyOps.append(C->copy_ops().begin(), C->copy_ops().end());
    CopyArrayElems.append(C->copy_array_elems().begin(),
                          C->copy_array_elems().end());
  }
  // Create temp var and copy LHS value to this temp value.
  // LHS = TMP[LastIter];
  llvm::Value *OMPLast = CGF.Builder.CreateNSWSub(
      OMPScanNumIterations,
      llvm::ConstantInt::get(CGF.SizeTy, 1, /*isSigned=*/false));
  for (unsigned I = 0, E = CopyArrayElems.size(); I < E; ++I) {
    const Expr *PrivateExpr = Privates[I];
    const Expr *OrigExpr = Shareds[I];
    const Expr *CopyArrayElem = CopyArrayElems[I];
    CodeGenFunction::OpaqueValueMapping IdxMapping(
        CGF,
        cast<OpaqueValueExpr>(
            cast<ArraySubscriptExpr>(CopyArrayElem)->getIdx()),
        RValue::get(OMPLast));
    LValue DestLVal = CGF.EmitLValue(OrigExpr);
    LValue SrcLVal = CGF.EmitLValue(CopyArrayElem);
    CGF.EmitOMPCopy(
        PrivateExpr->getType(), DestLVal.getAddress(), SrcLVal.getAddress(),
        cast<VarDecl>(cast<DeclRefExpr>(LHSs[I])->getDecl()),
        cast<VarDecl>(cast<DeclRefExpr>(RHSs[I])->getDecl()), CopyOps[I]);
  }
}

/// Emits the code for the directive with inscan reductions.
/// The code is the following:
/// \code
/// #pragma omp ...
/// for (i: 0..<num_iters>) {
///   <input phase>;
///   buffer[i] = red;
/// }
/// #pragma omp master // in parallel region
/// for (int k = 0; k != ceil(log2(num_iters)); ++k)
/// for (size cnt = last_iter; cnt >= pow(2, k); --k)
///   buffer[i] op= buffer[i-pow(2,k)];
/// #pragma omp barrier // in parallel region
/// #pragma omp ...
/// for (0..<num_iters>) {
///   red = InclusiveScan ? buffer[i] : buffer[i-1];
///   <scan phase>;
/// }
/// \endcode
static void emitScanBasedDirective(
    CodeGenFunction &CGF, const OMPLoopDirective &S,
    llvm::function_ref<llvm::Value *(CodeGenFunction &)> NumIteratorsGen,
    llvm::function_ref<void(CodeGenFunction &)> FirstGen,
    llvm::function_ref<void(CodeGenFunction &)> SecondGen) {
  llvm::Value *OMPScanNumIterations = CGF.Builder.CreateIntCast(
      NumIteratorsGen(CGF), CGF.SizeTy, /*isSigned=*/false);
  SmallVector<const Expr *, 4> Privates;
  SmallVector<const Expr *, 4> ReductionOps;
  SmallVector<const Expr *, 4> LHSs;
  SmallVector<const Expr *, 4> RHSs;
  SmallVector<const Expr *, 4> CopyArrayElems;
  for (const auto *C : S.getClausesOfKind<OMPReductionClause>()) {
    assert(C->getModifier() == OMPC_REDUCTION_inscan &&
           "Only inscan reductions are expected.");
    Privates.append(C->privates().begin(), C->privates().end());
    ReductionOps.append(C->reduction_ops().begin(), C->reduction_ops().end());
    LHSs.append(C->lhs_exprs().begin(), C->lhs_exprs().end());
    RHSs.append(C->rhs_exprs().begin(), C->rhs_exprs().end());
    CopyArrayElems.append(C->copy_array_elems().begin(),
                          C->copy_array_elems().end());
  }
  CodeGenFunction::ParentLoopDirectiveForScanRegion ScanRegion(CGF, S);
  {
    // Emit loop with input phase:
    // #pragma omp ...
    // for (i: 0..<num_iters>) {
    //   <input phase>;
    //   buffer[i] = red;
    // }
    CGF.OMPFirstScanLoop = true;
    CodeGenFunction::OMPLocalDeclMapRAII Scope(CGF);
    FirstGen(CGF);
  }
  // #pragma omp barrier // in parallel region
  auto &&CodeGen = [&S, OMPScanNumIterations, &LHSs, &RHSs, &CopyArrayElems,
                    &ReductionOps,
                    &Privates](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    // Emit prefix reduction:
    // #pragma omp master // in parallel region
    // for (int k = 0; k <= ceil(log2(n)); ++k)
    llvm::BasicBlock *InputBB = CGF.Builder.GetInsertBlock();
    llvm::BasicBlock *LoopBB = CGF.createBasicBlock("omp.outer.log.scan.body");
    llvm::BasicBlock *ExitBB = CGF.createBasicBlock("omp.outer.log.scan.exit");
    llvm::Function *F =
        CGF.CGM.getIntrinsic(llvm::Intrinsic::log2, CGF.DoubleTy);
    llvm::Value *Arg =
        CGF.Builder.CreateUIToFP(OMPScanNumIterations, CGF.DoubleTy);
    llvm::Value *LogVal = CGF.EmitNounwindRuntimeCall(F, Arg);
    F = CGF.CGM.getIntrinsic(llvm::Intrinsic::ceil, CGF.DoubleTy);
    LogVal = CGF.EmitNounwindRuntimeCall(F, LogVal);
    LogVal = CGF.Builder.CreateFPToUI(LogVal, CGF.IntTy);
    llvm::Value *NMin1 = CGF.Builder.CreateNUWSub(
        OMPScanNumIterations, llvm::ConstantInt::get(CGF.SizeTy, 1));
    auto DL = ApplyDebugLocation::CreateDefaultArtificial(CGF, S.getBeginLoc());
    CGF.EmitBlock(LoopBB);
    auto *Counter = CGF.Builder.CreatePHI(CGF.IntTy, 2);
    // size pow2k = 1;
    auto *Pow2K = CGF.Builder.CreatePHI(CGF.SizeTy, 2);
    Counter->addIncoming(llvm::ConstantInt::get(CGF.IntTy, 0), InputBB);
    Pow2K->addIncoming(llvm::ConstantInt::get(CGF.SizeTy, 1), InputBB);
    // for (size i = n - 1; i >= 2 ^ k; --i)
    //   tmp[i] op= tmp[i-pow2k];
    llvm::BasicBlock *InnerLoopBB =
        CGF.createBasicBlock("omp.inner.log.scan.body");
    llvm::BasicBlock *InnerExitBB =
        CGF.createBasicBlock("omp.inner.log.scan.exit");
    llvm::Value *CmpI = CGF.Builder.CreateICmpUGE(NMin1, Pow2K);
    CGF.Builder.CreateCondBr(CmpI, InnerLoopBB, InnerExitBB);
    CGF.EmitBlock(InnerLoopBB);
    auto *IVal = CGF.Builder.CreatePHI(CGF.SizeTy, 2);
    IVal->addIncoming(NMin1, LoopBB);
    {
      CodeGenFunction::OMPPrivateScope PrivScope(CGF);
      auto *ILHS = LHSs.begin();
      auto *IRHS = RHSs.begin();
      for (const Expr *CopyArrayElem : CopyArrayElems) {
        const auto *LHSVD = cast<VarDecl>(cast<DeclRefExpr>(*ILHS)->getDecl());
        const auto *RHSVD = cast<VarDecl>(cast<DeclRefExpr>(*IRHS)->getDecl());
        Address LHSAddr = Address::invalid();
        {
          CodeGenFunction::OpaqueValueMapping IdxMapping(
              CGF,
              cast<OpaqueValueExpr>(
                  cast<ArraySubscriptExpr>(CopyArrayElem)->getIdx()),
              RValue::get(IVal));
          LHSAddr = CGF.EmitLValue(CopyArrayElem).getAddress();
        }
        PrivScope.addPrivate(LHSVD, LHSAddr);
        Address RHSAddr = Address::invalid();
        {
          llvm::Value *OffsetIVal = CGF.Builder.CreateNUWSub(IVal, Pow2K);
          CodeGenFunction::OpaqueValueMapping IdxMapping(
              CGF,
              cast<OpaqueValueExpr>(
                  cast<ArraySubscriptExpr>(CopyArrayElem)->getIdx()),
              RValue::get(OffsetIVal));
          RHSAddr = CGF.EmitLValue(CopyArrayElem).getAddress();
        }
        PrivScope.addPrivate(RHSVD, RHSAddr);
        ++ILHS;
        ++IRHS;
      }
      PrivScope.Privatize();
      CGF.CGM.getOpenMPRuntime().emitReduction(
          CGF, S.getEndLoc(), Privates, LHSs, RHSs, ReductionOps,
          {/*WithNowait=*/true, /*SimpleReduction=*/true, OMPD_unknown});
    }
    llvm::Value *NextIVal =
        CGF.Builder.CreateNUWSub(IVal, llvm::ConstantInt::get(CGF.SizeTy, 1));
    IVal->addIncoming(NextIVal, CGF.Builder.GetInsertBlock());
    CmpI = CGF.Builder.CreateICmpUGE(NextIVal, Pow2K);
    CGF.Builder.CreateCondBr(CmpI, InnerLoopBB, InnerExitBB);
    CGF.EmitBlock(InnerExitBB);
    llvm::Value *Next =
        CGF.Builder.CreateNUWAdd(Counter, llvm::ConstantInt::get(CGF.IntTy, 1));
    Counter->addIncoming(Next, CGF.Builder.GetInsertBlock());
    // pow2k <<= 1;
    llvm::Value *NextPow2K =
        CGF.Builder.CreateShl(Pow2K, 1, "", /*HasNUW=*/true);
    Pow2K->addIncoming(NextPow2K, CGF.Builder.GetInsertBlock());
    llvm::Value *Cmp = CGF.Builder.CreateICmpNE(Next, LogVal);
    CGF.Builder.CreateCondBr(Cmp, LoopBB, ExitBB);
    auto DL1 = ApplyDebugLocation::CreateDefaultArtificial(CGF, S.getEndLoc());
    CGF.EmitBlock(ExitBB);
  };
  if (isOpenMPParallelDirective(S.getDirectiveKind())) {
    CGF.CGM.getOpenMPRuntime().emitMasterRegion(CGF, CodeGen, S.getBeginLoc());
    CGF.CGM.getOpenMPRuntime().emitBarrierCall(
        CGF, S.getBeginLoc(), OMPD_unknown, /*EmitChecks=*/false,
        /*ForceSimpleCall=*/true);
  } else {
    RegionCodeGenTy RCG(CodeGen);
    RCG(CGF);
  }

  CGF.OMPFirstScanLoop = false;
  SecondGen(CGF);
}

static bool emitWorksharingDirective(CodeGenFunction &CGF,
                                     const OMPLoopDirective &S,
                                     bool HasCancel) {
  bool HasLastprivates;
  if (llvm::any_of(S.getClausesOfKind<OMPReductionClause>(),
                   [](const OMPReductionClause *C) {
                     return C->getModifier() == OMPC_REDUCTION_inscan;
                   })) {
    const auto &&NumIteratorsGen = [&S](CodeGenFunction &CGF) {
      CodeGenFunction::OMPLocalDeclMapRAII Scope(CGF);
      OMPLoopScope LoopScope(CGF, S);
      return CGF.EmitScalarExpr(S.getNumIterations());
    };
    const auto &&FirstGen = [&S, HasCancel](CodeGenFunction &CGF) {
      CodeGenFunction::OMPCancelStackRAII CancelRegion(
          CGF, S.getDirectiveKind(), HasCancel);
      (void)CGF.EmitOMPWorksharingLoop(S, S.getEnsureUpperBound(),
                                       emitForLoopBounds,
                                       emitDispatchForLoopBounds);
      // Emit an implicit barrier at the end.
      CGF.CGM.getOpenMPRuntime().emitBarrierCall(CGF, S.getBeginLoc(),
                                                 OMPD_for);
    };
    const auto &&SecondGen = [&S, HasCancel,
                              &HasLastprivates](CodeGenFunction &CGF) {
      CodeGenFunction::OMPCancelStackRAII CancelRegion(
          CGF, S.getDirectiveKind(), HasCancel);
      HasLastprivates = CGF.EmitOMPWorksharingLoop(S, S.getEnsureUpperBound(),
                                                   emitForLoopBounds,
                                                   emitDispatchForLoopBounds);
    };
    if (!isOpenMPParallelDirective(S.getDirectiveKind()))
      emitScanBasedDirectiveDecls(CGF, S, NumIteratorsGen);
    emitScanBasedDirective(CGF, S, NumIteratorsGen, FirstGen, SecondGen);
    if (!isOpenMPParallelDirective(S.getDirectiveKind()))
      emitScanBasedDirectiveFinals(CGF, S, NumIteratorsGen);
  } else {
    CodeGenFunction::OMPCancelStackRAII CancelRegion(CGF, S.getDirectiveKind(),
                                                     HasCancel);
    HasLastprivates = CGF.EmitOMPWorksharingLoop(S, S.getEnsureUpperBound(),
                                                 emitForLoopBounds,
                                                 emitDispatchForLoopBounds);
  }
  return HasLastprivates;
}

static bool isSupportedByOpenMPIRBuilder(const OMPForDirective &S) {
  if (S.hasCancel())
    return false;
  for (OMPClause *C : S.clauses()) {
    if (isa<OMPNowaitClause>(C))
      continue;

    if (auto *SC = dyn_cast<OMPScheduleClause>(C)) {
      if (SC->getFirstScheduleModifier() != OMPC_SCHEDULE_MODIFIER_unknown)
        return false;
      if (SC->getSecondScheduleModifier() != OMPC_SCHEDULE_MODIFIER_unknown)
        return false;
      switch (SC->getScheduleKind()) {
      case OMPC_SCHEDULE_auto:
      case OMPC_SCHEDULE_dynamic:
      case OMPC_SCHEDULE_runtime:
      case OMPC_SCHEDULE_guided:
      case OMPC_SCHEDULE_static:
        continue;
      case OMPC_SCHEDULE_unknown:
        return false;
      }
    }

    return false;
  }

  return true;
}

static llvm::omp::ScheduleKind
convertClauseKindToSchedKind(OpenMPScheduleClauseKind ScheduleClauseKind) {
  switch (ScheduleClauseKind) {
  case OMPC_SCHEDULE_unknown:
    return llvm::omp::OMP_SCHEDULE_Default;
  case OMPC_SCHEDULE_auto:
    return llvm::omp::OMP_SCHEDULE_Auto;
  case OMPC_SCHEDULE_dynamic:
    return llvm::omp::OMP_SCHEDULE_Dynamic;
  case OMPC_SCHEDULE_guided:
    return llvm::omp::OMP_SCHEDULE_Guided;
  case OMPC_SCHEDULE_runtime:
    return llvm::omp::OMP_SCHEDULE_Runtime;
  case OMPC_SCHEDULE_static:
    return llvm::omp::OMP_SCHEDULE_Static;
  }
  llvm_unreachable("Unhandled schedule kind");
}

void CodeGenFunction::EmitOMPForDirective(const OMPForDirective &S) {
  bool HasLastprivates = false;
  bool UseOMPIRBuilder =
      CGM.getLangOpts().OpenMPIRBuilder && isSupportedByOpenMPIRBuilder(S);
  auto &&CodeGen = [this, &S, &HasLastprivates,
                    UseOMPIRBuilder](CodeGenFunction &CGF, PrePostActionTy &) {
    // Use the OpenMPIRBuilder if enabled.
    if (UseOMPIRBuilder) {
      bool NeedsBarrier = !S.getSingleClause<OMPNowaitClause>();

      llvm::omp::ScheduleKind SchedKind = llvm::omp::OMP_SCHEDULE_Default;
      llvm::Value *ChunkSize = nullptr;
      if (auto *SchedClause = S.getSingleClause<OMPScheduleClause>()) {
        SchedKind =
            convertClauseKindToSchedKind(SchedClause->getScheduleKind());
        if (const Expr *ChunkSizeExpr = SchedClause->getChunkSize())
          ChunkSize = EmitScalarExpr(ChunkSizeExpr);
      }

      // Emit the associated statement and get its loop representation.
      const Stmt *Inner = S.getRawStmt();
      llvm::CanonicalLoopInfo *CLI =
          EmitOMPCollapsedCanonicalLoopNest(Inner, 1);

      llvm::OpenMPIRBuilder &OMPBuilder =
          CGM.getOpenMPRuntime().getOMPBuilder();
      llvm::OpenMPIRBuilder::InsertPointTy AllocaIP(
          AllocaInsertPt->getParent(), AllocaInsertPt->getIterator());
      OMPBuilder.applyWorkshareLoop(
          Builder.getCurrentDebugLocation(), CLI, AllocaIP, NeedsBarrier,
          SchedKind, ChunkSize, /*HasSimdModifier=*/false,
          /*HasMonotonicModifier=*/false, /*HasNonmonotonicModifier=*/false,
          /*HasOrderedClause=*/false);
      return;
    }

    HasLastprivates = emitWorksharingDirective(CGF, S, S.hasCancel());
  };
  {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    OMPLexicalScope Scope(*this, S, OMPD_unknown);
    CGM.getOpenMPRuntime().emitInlinedDirective(*this, OMPD_for, CodeGen,
                                                S.hasCancel());
  }

  if (!UseOMPIRBuilder) {
    // Emit an implicit barrier at the end.
    if (!S.getSingleClause<OMPNowaitClause>() || HasLastprivates)
      CGM.getOpenMPRuntime().emitBarrierCall(*this, S.getBeginLoc(), OMPD_for);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

void CodeGenFunction::EmitOMPForSimdDirective(const OMPForSimdDirective &S) {
  bool HasLastprivates = false;
  auto &&CodeGen = [&S, &HasLastprivates](CodeGenFunction &CGF,
                                          PrePostActionTy &) {
    HasLastprivates = emitWorksharingDirective(CGF, S, /*HasCancel=*/false);
  };
  {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    OMPLexicalScope Scope(*this, S, OMPD_unknown);
    CGM.getOpenMPRuntime().emitInlinedDirective(*this, OMPD_simd, CodeGen);
  }

  // Emit an implicit barrier at the end.
  if (!S.getSingleClause<OMPNowaitClause>() || HasLastprivates)
    CGM.getOpenMPRuntime().emitBarrierCall(*this, S.getBeginLoc(), OMPD_for);
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

static LValue createSectionLVal(CodeGenFunction &CGF, QualType Ty,
                                const Twine &Name,
                                llvm::Value *Init = nullptr) {
  LValue LVal = CGF.MakeAddrLValue(CGF.CreateMemTemp(Ty, Name), Ty);
  if (Init)
    CGF.EmitStoreThroughLValue(RValue::get(Init), LVal, /*isInit*/ true);
  return LVal;
}

void CodeGenFunction::EmitSections(const OMPExecutableDirective &S) {
  const Stmt *CapturedStmt = S.getInnermostCapturedStmt()->getCapturedStmt();
  const auto *CS = dyn_cast<CompoundStmt>(CapturedStmt);
  bool HasLastprivates = false;
  auto &&CodeGen = [&S, CapturedStmt, CS,
                    &HasLastprivates](CodeGenFunction &CGF, PrePostActionTy &) {
    const ASTContext &C = CGF.getContext();
    QualType KmpInt32Ty =
        C.getIntTypeForBitwidth(/*DestWidth=*/32, /*Signed=*/1);
    // Emit helper vars inits.
    LValue LB = createSectionLVal(CGF, KmpInt32Ty, ".omp.sections.lb.",
                                  CGF.Builder.getInt32(0));
    llvm::ConstantInt *GlobalUBVal = CS != nullptr
                                         ? CGF.Builder.getInt32(CS->size() - 1)
                                         : CGF.Builder.getInt32(0);
    LValue UB =
        createSectionLVal(CGF, KmpInt32Ty, ".omp.sections.ub.", GlobalUBVal);
    LValue ST = createSectionLVal(CGF, KmpInt32Ty, ".omp.sections.st.",
                                  CGF.Builder.getInt32(1));
    LValue IL = createSectionLVal(CGF, KmpInt32Ty, ".omp.sections.il.",
                                  CGF.Builder.getInt32(0));
    // Loop counter.
    LValue IV = createSectionLVal(CGF, KmpInt32Ty, ".omp.sections.iv.");
    OpaqueValueExpr IVRefExpr(S.getBeginLoc(), KmpInt32Ty, VK_LValue);
    CodeGenFunction::OpaqueValueMapping OpaqueIV(CGF, &IVRefExpr, IV);
    OpaqueValueExpr UBRefExpr(S.getBeginLoc(), KmpInt32Ty, VK_LValue);
    CodeGenFunction::OpaqueValueMapping OpaqueUB(CGF, &UBRefExpr, UB);
    // Generate condition for loop.
    BinaryOperator *Cond = BinaryOperator::Create(
        C, &IVRefExpr, &UBRefExpr, BO_LE, C.BoolTy, VK_PRValue, OK_Ordinary,
        S.getBeginLoc(), FPOptionsOverride());
    // Increment for loop counter.
    UnaryOperator *Inc = UnaryOperator::Create(
        C, &IVRefExpr, UO_PreInc, KmpInt32Ty, VK_PRValue, OK_Ordinary,
        S.getBeginLoc(), true, FPOptionsOverride());
    auto &&BodyGen = [CapturedStmt, CS, &S, &IV](CodeGenFunction &CGF) {
      // Iterate through all sections and emit a switch construct:
      // switch (IV) {
      //   case 0:
      //     <SectionStmt[0]>;
      //     break;
      // ...
      //   case <NumSection> - 1:
      //     <SectionStmt[<NumSection> - 1]>;
      //     break;
      // }
      // .omp.sections.exit:
      llvm::BasicBlock *ExitBB = CGF.createBasicBlock(".omp.sections.exit");
      llvm::SwitchInst *SwitchStmt =
          CGF.Builder.CreateSwitch(CGF.EmitLoadOfScalar(IV, S.getBeginLoc()),
                                   ExitBB, CS == nullptr ? 1 : CS->size());
      if (CS) {
        unsigned CaseNumber = 0;
        for (const Stmt *SubStmt : CS->children()) {
          auto CaseBB = CGF.createBasicBlock(".omp.sections.case");
          CGF.EmitBlock(CaseBB);
          SwitchStmt->addCase(CGF.Builder.getInt32(CaseNumber), CaseBB);
          CGF.EmitStmt(SubStmt);
          CGF.EmitBranch(ExitBB);
          ++CaseNumber;
        }
      } else {
        llvm::BasicBlock *CaseBB = CGF.createBasicBlock(".omp.sections.case");
        CGF.EmitBlock(CaseBB);
        SwitchStmt->addCase(CGF.Builder.getInt32(0), CaseBB);
        CGF.EmitStmt(CapturedStmt);
        CGF.EmitBranch(ExitBB);
      }
      CGF.EmitBlock(ExitBB, /*IsFinished=*/true);
    };

    CodeGenFunction::OMPPrivateScope LoopScope(CGF);
    if (CGF.EmitOMPFirstprivateClause(S, LoopScope)) {
      // Emit implicit barrier to synchronize threads and avoid data races on
      // initialization of firstprivate variables and post-update of lastprivate
      // variables.
      CGF.CGM.getOpenMPRuntime().emitBarrierCall(
          CGF, S.getBeginLoc(), OMPD_unknown, /*EmitChecks=*/false,
          /*ForceSimpleCall=*/true);
    }
    CGF.EmitOMPPrivateClause(S, LoopScope);
    CGOpenMPRuntime::LastprivateConditionalRAII LPCRegion(CGF, S, IV);
    HasLastprivates = CGF.EmitOMPLastprivateClauseInit(S, LoopScope);
    CGF.EmitOMPReductionClauseInit(S, LoopScope);
    (void)LoopScope.Privatize();
    if (isOpenMPTargetExecutionDirective(S.getDirectiveKind()))
      CGF.CGM.getOpenMPRuntime().adjustTargetSpecificDataForLambdas(CGF, S);

    // Emit static non-chunked loop.
    OpenMPScheduleTy ScheduleKind;
    ScheduleKind.Schedule = OMPC_SCHEDULE_static;
    CGOpenMPRuntime::StaticRTInput StaticInit(
        /*IVSize=*/32, /*IVSigned=*/true, /*Ordered=*/false, IL.getAddress(),
        LB.getAddress(), UB.getAddress(), ST.getAddress());
    CGF.CGM.getOpenMPRuntime().emitForStaticInit(
        CGF, S.getBeginLoc(), S.getDirectiveKind(), ScheduleKind, StaticInit);
    // UB = min(UB, GlobalUB);
    llvm::Value *UBVal = CGF.EmitLoadOfScalar(UB, S.getBeginLoc());
    llvm::Value *MinUBGlobalUB = CGF.Builder.CreateSelect(
        CGF.Builder.CreateICmpSLT(UBVal, GlobalUBVal), UBVal, GlobalUBVal);
    CGF.EmitStoreOfScalar(MinUBGlobalUB, UB);
    // IV = LB;
    CGF.EmitStoreOfScalar(CGF.EmitLoadOfScalar(LB, S.getBeginLoc()), IV);
    // while (idx <= UB) { BODY; ++idx; }
    CGF.EmitOMPInnerLoop(S, /*RequiresCleanup=*/false, Cond, Inc, BodyGen,
                         [](CodeGenFunction &) {});
    // Tell the runtime we are done.
    auto &&CodeGen = [&S](CodeGenFunction &CGF) {
      CGF.CGM.getOpenMPRuntime().emitForStaticFinish(CGF, S.getEndLoc(),
                                                     OMPD_sections);
    };
    CGF.OMPCancelStack.emitExit(CGF, S.getDirectiveKind(), CodeGen);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_parallel);
    // Emit post-update of the reduction variables if IsLastIter != 0.
    emitPostUpdateForReductionClause(CGF, S, [IL, &S](CodeGenFunction &CGF) {
      return CGF.Builder.CreateIsNotNull(
          CGF.EmitLoadOfScalar(IL, S.getBeginLoc()));
    });

    // Emit final copy of the lastprivate variables if IsLastIter != 0.
    if (HasLastprivates)
      CGF.EmitOMPLastprivateClauseFinal(
          S, /*NoFinals=*/false,
          CGF.Builder.CreateIsNotNull(
              CGF.EmitLoadOfScalar(IL, S.getBeginLoc())));
  };

  bool HasCancel = false;
  if (auto *OSD = dyn_cast<OMPSectionsDirective>(&S))
    HasCancel = OSD->hasCancel();
  else if (auto *OPSD = dyn_cast<OMPParallelSectionsDirective>(&S))
    HasCancel = OPSD->hasCancel();
  OMPCancelStackRAII CancelRegion(*this, S.getDirectiveKind(), HasCancel);
  CGM.getOpenMPRuntime().emitInlinedDirective(*this, OMPD_sections, CodeGen,
                                              HasCancel);
  // Emit barrier for lastprivates only if 'sections' directive has 'nowait'
  // clause. Otherwise the barrier will be generated by the codegen for the
  // directive.
  if (HasLastprivates && S.getSingleClause<OMPNowaitClause>()) {
    // Emit implicit barrier to synchronize threads and avoid data races on
    // initialization of firstprivate variables.
    CGM.getOpenMPRuntime().emitBarrierCall(*this, S.getBeginLoc(),
                                           OMPD_unknown);
  }
}

void CodeGenFunction::EmitOMPSectionsDirective(const OMPSectionsDirective &S) {
  if (CGM.getLangOpts().OpenMPIRBuilder) {
    llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
    using InsertPointTy = llvm::OpenMPIRBuilder::InsertPointTy;
    using BodyGenCallbackTy = llvm::OpenMPIRBuilder::StorableBodyGenCallbackTy;

    auto FiniCB = [this](InsertPointTy IP) {
      OMPBuilderCBHelpers::FinalizeOMPRegion(*this, IP);
    };

    const CapturedStmt *ICS = S.getInnermostCapturedStmt();
    const Stmt *CapturedStmt = S.getInnermostCapturedStmt()->getCapturedStmt();
    const auto *CS = dyn_cast<CompoundStmt>(CapturedStmt);
    llvm::SmallVector<BodyGenCallbackTy, 4> SectionCBVector;
    if (CS) {
      for (const Stmt *SubStmt : CS->children()) {
        auto SectionCB = [this, SubStmt](InsertPointTy AllocaIP,
                                         InsertPointTy CodeGenIP) {
          OMPBuilderCBHelpers::EmitOMPInlinedRegionBody(
              *this, SubStmt, AllocaIP, CodeGenIP, "section");
        };
        SectionCBVector.push_back(SectionCB);
      }
    } else {
      auto SectionCB = [this, CapturedStmt](InsertPointTy AllocaIP,
                                            InsertPointTy CodeGenIP) {
        OMPBuilderCBHelpers::EmitOMPInlinedRegionBody(
            *this, CapturedStmt, AllocaIP, CodeGenIP, "section");
      };
      SectionCBVector.push_back(SectionCB);
    }

    // Privatization callback that performs appropriate action for
    // shared/private/firstprivate/lastprivate/copyin/... variables.
    //
    // TODO: This defaults to shared right now.
    auto PrivCB = [](InsertPointTy AllocaIP, InsertPointTy CodeGenIP,
                     llvm::Value &, llvm::Value &Val, llvm::Value *&ReplVal) {
      // The next line is appropriate only for variables (Val) with the
      // data-sharing attribute "shared".
      ReplVal = &Val;

      return CodeGenIP;
    };

    CGCapturedStmtInfo CGSI(*ICS, CR_OpenMP);
    CodeGenFunction::CGCapturedStmtRAII CapInfoRAII(*this, &CGSI);
    llvm::OpenMPIRBuilder::InsertPointTy AllocaIP(
        AllocaInsertPt->getParent(), AllocaInsertPt->getIterator());
    Builder.restoreIP(OMPBuilder.createSections(
        Builder, AllocaIP, SectionCBVector, PrivCB, FiniCB, S.hasCancel(),
        S.getSingleClause<OMPNowaitClause>()));
    return;
  }
  {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    OMPLexicalScope Scope(*this, S, OMPD_unknown);
    EmitSections(S);
  }
  // Emit an implicit barrier at the end.
  if (!S.getSingleClause<OMPNowaitClause>()) {
    CGM.getOpenMPRuntime().emitBarrierCall(*this, S.getBeginLoc(),
                                           OMPD_sections);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

void CodeGenFunction::EmitOMPSectionDirective(const OMPSectionDirective &S) {
  if (CGM.getLangOpts().OpenMPIRBuilder) {
    llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
    using InsertPointTy = llvm::OpenMPIRBuilder::InsertPointTy;

    const Stmt *SectionRegionBodyStmt = S.getAssociatedStmt();
    auto FiniCB = [this](InsertPointTy IP) {
      OMPBuilderCBHelpers::FinalizeOMPRegion(*this, IP);
    };

    auto BodyGenCB = [SectionRegionBodyStmt, this](InsertPointTy AllocaIP,
                                                   InsertPointTy CodeGenIP) {
      OMPBuilderCBHelpers::EmitOMPInlinedRegionBody(
          *this, SectionRegionBodyStmt, AllocaIP, CodeGenIP, "section");
    };

    LexicalScope Scope(*this, S.getSourceRange());
    EmitStopPoint(&S);
    Builder.restoreIP(OMPBuilder.createSection(Builder, BodyGenCB, FiniCB));

    return;
  }
  LexicalScope Scope(*this, S.getSourceRange());
  EmitStopPoint(&S);
  EmitStmt(S.getAssociatedStmt());
}

void CodeGenFunction::EmitOMPSingleDirective(const OMPSingleDirective &S) {
  llvm::SmallVector<const Expr *, 8> CopyprivateVars;
  llvm::SmallVector<const Expr *, 8> DestExprs;
  llvm::SmallVector<const Expr *, 8> SrcExprs;
  llvm::SmallVector<const Expr *, 8> AssignmentOps;
  // Check if there are any 'copyprivate' clauses associated with this
  // 'single' construct.
  // Build a list of copyprivate variables along with helper expressions
  // (<source>, <destination>, <destination>=<source> expressions)
  for (const auto *C : S.getClausesOfKind<OMPCopyprivateClause>()) {
    CopyprivateVars.append(C->varlists().begin(), C->varlists().end());
    DestExprs.append(C->destination_exprs().begin(),
                     C->destination_exprs().end());
    SrcExprs.append(C->source_exprs().begin(), C->source_exprs().end());
    AssignmentOps.append(C->assignment_ops().begin(),
                         C->assignment_ops().end());
  }
  // Emit code for 'single' region along with 'copyprivate' clauses
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    OMPPrivateScope SingleScope(CGF);
    (void)CGF.EmitOMPFirstprivateClause(S, SingleScope);
    CGF.EmitOMPPrivateClause(S, SingleScope);
    (void)SingleScope.Privatize();
    CGF.EmitStmt(S.getInnermostCapturedStmt()->getCapturedStmt());
  };
  {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    OMPLexicalScope Scope(*this, S, OMPD_unknown);
    CGM.getOpenMPRuntime().emitSingleRegion(*this, CodeGen, S.getBeginLoc(),
                                            CopyprivateVars, DestExprs,
                                            SrcExprs, AssignmentOps);
  }
  // Emit an implicit barrier at the end (to avoid data race on firstprivate
  // init or if no 'nowait' clause was specified and no 'copyprivate' clause).
  if (!S.getSingleClause<OMPNowaitClause>() && CopyprivateVars.empty()) {
    CGM.getOpenMPRuntime().emitBarrierCall(
        *this, S.getBeginLoc(),
        S.getSingleClause<OMPNowaitClause>() ? OMPD_unknown : OMPD_single);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

static void emitMaster(CodeGenFunction &CGF, const OMPExecutableDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    CGF.EmitStmt(S.getRawStmt());
  };
  CGF.CGM.getOpenMPRuntime().emitMasterRegion(CGF, CodeGen, S.getBeginLoc());
}

void CodeGenFunction::EmitOMPMasterDirective(const OMPMasterDirective &S) {
  if (CGM.getLangOpts().OpenMPIRBuilder) {
    llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
    using InsertPointTy = llvm::OpenMPIRBuilder::InsertPointTy;

    const Stmt *MasterRegionBodyStmt = S.getAssociatedStmt();

    auto FiniCB = [this](InsertPointTy IP) {
      OMPBuilderCBHelpers::FinalizeOMPRegion(*this, IP);
    };

    auto BodyGenCB = [MasterRegionBodyStmt, this](InsertPointTy AllocaIP,
                                                  InsertPointTy CodeGenIP) {
      OMPBuilderCBHelpers::EmitOMPInlinedRegionBody(
          *this, MasterRegionBodyStmt, AllocaIP, CodeGenIP, "master");
    };

    LexicalScope Scope(*this, S.getSourceRange());
    EmitStopPoint(&S);
    Builder.restoreIP(OMPBuilder.createMaster(Builder, BodyGenCB, FiniCB));

    return;
  }
  LexicalScope Scope(*this, S.getSourceRange());
  EmitStopPoint(&S);
  emitMaster(*this, S);
}

static void emitMasked(CodeGenFunction &CGF, const OMPExecutableDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    CGF.EmitStmt(S.getRawStmt());
  };
  Expr *Filter = nullptr;
  if (const auto *FilterClause = S.getSingleClause<OMPFilterClause>())
    Filter = FilterClause->getThreadID();
  CGF.CGM.getOpenMPRuntime().emitMaskedRegion(CGF, CodeGen, S.getBeginLoc(),
                                              Filter);
}

void CodeGenFunction::EmitOMPMaskedDirective(const OMPMaskedDirective &S) {
  if (CGM.getLangOpts().OpenMPIRBuilder) {
    llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
    using InsertPointTy = llvm::OpenMPIRBuilder::InsertPointTy;

    const Stmt *MaskedRegionBodyStmt = S.getAssociatedStmt();
    const Expr *Filter = nullptr;
    if (const auto *FilterClause = S.getSingleClause<OMPFilterClause>())
      Filter = FilterClause->getThreadID();
    llvm::Value *FilterVal = Filter
                                 ? EmitScalarExpr(Filter, CGM.Int32Ty)
                                 : llvm::ConstantInt::get(CGM.Int32Ty, /*V=*/0);

    auto FiniCB = [this](InsertPointTy IP) {
      OMPBuilderCBHelpers::FinalizeOMPRegion(*this, IP);
    };

    auto BodyGenCB = [MaskedRegionBodyStmt, this](InsertPointTy AllocaIP,
                                                  InsertPointTy CodeGenIP) {
      OMPBuilderCBHelpers::EmitOMPInlinedRegionBody(
          *this, MaskedRegionBodyStmt, AllocaIP, CodeGenIP, "masked");
    };

    LexicalScope Scope(*this, S.getSourceRange());
    EmitStopPoint(&S);
    Builder.restoreIP(
        OMPBuilder.createMasked(Builder, BodyGenCB, FiniCB, FilterVal));

    return;
  }
  LexicalScope Scope(*this, S.getSourceRange());
  EmitStopPoint(&S);
  emitMasked(*this, S);
}

void CodeGenFunction::EmitOMPCriticalDirective(const OMPCriticalDirective &S) {
  if (CGM.getLangOpts().OpenMPIRBuilder) {
    llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
    using InsertPointTy = llvm::OpenMPIRBuilder::InsertPointTy;

    const Stmt *CriticalRegionBodyStmt = S.getAssociatedStmt();
    const Expr *Hint = nullptr;
    if (const auto *HintClause = S.getSingleClause<OMPHintClause>())
      Hint = HintClause->getHint();

    // TODO: This is slightly different from what's currently being done in
    // clang. Fix the Int32Ty to IntPtrTy (pointer width size) when everything
    // about typing is final.
    llvm::Value *HintInst = nullptr;
    if (Hint)
      HintInst =
          Builder.CreateIntCast(EmitScalarExpr(Hint), CGM.Int32Ty, false);

    auto FiniCB = [this](InsertPointTy IP) {
      OMPBuilderCBHelpers::FinalizeOMPRegion(*this, IP);
    };

    auto BodyGenCB = [CriticalRegionBodyStmt, this](InsertPointTy AllocaIP,
                                                    InsertPointTy CodeGenIP) {
      OMPBuilderCBHelpers::EmitOMPInlinedRegionBody(
          *this, CriticalRegionBodyStmt, AllocaIP, CodeGenIP, "critical");
    };

    LexicalScope Scope(*this, S.getSourceRange());
    EmitStopPoint(&S);
    Builder.restoreIP(OMPBuilder.createCritical(
        Builder, BodyGenCB, FiniCB, S.getDirectiveName().getAsString(),
        HintInst));

    return;
  }

  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    CGF.EmitStmt(S.getAssociatedStmt());
  };
  const Expr *Hint = nullptr;
  if (const auto *HintClause = S.getSingleClause<OMPHintClause>())
    Hint = HintClause->getHint();
  LexicalScope Scope(*this, S.getSourceRange());
  EmitStopPoint(&S);
  CGM.getOpenMPRuntime().emitCriticalRegion(*this,
                                            S.getDirectiveName().getAsString(),
                                            CodeGen, S.getBeginLoc(), Hint);
}

//juseong_checkpoint
void CodeGenFunction::EmitOMPParallelForDirective(
    const OMPParallelForDirective &S) {
  // Emit directive as a combined directive that consists of two implicit
  // directives: 'parallel' with 'for' directive.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    emitOMPCopyinClause(CGF, S);
    (void)emitWorksharingDirective(CGF, S, S.hasCancel());
  };
  {
    const auto &&NumIteratorsGen = [&S](CodeGenFunction &CGF) {
      CodeGenFunction::OMPLocalDeclMapRAII Scope(CGF);
      CGCapturedStmtInfo CGSI(CR_OpenMP);
      CodeGenFunction::CGCapturedStmtRAII CapInfoRAII(CGF, &CGSI);
      OMPLoopScope LoopScope(CGF, S);
      return CGF.EmitScalarExpr(S.getNumIterations());
    };
    bool IsInscan = llvm::any_of(S.getClausesOfKind<OMPReductionClause>(),
                     [](const OMPReductionClause *C) {
                       return C->getModifier() == OMPC_REDUCTION_inscan;
                     });
    if (IsInscan)
      emitScanBasedDirectiveDecls(*this, S, NumIteratorsGen);
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    emitCommonOMPParallelDirective(*this, S, OMPD_for, CodeGen,
                                   emitEmptyBoundParameters);
    if (IsInscan)
      emitScanBasedDirectiveFinals(*this, S, NumIteratorsGen);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

//Juseong
void CodeGenFunction::EmitOMPAutotuneDirective(
    const OMPAutotuneDirective &S) {
  // Emit directive as a combined directive that consists of two implicit
  // directives: 'parallel' with 'for' directive.
  llvm::errs() << "Entering EmitOMPAutotuneDirective\n";
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    emitOMPCopyinClause(CGF, S);
    (void)emitWorksharingDirective(CGF, S, S.hasCancel());
  };
  {
    const auto &&NumIteratorsGen = [&S](CodeGenFunction &CGF) {
      CodeGenFunction::OMPLocalDeclMapRAII Scope(CGF);
      CGCapturedStmtInfo CGSI(CR_OpenMP);
      CodeGenFunction::CGCapturedStmtRAII CapInfoRAII(CGF, &CGSI);
      OMPLoopScope LoopScope(CGF, S);
      return CGF.EmitScalarExpr(S.getNumIterations());
    };
    bool IsInscan = llvm::any_of(S.getClausesOfKind<OMPReductionClause>(),
                     [](const OMPReductionClause *C) {
                       return C->getModifier() == OMPC_REDUCTION_inscan;
                     });
    if (IsInscan)
      emitScanBasedDirectiveDecls(*this, S, NumIteratorsGen);
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    llvm::errs() << "Entering emitCommonOMPParallelDirective\n";
    emitAutotuneDirective(*this, S, OMPD_for, CodeGen,
                                   emitEmptyBoundParameters);
    if (IsInscan)
      emitScanBasedDirectiveFinals(*this, S, NumIteratorsGen);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}


void CodeGenFunction::EmitOMPAutotuneForDirective(
    const OMPAutotuneForDirective &S) {
  // Emit directive as a combined directive that consists of two implicit
  // directives: 'parallel' with 'for' directive.
  llvm::errs() << "Entering EmitOMPAutotuneForDirective\n";
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    emitOMPCopyinClause(CGF, S);
    (void)emitWorksharingDirective(CGF, S, S.hasCancel());
  };
  {
    const auto &&NumIteratorsGen = [&S](CodeGenFunction &CGF) {
      CodeGenFunction::OMPLocalDeclMapRAII Scope(CGF);
      CGCapturedStmtInfo CGSI(CR_OpenMP);
      CodeGenFunction::CGCapturedStmtRAII CapInfoRAII(CGF, &CGSI);
      OMPLoopScope LoopScope(CGF, S);
      return CGF.EmitScalarExpr(S.getNumIterations());
    };
    bool IsInscan = llvm::any_of(S.getClausesOfKind<OMPReductionClause>(),
                     [](const OMPReductionClause *C) {
                       return C->getModifier() == OMPC_REDUCTION_inscan;
                     });
    if (IsInscan)
      emitScanBasedDirectiveDecls(*this, S, NumIteratorsGen);
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    llvm::errs() << "Entering emitCommonOMPParallelDirective_\n";
    emitAutotuneDirective(*this, S, OMPD_for, CodeGen,
                                   emitEmptyBoundParameters);
    if (IsInscan)
      emitScanBasedDirectiveFinals(*this, S, NumIteratorsGen);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

void CodeGenFunction::EmitOMPParallelForSimdDirective(
    const OMPParallelForSimdDirective &S) {
  // Emit directive as a combined directive that consists of two implicit
  // directives: 'parallel' with 'for' directive.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    emitOMPCopyinClause(CGF, S);
    (void)emitWorksharingDirective(CGF, S, /*HasCancel=*/false);
  };
  {
    const auto &&NumIteratorsGen = [&S](CodeGenFunction &CGF) {
      CodeGenFunction::OMPLocalDeclMapRAII Scope(CGF);
      CGCapturedStmtInfo CGSI(CR_OpenMP);
      CodeGenFunction::CGCapturedStmtRAII CapInfoRAII(CGF, &CGSI);
      OMPLoopScope LoopScope(CGF, S);
      return CGF.EmitScalarExpr(S.getNumIterations());
    };
    bool IsInscan = llvm::any_of(S.getClausesOfKind<OMPReductionClause>(),
                     [](const OMPReductionClause *C) {
                       return C->getModifier() == OMPC_REDUCTION_inscan;
                     });
    if (IsInscan)
      emitScanBasedDirectiveDecls(*this, S, NumIteratorsGen);
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    emitCommonOMPParallelDirective(*this, S, OMPD_for_simd, CodeGen,
                                   emitEmptyBoundParameters);
    if (IsInscan)
      emitScanBasedDirectiveFinals(*this, S, NumIteratorsGen);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

void CodeGenFunction::EmitOMPParallelMasterDirective(
    const OMPParallelMasterDirective &S) {
  // Emit directive as a combined directive that consists of two implicit
  // directives: 'parallel' with 'master' directive.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    OMPPrivateScope PrivateScope(CGF);
    emitOMPCopyinClause(CGF, S);
    (void)CGF.EmitOMPFirstprivateClause(S, PrivateScope);
    CGF.EmitOMPPrivateClause(S, PrivateScope);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    emitMaster(CGF, S);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_parallel);
  };
  {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    emitCommonOMPParallelDirective(*this, S, OMPD_master, CodeGen,
                                   emitEmptyBoundParameters);
    emitPostUpdateForReductionClause(*this, S,
                                     [](CodeGenFunction &) { return nullptr; });
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

void CodeGenFunction::EmitOMPParallelMaskedDirective(
    const OMPParallelMaskedDirective &S) {
  // Emit directive as a combined directive that consists of two implicit
  // directives: 'parallel' with 'masked' directive.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    OMPPrivateScope PrivateScope(CGF);
    emitOMPCopyinClause(CGF, S);
    (void)CGF.EmitOMPFirstprivateClause(S, PrivateScope);
    CGF.EmitOMPPrivateClause(S, PrivateScope);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    emitMasked(CGF, S);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_parallel);
  };
  {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    emitCommonOMPParallelDirective(*this, S, OMPD_masked, CodeGen,
                                   emitEmptyBoundParameters);
    emitPostUpdateForReductionClause(*this, S,
                                     [](CodeGenFunction &) { return nullptr; });
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

void CodeGenFunction::EmitOMPParallelSectionsDirective(
    const OMPParallelSectionsDirective &S) {
  // Emit directive as a combined directive that consists of two implicit
  // directives: 'parallel' with 'sections' directive.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    emitOMPCopyinClause(CGF, S);
    CGF.EmitSections(S);
  };
  {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    emitCommonOMPParallelDirective(*this, S, OMPD_sections, CodeGen,
                                   emitEmptyBoundParameters);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

namespace {
/// Get the list of variables declared in the context of the untied tasks.
class CheckVarsEscapingUntiedTaskDeclContext final
    : public ConstStmtVisitor<CheckVarsEscapingUntiedTaskDeclContext> {
  llvm::SmallVector<const VarDecl *, 4> PrivateDecls;

public:
  explicit CheckVarsEscapingUntiedTaskDeclContext() = default;
  virtual ~CheckVarsEscapingUntiedTaskDeclContext() = default;
  void VisitDeclStmt(const DeclStmt *S) {
    if (!S)
      return;
    // Need to privatize only local vars, static locals can be processed as is.
    for (const Decl *D : S->decls()) {
      if (const auto *VD = dyn_cast_or_null<VarDecl>(D))
        if (VD->hasLocalStorage())
          PrivateDecls.push_back(VD);
    }
  }
  void VisitOMPExecutableDirective(const OMPExecutableDirective *) {}
  void VisitCapturedStmt(const CapturedStmt *) {}
  void VisitLambdaExpr(const LambdaExpr *) {}
  void VisitBlockExpr(const BlockExpr *) {}
  void VisitStmt(const Stmt *S) {
    if (!S)
      return;
    for (const Stmt *Child : S->children())
      if (Child)
        Visit(Child);
  }

  /// Swaps list of vars with the provided one.
  ArrayRef<const VarDecl *> getPrivateDecls() const { return PrivateDecls; }
};
} // anonymous namespace

static void buildDependences(const OMPExecutableDirective &S,
                             OMPTaskDataTy &Data) {

  // First look for 'omp_all_memory' and add this first.
  bool OmpAllMemory = false;
  if (llvm::any_of(
          S.getClausesOfKind<OMPDependClause>(), [](const OMPDependClause *C) {
            return C->getDependencyKind() == OMPC_DEPEND_outallmemory ||
                   C->getDependencyKind() == OMPC_DEPEND_inoutallmemory;
          })) {
    OmpAllMemory = true;
    // Since both OMPC_DEPEND_outallmemory and OMPC_DEPEND_inoutallmemory are
    // equivalent to the runtime, always use OMPC_DEPEND_outallmemory to
    // simplify.
    OMPTaskDataTy::DependData &DD =
        Data.Dependences.emplace_back(OMPC_DEPEND_outallmemory,
                                      /*IteratorExpr=*/nullptr);
    // Add a nullptr Expr to simplify the codegen in emitDependData.
    DD.DepExprs.push_back(nullptr);
  }
  // Add remaining dependences skipping any 'out' or 'inout' if they are
  // overridden by 'omp_all_memory'.
  for (const auto *C : S.getClausesOfKind<OMPDependClause>()) {
    OpenMPDependClauseKind Kind = C->getDependencyKind();
    if (Kind == OMPC_DEPEND_outallmemory || Kind == OMPC_DEPEND_inoutallmemory)
      continue;
    if (OmpAllMemory && (Kind == OMPC_DEPEND_out || Kind == OMPC_DEPEND_inout))
      continue;
    OMPTaskDataTy::DependData &DD =
        Data.Dependences.emplace_back(C->getDependencyKind(), C->getModifier());
    DD.DepExprs.append(C->varlist_begin(), C->varlist_end());
  }
}

void CodeGenFunction::EmitOMPTaskBasedDirective(
    const OMPExecutableDirective &S, const OpenMPDirectiveKind CapturedRegion,
    const RegionCodeGenTy &BodyGen, const TaskGenTy &TaskGen,
    OMPTaskDataTy &Data) {
  // Emit outlined function for task construct.
  const CapturedStmt *CS = S.getCapturedStmt(CapturedRegion);
  auto I = CS->getCapturedDecl()->param_begin();
  auto PartId = std::next(I);
  auto TaskT = std::next(I, 4);
  // Check if the task is final
  if (const auto *Clause = S.getSingleClause<OMPFinalClause>()) {
    // If the condition constant folds and can be elided, try to avoid emitting
    // the condition and the dead arm of the if/else.
    const Expr *Cond = Clause->getCondition();
    bool CondConstant;
    if (ConstantFoldsToSimpleInteger(Cond, CondConstant))
      Data.Final.setInt(CondConstant);
    else
      Data.Final.setPointer(EvaluateExprAsBool(Cond));
  } else {
    // By default the task is not final.
    Data.Final.setInt(/*IntVal=*/false);
  }
  // Check if the task has 'priority' clause.
  if (const auto *Clause = S.getSingleClause<OMPPriorityClause>()) {
    const Expr *Prio = Clause->getPriority();
    Data.Priority.setInt(/*IntVal=*/true);
    Data.Priority.setPointer(EmitScalarConversion(
        EmitScalarExpr(Prio), Prio->getType(),
        getContext().getIntTypeForBitwidth(/*DestWidth=*/32, /*Signed=*/1),
        Prio->getExprLoc()));
  }
  // The first function argument for tasks is a thread id, the second one is a
  // part id (0 for tied tasks, >=0 for untied task).
  llvm::DenseSet<const VarDecl *> EmittedAsPrivate;
  // Get list of private variables.
  for (const auto *C : S.getClausesOfKind<OMPPrivateClause>()) {
    auto IRef = C->varlist_begin();
    for (const Expr *IInit : C->private_copies()) {
      const auto *OrigVD = cast<VarDecl>(cast<DeclRefExpr>(*IRef)->getDecl());
      if (EmittedAsPrivate.insert(OrigVD->getCanonicalDecl()).second) {
        Data.PrivateVars.push_back(*IRef);
        Data.PrivateCopies.push_back(IInit);
      }
      ++IRef;
    }
  }
  EmittedAsPrivate.clear();
  // Get list of firstprivate variables.
  for (const auto *C : S.getClausesOfKind<OMPFirstprivateClause>()) {
    auto IRef = C->varlist_begin();
    auto IElemInitRef = C->inits().begin();
    for (const Expr *IInit : C->private_copies()) {
      const auto *OrigVD = cast<VarDecl>(cast<DeclRefExpr>(*IRef)->getDecl());
      if (EmittedAsPrivate.insert(OrigVD->getCanonicalDecl()).second) {
        Data.FirstprivateVars.push_back(*IRef);
        Data.FirstprivateCopies.push_back(IInit);
        Data.FirstprivateInits.push_back(*IElemInitRef);
      }
      ++IRef;
      ++IElemInitRef;
    }
  }
  // Get list of lastprivate variables (for taskloops).
  llvm::MapVector<const VarDecl *, const DeclRefExpr *> LastprivateDstsOrigs;
  for (const auto *C : S.getClausesOfKind<OMPLastprivateClause>()) {
    auto IRef = C->varlist_begin();
    auto ID = C->destination_exprs().begin();
    for (const Expr *IInit : C->private_copies()) {
      const auto *OrigVD = cast<VarDecl>(cast<DeclRefExpr>(*IRef)->getDecl());
      if (EmittedAsPrivate.insert(OrigVD->getCanonicalDecl()).second) {
        Data.LastprivateVars.push_back(*IRef);
        Data.LastprivateCopies.push_back(IInit);
      }
      LastprivateDstsOrigs.insert(
          std::make_pair(cast<VarDecl>(cast<DeclRefExpr>(*ID)->getDecl()),
                         cast<DeclRefExpr>(*IRef)));
      ++IRef;
      ++ID;
    }
  }
  SmallVector<const Expr *, 4> LHSs;
  SmallVector<const Expr *, 4> RHSs;
  for (const auto *C : S.getClausesOfKind<OMPReductionClause>()) {
    Data.ReductionVars.append(C->varlist_begin(), C->varlist_end());
    Data.ReductionOrigs.append(C->varlist_begin(), C->varlist_end());
    Data.ReductionCopies.append(C->privates().begin(), C->privates().end());
    Data.ReductionOps.append(C->reduction_ops().begin(),
                             C->reduction_ops().end());
    LHSs.append(C->lhs_exprs().begin(), C->lhs_exprs().end());
    RHSs.append(C->rhs_exprs().begin(), C->rhs_exprs().end());
  }
  Data.Reductions = CGM.getOpenMPRuntime().emitTaskReductionInit(
      *this, S.getBeginLoc(), LHSs, RHSs, Data);
  // Build list of dependences.
  buildDependences(S, Data);
  // Get list of local vars for untied tasks.
  if (!Data.Tied) {
    CheckVarsEscapingUntiedTaskDeclContext Checker;
    Checker.Visit(S.getInnermostCapturedStmt()->getCapturedStmt());
    Data.PrivateLocals.append(Checker.getPrivateDecls().begin(),
                              Checker.getPrivateDecls().end());
  }
  auto &&CodeGen = [&Data, &S, CS, &BodyGen, &LastprivateDstsOrigs,
                    CapturedRegion](CodeGenFunction &CGF,
                                    PrePostActionTy &Action) {
    llvm::MapVector<CanonicalDeclPtr<const VarDecl>,
                    std::pair<Address, Address>>
        UntiedLocalVars;
    // Set proper addresses for generated private copies.
    OMPPrivateScope Scope(CGF);
    // Generate debug info for variables present in shared clause.
    if (auto *DI = CGF.getDebugInfo()) {
      llvm::SmallDenseMap<const VarDecl *, FieldDecl *> CaptureFields =
          CGF.CapturedStmtInfo->getCaptureFields();
      llvm::Value *ContextValue = CGF.CapturedStmtInfo->getContextValue();
      if (CaptureFields.size() && ContextValue) {
        unsigned CharWidth = CGF.getContext().getCharWidth();
        // The shared variables are packed together as members of structure.
        // So the address of each shared variable can be computed by adding
        // offset of it (within record) to the base address of record. For each
        // shared variable, debug intrinsic llvm.dbg.declare is generated with
        // appropriate expressions (DIExpression).
        // Ex:
        //  %12 = load %struct.anon*, %struct.anon** %__context.addr.i
        //  call void @llvm.dbg.declare(metadata %struct.anon* %12,
        //            metadata !svar1,
        //            metadata !DIExpression(DW_OP_deref))
        //  call void @llvm.dbg.declare(metadata %struct.anon* %12,
        //            metadata !svar2,
        //            metadata !DIExpression(DW_OP_plus_uconst, 8, DW_OP_deref))
        for (auto It = CaptureFields.begin(); It != CaptureFields.end(); ++It) {
          const VarDecl *SharedVar = It->first;
          RecordDecl *CaptureRecord = It->second->getParent();
          const ASTRecordLayout &Layout =
              CGF.getContext().getASTRecordLayout(CaptureRecord);
          unsigned Offset =
              Layout.getFieldOffset(It->second->getFieldIndex()) / CharWidth;
          if (CGF.CGM.getCodeGenOpts().hasReducedDebugInfo())
            (void)DI->EmitDeclareOfAutoVariable(SharedVar, ContextValue,
                                                CGF.Builder, false);
          // Get the call dbg.declare instruction we just created and update
          // its DIExpression to add offset to base address.
          auto UpdateExpr = [](llvm::LLVMContext &Ctx, auto *Declare,
                               unsigned Offset) {
            SmallVector<uint64_t, 8> Ops;
            // Add offset to the base address if non zero.
            if (Offset) {
              Ops.push_back(llvm::dwarf::DW_OP_plus_uconst);
              Ops.push_back(Offset);
            }
            Ops.push_back(llvm::dwarf::DW_OP_deref);
            Declare->setExpression(llvm::DIExpression::get(Ctx, Ops));
          };
          llvm::Instruction &Last = CGF.Builder.GetInsertBlock()->back();
          if (auto DDI = dyn_cast<llvm::DbgVariableIntrinsic>(&Last))
            UpdateExpr(DDI->getContext(), DDI, Offset);
          // If we're emitting using the new debug info format into a block
          // without a terminator, the record will be "trailing".
          assert(!Last.isTerminator() && "unexpected terminator");
          if (auto *Marker =
                  CGF.Builder.GetInsertBlock()->getTrailingDbgRecords()) {
            for (llvm::DbgVariableRecord &DVR : llvm::reverse(
                     llvm::filterDbgVars(Marker->getDbgRecordRange()))) {
              UpdateExpr(Last.getContext(), &DVR, Offset);
              break;
            }
          }
        }
      }
    }
    llvm::SmallVector<std::pair<const VarDecl *, Address>, 16> FirstprivatePtrs;
    if (!Data.PrivateVars.empty() || !Data.FirstprivateVars.empty() ||
        !Data.LastprivateVars.empty() || !Data.PrivateLocals.empty()) {
      enum { PrivatesParam = 2, CopyFnParam = 3 };
      llvm::Value *CopyFn = CGF.Builder.CreateLoad(
          CGF.GetAddrOfLocalVar(CS->getCapturedDecl()->getParam(CopyFnParam)));
      llvm::Value *PrivatesPtr = CGF.Builder.CreateLoad(CGF.GetAddrOfLocalVar(
          CS->getCapturedDecl()->getParam(PrivatesParam)));
      // Map privates.
      llvm::SmallVector<std::pair<const VarDecl *, Address>, 16> PrivatePtrs;
      llvm::SmallVector<llvm::Value *, 16> CallArgs;
      llvm::SmallVector<llvm::Type *, 4> ParamTypes;
      CallArgs.push_back(PrivatesPtr);
      ParamTypes.push_back(PrivatesPtr->getType());
      for (const Expr *E : Data.PrivateVars) {
        const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl());
        RawAddress PrivatePtr = CGF.CreateMemTemp(
            CGF.getContext().getPointerType(E->getType()), ".priv.ptr.addr");
        PrivatePtrs.emplace_back(VD, PrivatePtr);
        CallArgs.push_back(PrivatePtr.getPointer());
        ParamTypes.push_back(PrivatePtr.getType());
      }
      for (const Expr *E : Data.FirstprivateVars) {
        const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl());
        RawAddress PrivatePtr =
            CGF.CreateMemTemp(CGF.getContext().getPointerType(E->getType()),
                              ".firstpriv.ptr.addr");
        PrivatePtrs.emplace_back(VD, PrivatePtr);
        FirstprivatePtrs.emplace_back(VD, PrivatePtr);
        CallArgs.push_back(PrivatePtr.getPointer());
        ParamTypes.push_back(PrivatePtr.getType());
      }
      for (const Expr *E : Data.LastprivateVars) {
        const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl());
        RawAddress PrivatePtr =
            CGF.CreateMemTemp(CGF.getContext().getPointerType(E->getType()),
                              ".lastpriv.ptr.addr");
        PrivatePtrs.emplace_back(VD, PrivatePtr);
        CallArgs.push_back(PrivatePtr.getPointer());
        ParamTypes.push_back(PrivatePtr.getType());
      }
      for (const VarDecl *VD : Data.PrivateLocals) {
        QualType Ty = VD->getType().getNonReferenceType();
        if (VD->getType()->isLValueReferenceType())
          Ty = CGF.getContext().getPointerType(Ty);
        if (isAllocatableDecl(VD))
          Ty = CGF.getContext().getPointerType(Ty);
        RawAddress PrivatePtr = CGF.CreateMemTemp(
            CGF.getContext().getPointerType(Ty), ".local.ptr.addr");
        auto Result = UntiedLocalVars.insert(
            std::make_pair(VD, std::make_pair(PrivatePtr, Address::invalid())));
        // If key exists update in place.
        if (Result.second == false)
          *Result.first = std::make_pair(
              VD, std::make_pair(PrivatePtr, Address::invalid()));
        CallArgs.push_back(PrivatePtr.getPointer());
        ParamTypes.push_back(PrivatePtr.getType());
      }
      auto *CopyFnTy = llvm::FunctionType::get(CGF.Builder.getVoidTy(),
                                               ParamTypes, /*isVarArg=*/false);
      CGF.CGM.getOpenMPRuntime().emitOutlinedFunctionCall(
          CGF, S.getBeginLoc(), {CopyFnTy, CopyFn}, CallArgs);
      for (const auto &Pair : LastprivateDstsOrigs) {
        const auto *OrigVD = cast<VarDecl>(Pair.second->getDecl());
        DeclRefExpr DRE(CGF.getContext(), const_cast<VarDecl *>(OrigVD),
                        /*RefersToEnclosingVariableOrCapture=*/
                        CGF.CapturedStmtInfo->lookup(OrigVD) != nullptr,
                        Pair.second->getType(), VK_LValue,
                        Pair.second->getExprLoc());
        Scope.addPrivate(Pair.first, CGF.EmitLValue(&DRE).getAddress());
      }
      for (const auto &Pair : PrivatePtrs) {
        Address Replacement = Address(
            CGF.Builder.CreateLoad(Pair.second),
            CGF.ConvertTypeForMem(Pair.first->getType().getNonReferenceType()),
            CGF.getContext().getDeclAlign(Pair.first));
        Scope.addPrivate(Pair.first, Replacement);
        if (auto *DI = CGF.getDebugInfo())
          if (CGF.CGM.getCodeGenOpts().hasReducedDebugInfo())
            (void)DI->EmitDeclareOfAutoVariable(
                Pair.first, Pair.second.getBasePointer(), CGF.Builder,
                /*UsePointerValue*/ true);
      }
      // Adjust mapping for internal locals by mapping actual memory instead of
      // a pointer to this memory.
      for (auto &Pair : UntiedLocalVars) {
        QualType VDType = Pair.first->getType().getNonReferenceType();
        if (Pair.first->getType()->isLValueReferenceType())
          VDType = CGF.getContext().getPointerType(VDType);
        if (isAllocatableDecl(Pair.first)) {
          llvm::Value *Ptr = CGF.Builder.CreateLoad(Pair.second.first);
          Address Replacement(
              Ptr,
              CGF.ConvertTypeForMem(CGF.getContext().getPointerType(VDType)),
              CGF.getPointerAlign());
          Pair.second.first = Replacement;
          Ptr = CGF.Builder.CreateLoad(Replacement);
          Replacement = Address(Ptr, CGF.ConvertTypeForMem(VDType),
                                CGF.getContext().getDeclAlign(Pair.first));
          Pair.second.second = Replacement;
        } else {
          llvm::Value *Ptr = CGF.Builder.CreateLoad(Pair.second.first);
          Address Replacement(Ptr, CGF.ConvertTypeForMem(VDType),
                              CGF.getContext().getDeclAlign(Pair.first));
          Pair.second.first = Replacement;
        }
      }
    }
    if (Data.Reductions) {
      OMPPrivateScope FirstprivateScope(CGF);
      for (const auto &Pair : FirstprivatePtrs) {
        Address Replacement(
            CGF.Builder.CreateLoad(Pair.second),
            CGF.ConvertTypeForMem(Pair.first->getType().getNonReferenceType()),
            CGF.getContext().getDeclAlign(Pair.first));
        FirstprivateScope.addPrivate(Pair.first, Replacement);
      }
      (void)FirstprivateScope.Privatize();
      OMPLexicalScope LexScope(CGF, S, CapturedRegion);
      ReductionCodeGen RedCG(Data.ReductionVars, Data.ReductionVars,
                             Data.ReductionCopies, Data.ReductionOps);
      llvm::Value *ReductionsPtr = CGF.Builder.CreateLoad(
          CGF.GetAddrOfLocalVar(CS->getCapturedDecl()->getParam(9)));
      for (unsigned Cnt = 0, E = Data.ReductionVars.size(); Cnt < E; ++Cnt) {
        RedCG.emitSharedOrigLValue(CGF, Cnt);
        RedCG.emitAggregateType(CGF, Cnt);
        // FIXME: This must removed once the runtime library is fixed.
        // Emit required threadprivate variables for
        // initializer/combiner/finalizer.
        CGF.CGM.getOpenMPRuntime().emitTaskReductionFixups(CGF, S.getBeginLoc(),
                                                           RedCG, Cnt);
        Address Replacement = CGF.CGM.getOpenMPRuntime().getTaskReductionItem(
            CGF, S.getBeginLoc(), ReductionsPtr, RedCG.getSharedLValue(Cnt));
        Replacement = Address(
            CGF.EmitScalarConversion(Replacement.emitRawPointer(CGF),
                                     CGF.getContext().VoidPtrTy,
                                     CGF.getContext().getPointerType(
                                         Data.ReductionCopies[Cnt]->getType()),
                                     Data.ReductionCopies[Cnt]->getExprLoc()),
            CGF.ConvertTypeForMem(Data.ReductionCopies[Cnt]->getType()),
            Replacement.getAlignment());
        Replacement = RedCG.adjustPrivateAddress(CGF, Cnt, Replacement);
        Scope.addPrivate(RedCG.getBaseDecl(Cnt), Replacement);
      }
    }
    // Privatize all private variables except for in_reduction items.
    (void)Scope.Privatize();
    SmallVector<const Expr *, 4> InRedVars;
    SmallVector<const Expr *, 4> InRedPrivs;
    SmallVector<const Expr *, 4> InRedOps;
    SmallVector<const Expr *, 4> TaskgroupDescriptors;
    for (const auto *C : S.getClausesOfKind<OMPInReductionClause>()) {
      auto IPriv = C->privates().begin();
      auto IRed = C->reduction_ops().begin();
      auto ITD = C->taskgroup_descriptors().begin();
      for (const Expr *Ref : C->varlists()) {
        InRedVars.emplace_back(Ref);
        InRedPrivs.emplace_back(*IPriv);
        InRedOps.emplace_back(*IRed);
        TaskgroupDescriptors.emplace_back(*ITD);
        std::advance(IPriv, 1);
        std::advance(IRed, 1);
        std::advance(ITD, 1);
      }
    }
    // Privatize in_reduction items here, because taskgroup descriptors must be
    // privatized earlier.
    OMPPrivateScope InRedScope(CGF);
    if (!InRedVars.empty()) {
      ReductionCodeGen RedCG(InRedVars, InRedVars, InRedPrivs, InRedOps);
      for (unsigned Cnt = 0, E = InRedVars.size(); Cnt < E; ++Cnt) {
        RedCG.emitSharedOrigLValue(CGF, Cnt);
        RedCG.emitAggregateType(CGF, Cnt);
        // The taskgroup descriptor variable is always implicit firstprivate and
        // privatized already during processing of the firstprivates.
        // FIXME: This must removed once the runtime library is fixed.
        // Emit required threadprivate variables for
        // initializer/combiner/finalizer.
        CGF.CGM.getOpenMPRuntime().emitTaskReductionFixups(CGF, S.getBeginLoc(),
                                                           RedCG, Cnt);
        llvm::Value *ReductionsPtr;
        if (const Expr *TRExpr = TaskgroupDescriptors[Cnt]) {
          ReductionsPtr = CGF.EmitLoadOfScalar(CGF.EmitLValue(TRExpr),
                                               TRExpr->getExprLoc());
        } else {
          ReductionsPtr = llvm::ConstantPointerNull::get(CGF.VoidPtrTy);
        }
        Address Replacement = CGF.CGM.getOpenMPRuntime().getTaskReductionItem(
            CGF, S.getBeginLoc(), ReductionsPtr, RedCG.getSharedLValue(Cnt));
        Replacement = Address(
            CGF.EmitScalarConversion(
                Replacement.emitRawPointer(CGF), CGF.getContext().VoidPtrTy,
                CGF.getContext().getPointerType(InRedPrivs[Cnt]->getType()),
                InRedPrivs[Cnt]->getExprLoc()),
            CGF.ConvertTypeForMem(InRedPrivs[Cnt]->getType()),
            Replacement.getAlignment());
        Replacement = RedCG.adjustPrivateAddress(CGF, Cnt, Replacement);
        InRedScope.addPrivate(RedCG.getBaseDecl(Cnt), Replacement);
      }
    }
    (void)InRedScope.Privatize();

    CGOpenMPRuntime::UntiedTaskLocalDeclsRAII LocalVarsScope(CGF,
                                                             UntiedLocalVars);
    Action.Enter(CGF);
    BodyGen(CGF);
  };
  llvm::Function *OutlinedFn = CGM.getOpenMPRuntime().emitTaskOutlinedFunction(
      S, *I, *PartId, *TaskT, S.getDirectiveKind(), CodeGen, Data.Tied,
      Data.NumberOfParts);
  OMPLexicalScope Scope(*this, S, std::nullopt,
                        !isOpenMPParallelDirective(S.getDirectiveKind()) &&
                            !isOpenMPSimdDirective(S.getDirectiveKind()));
  TaskGen(*this, OutlinedFn, Data);
}

static ImplicitParamDecl *
createImplicitFirstprivateForType(ASTContext &C, OMPTaskDataTy &Data,
                                  QualType Ty, CapturedDecl *CD,
                                  SourceLocation Loc) {
  auto *OrigVD = ImplicitParamDecl::Create(C, CD, Loc, /*Id=*/nullptr, Ty,
                                           ImplicitParamKind::Other);
  auto *OrigRef = DeclRefExpr::Create(
      C, NestedNameSpecifierLoc(), SourceLocation(), OrigVD,
      /*RefersToEnclosingVariableOrCapture=*/false, Loc, Ty, VK_LValue);
  auto *PrivateVD = ImplicitParamDecl::Create(C, CD, Loc, /*Id=*/nullptr, Ty,
                                              ImplicitParamKind::Other);
  auto *PrivateRef = DeclRefExpr::Create(
      C, NestedNameSpecifierLoc(), SourceLocation(), PrivateVD,
      /*RefersToEnclosingVariableOrCapture=*/false, Loc, Ty, VK_LValue);
  QualType ElemType = C.getBaseElementType(Ty);
  auto *InitVD = ImplicitParamDecl::Create(C, CD, Loc, /*Id=*/nullptr, ElemType,
                                           ImplicitParamKind::Other);
  auto *InitRef = DeclRefExpr::Create(
      C, NestedNameSpecifierLoc(), SourceLocation(), InitVD,
      /*RefersToEnclosingVariableOrCapture=*/false, Loc, ElemType, VK_LValue);
  PrivateVD->setInitStyle(VarDecl::CInit);
  PrivateVD->setInit(ImplicitCastExpr::Create(C, ElemType, CK_LValueToRValue,
                                              InitRef, /*BasePath=*/nullptr,
                                              VK_PRValue, FPOptionsOverride()));
  Data.FirstprivateVars.emplace_back(OrigRef);
  Data.FirstprivateCopies.emplace_back(PrivateRef);
  Data.FirstprivateInits.emplace_back(InitRef);
  return OrigVD;
}

void CodeGenFunction::EmitOMPTargetTaskBasedDirective(
    const OMPExecutableDirective &S, const RegionCodeGenTy &BodyGen,
    OMPTargetDataInfo &InputInfo) {
  // Emit outlined function for task construct.
  const CapturedStmt *CS = S.getCapturedStmt(OMPD_task);
  Address CapturedStruct = GenerateCapturedStmtArgument(*CS);
  QualType SharedsTy = getContext().getRecordType(CS->getCapturedRecordDecl());
  auto I = CS->getCapturedDecl()->param_begin();
  auto PartId = std::next(I);
  auto TaskT = std::next(I, 4);
  OMPTaskDataTy Data;
  // The task is not final.
  Data.Final.setInt(/*IntVal=*/false);
  // Get list of firstprivate variables.
  for (const auto *C : S.getClausesOfKind<OMPFirstprivateClause>()) {
    auto IRef = C->varlist_begin();
    auto IElemInitRef = C->inits().begin();
    for (auto *IInit : C->private_copies()) {
      Data.FirstprivateVars.push_back(*IRef);
      Data.FirstprivateCopies.push_back(IInit);
      Data.FirstprivateInits.push_back(*IElemInitRef);
      ++IRef;
      ++IElemInitRef;
    }
  }
  SmallVector<const Expr *, 4> LHSs;
  SmallVector<const Expr *, 4> RHSs;
  for (const auto *C : S.getClausesOfKind<OMPInReductionClause>()) {
    Data.ReductionVars.append(C->varlist_begin(), C->varlist_end());
    Data.ReductionOrigs.append(C->varlist_begin(), C->varlist_end());
    Data.ReductionCopies.append(C->privates().begin(), C->privates().end());
    Data.ReductionOps.append(C->reduction_ops().begin(),
                             C->reduction_ops().end());
    LHSs.append(C->lhs_exprs().begin(), C->lhs_exprs().end());
    RHSs.append(C->rhs_exprs().begin(), C->rhs_exprs().end());
  }
  OMPPrivateScope TargetScope(*this);
  VarDecl *BPVD = nullptr;
  VarDecl *PVD = nullptr;
  VarDecl *SVD = nullptr;
  VarDecl *MVD = nullptr;
  if (InputInfo.NumberOfTargetItems > 0) {
    auto *CD = CapturedDecl::Create(
        getContext(), getContext().getTranslationUnitDecl(), /*NumParams=*/0);
    llvm::APInt ArrSize(/*numBits=*/32, InputInfo.NumberOfTargetItems);
    QualType BaseAndPointerAndMapperType = getContext().getConstantArrayType(
        getContext().VoidPtrTy, ArrSize, nullptr, ArraySizeModifier::Normal,
        /*IndexTypeQuals=*/0);
    BPVD = createImplicitFirstprivateForType(
        getContext(), Data, BaseAndPointerAndMapperType, CD, S.getBeginLoc());
    PVD = createImplicitFirstprivateForType(
        getContext(), Data, BaseAndPointerAndMapperType, CD, S.getBeginLoc());
    QualType SizesType = getContext().getConstantArrayType(
        getContext().getIntTypeForBitwidth(/*DestWidth=*/64, /*Signed=*/1),
        ArrSize, nullptr, ArraySizeModifier::Normal,
        /*IndexTypeQuals=*/0);
    SVD = createImplicitFirstprivateForType(getContext(), Data, SizesType, CD,
                                            S.getBeginLoc());
    TargetScope.addPrivate(BPVD, InputInfo.BasePointersArray);
    TargetScope.addPrivate(PVD, InputInfo.PointersArray);
    TargetScope.addPrivate(SVD, InputInfo.SizesArray);
    // If there is no user-defined mapper, the mapper array will be nullptr. In
    // this case, we don't need to privatize it.
    if (!isa_and_nonnull<llvm::ConstantPointerNull>(
            InputInfo.MappersArray.emitRawPointer(*this))) {
      MVD = createImplicitFirstprivateForType(
          getContext(), Data, BaseAndPointerAndMapperType, CD, S.getBeginLoc());
      TargetScope.addPrivate(MVD, InputInfo.MappersArray);
    }
  }
  (void)TargetScope.Privatize();
  buildDependences(S, Data);
  auto &&CodeGen = [&Data, &S, CS, &BodyGen, BPVD, PVD, SVD, MVD,
                    &InputInfo](CodeGenFunction &CGF, PrePostActionTy &Action) {
    // Set proper addresses for generated private copies.
    OMPPrivateScope Scope(CGF);
    if (!Data.FirstprivateVars.empty()) {
      enum { PrivatesParam = 2, CopyFnParam = 3 };
      llvm::Value *CopyFn = CGF.Builder.CreateLoad(
          CGF.GetAddrOfLocalVar(CS->getCapturedDecl()->getParam(CopyFnParam)));
      llvm::Value *PrivatesPtr = CGF.Builder.CreateLoad(CGF.GetAddrOfLocalVar(
          CS->getCapturedDecl()->getParam(PrivatesParam)));
      // Map privates.
      llvm::SmallVector<std::pair<const VarDecl *, Address>, 16> PrivatePtrs;
      llvm::SmallVector<llvm::Value *, 16> CallArgs;
      llvm::SmallVector<llvm::Type *, 4> ParamTypes;
      CallArgs.push_back(PrivatesPtr);
      ParamTypes.push_back(PrivatesPtr->getType());
      for (const Expr *E : Data.FirstprivateVars) {
        const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl());
        RawAddress PrivatePtr =
            CGF.CreateMemTemp(CGF.getContext().getPointerType(E->getType()),
                              ".firstpriv.ptr.addr");
        PrivatePtrs.emplace_back(VD, PrivatePtr);
        CallArgs.push_back(PrivatePtr.getPointer());
        ParamTypes.push_back(PrivatePtr.getType());
      }
      auto *CopyFnTy = llvm::FunctionType::get(CGF.Builder.getVoidTy(),
                                               ParamTypes, /*isVarArg=*/false);
      CGF.CGM.getOpenMPRuntime().emitOutlinedFunctionCall(
          CGF, S.getBeginLoc(), {CopyFnTy, CopyFn}, CallArgs);
      for (const auto &Pair : PrivatePtrs) {
        Address Replacement(
            CGF.Builder.CreateLoad(Pair.second),
            CGF.ConvertTypeForMem(Pair.first->getType().getNonReferenceType()),
            CGF.getContext().getDeclAlign(Pair.first));
        Scope.addPrivate(Pair.first, Replacement);
      }
    }
    CGF.processInReduction(S, Data, CGF, CS, Scope);
    if (InputInfo.NumberOfTargetItems > 0) {
      InputInfo.BasePointersArray = CGF.Builder.CreateConstArrayGEP(
          CGF.GetAddrOfLocalVar(BPVD), /*Index=*/0);
      InputInfo.PointersArray = CGF.Builder.CreateConstArrayGEP(
          CGF.GetAddrOfLocalVar(PVD), /*Index=*/0);
      InputInfo.SizesArray = CGF.Builder.CreateConstArrayGEP(
          CGF.GetAddrOfLocalVar(SVD), /*Index=*/0);
      // If MVD is nullptr, the mapper array is not privatized
      if (MVD)
        InputInfo.MappersArray = CGF.Builder.CreateConstArrayGEP(
            CGF.GetAddrOfLocalVar(MVD), /*Index=*/0);
    }

    Action.Enter(CGF);
    OMPLexicalScope LexScope(CGF, S, OMPD_task, /*EmitPreInitStmt=*/false);
    auto *TL = S.getSingleClause<OMPThreadLimitClause>();
    if (CGF.CGM.getLangOpts().OpenMP >= 51 &&
        needsTaskBasedThreadLimit(S.getDirectiveKind()) && TL) {
      // Emit __kmpc_set_thread_limit() to set the thread_limit for the task
      // enclosing this target region. This will indirectly set the thread_limit
      // for every applicable construct within target region.
      CGF.CGM.getOpenMPRuntime().emitThreadLimitClause(
          CGF, TL->getThreadLimit(), S.getBeginLoc());
    }
    BodyGen(CGF);
  };
  llvm::Function *OutlinedFn = CGM.getOpenMPRuntime().emitTaskOutlinedFunction(
      S, *I, *PartId, *TaskT, S.getDirectiveKind(), CodeGen, /*Tied=*/true,
      Data.NumberOfParts);
  llvm::APInt TrueOrFalse(32, S.hasClausesOfKind<OMPNowaitClause>() ? 1 : 0);
  IntegerLiteral IfCond(getContext(), TrueOrFalse,
                        getContext().getIntTypeForBitwidth(32, /*Signed=*/0),
                        SourceLocation());
  CGM.getOpenMPRuntime().emitTaskCall(*this, S.getBeginLoc(), S, OutlinedFn,
                                      SharedsTy, CapturedStruct, &IfCond, Data);
}

void CodeGenFunction::processInReduction(const OMPExecutableDirective &S,
                                         OMPTaskDataTy &Data,
                                         CodeGenFunction &CGF,
                                         const CapturedStmt *CS,
                                         OMPPrivateScope &Scope) {
  if (Data.Reductions) {
    OpenMPDirectiveKind CapturedRegion = S.getDirectiveKind();
    OMPLexicalScope LexScope(CGF, S, CapturedRegion);
    ReductionCodeGen RedCG(Data.ReductionVars, Data.ReductionVars,
                           Data.ReductionCopies, Data.ReductionOps);
    llvm::Value *ReductionsPtr = CGF.Builder.CreateLoad(
        CGF.GetAddrOfLocalVar(CS->getCapturedDecl()->getParam(4)));
    for (unsigned Cnt = 0, E = Data.ReductionVars.size(); Cnt < E; ++Cnt) {
      RedCG.emitSharedOrigLValue(CGF, Cnt);
      RedCG.emitAggregateType(CGF, Cnt);
      // FIXME: This must removed once the runtime library is fixed.
      // Emit required threadprivate variables for
      // initializer/combiner/finalizer.
      CGF.CGM.getOpenMPRuntime().emitTaskReductionFixups(CGF, S.getBeginLoc(),
                                                         RedCG, Cnt);
      Address Replacement = CGF.CGM.getOpenMPRuntime().getTaskReductionItem(
          CGF, S.getBeginLoc(), ReductionsPtr, RedCG.getSharedLValue(Cnt));
      Replacement = Address(
          CGF.EmitScalarConversion(Replacement.emitRawPointer(CGF),
                                   CGF.getContext().VoidPtrTy,
                                   CGF.getContext().getPointerType(
                                       Data.ReductionCopies[Cnt]->getType()),
                                   Data.ReductionCopies[Cnt]->getExprLoc()),
          CGF.ConvertTypeForMem(Data.ReductionCopies[Cnt]->getType()),
          Replacement.getAlignment());
      Replacement = RedCG.adjustPrivateAddress(CGF, Cnt, Replacement);
      Scope.addPrivate(RedCG.getBaseDecl(Cnt), Replacement);
    }
  }
  (void)Scope.Privatize();
  SmallVector<const Expr *, 4> InRedVars;
  SmallVector<const Expr *, 4> InRedPrivs;
  SmallVector<const Expr *, 4> InRedOps;
  SmallVector<const Expr *, 4> TaskgroupDescriptors;
  for (const auto *C : S.getClausesOfKind<OMPInReductionClause>()) {
    auto IPriv = C->privates().begin();
    auto IRed = C->reduction_ops().begin();
    auto ITD = C->taskgroup_descriptors().begin();
    for (const Expr *Ref : C->varlists()) {
      InRedVars.emplace_back(Ref);
      InRedPrivs.emplace_back(*IPriv);
      InRedOps.emplace_back(*IRed);
      TaskgroupDescriptors.emplace_back(*ITD);
      std::advance(IPriv, 1);
      std::advance(IRed, 1);
      std::advance(ITD, 1);
    }
  }
  OMPPrivateScope InRedScope(CGF);
  if (!InRedVars.empty()) {
    ReductionCodeGen RedCG(InRedVars, InRedVars, InRedPrivs, InRedOps);
    for (unsigned Cnt = 0, E = InRedVars.size(); Cnt < E; ++Cnt) {
      RedCG.emitSharedOrigLValue(CGF, Cnt);
      RedCG.emitAggregateType(CGF, Cnt);
      // FIXME: This must removed once the runtime library is fixed.
      // Emit required threadprivate variables for
      // initializer/combiner/finalizer.
      CGF.CGM.getOpenMPRuntime().emitTaskReductionFixups(CGF, S.getBeginLoc(),
                                                         RedCG, Cnt);
      llvm::Value *ReductionsPtr;
      if (const Expr *TRExpr = TaskgroupDescriptors[Cnt]) {
        ReductionsPtr =
            CGF.EmitLoadOfScalar(CGF.EmitLValue(TRExpr), TRExpr->getExprLoc());
      } else {
        ReductionsPtr = llvm::ConstantPointerNull::get(CGF.VoidPtrTy);
      }
      Address Replacement = CGF.CGM.getOpenMPRuntime().getTaskReductionItem(
          CGF, S.getBeginLoc(), ReductionsPtr, RedCG.getSharedLValue(Cnt));
      Replacement = Address(
          CGF.EmitScalarConversion(
              Replacement.emitRawPointer(CGF), CGF.getContext().VoidPtrTy,
              CGF.getContext().getPointerType(InRedPrivs[Cnt]->getType()),
              InRedPrivs[Cnt]->getExprLoc()),
          CGF.ConvertTypeForMem(InRedPrivs[Cnt]->getType()),
          Replacement.getAlignment());
      Replacement = RedCG.adjustPrivateAddress(CGF, Cnt, Replacement);
      InRedScope.addPrivate(RedCG.getBaseDecl(Cnt), Replacement);
    }
  }
  (void)InRedScope.Privatize();
}

void CodeGenFunction::EmitOMPTaskDirective(const OMPTaskDirective &S) {
  // Emit outlined function for task construct.
  const CapturedStmt *CS = S.getCapturedStmt(OMPD_task);
  Address CapturedStruct = GenerateCapturedStmtArgument(*CS);
  QualType SharedsTy = getContext().getRecordType(CS->getCapturedRecordDecl());
  const Expr *IfCond = nullptr;
  for (const auto *C : S.getClausesOfKind<OMPIfClause>()) {
    if (C->getNameModifier() == OMPD_unknown ||
        C->getNameModifier() == OMPD_task) {
      IfCond = C->getCondition();
      break;
    }
  }

  OMPTaskDataTy Data;
  // Check if we should emit tied or untied task.
  Data.Tied = !S.getSingleClause<OMPUntiedClause>();
  auto &&BodyGen = [CS](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitStmt(CS->getCapturedStmt());
  };
  auto &&TaskGen = [&S, SharedsTy, CapturedStruct,
                    IfCond](CodeGenFunction &CGF, llvm::Function *OutlinedFn,
                            const OMPTaskDataTy &Data) {
    CGF.CGM.getOpenMPRuntime().emitTaskCall(CGF, S.getBeginLoc(), S, OutlinedFn,
                                            SharedsTy, CapturedStruct, IfCond,
                                            Data);
  };
  auto LPCRegion =
      CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
  EmitOMPTaskBasedDirective(S, OMPD_task, BodyGen, TaskGen, Data);
}

void CodeGenFunction::EmitOMPTaskyieldDirective(
    const OMPTaskyieldDirective &S) {
  CGM.getOpenMPRuntime().emitTaskyieldCall(*this, S.getBeginLoc());
}

void CodeGenFunction::EmitOMPErrorDirective(const OMPErrorDirective &S) {
  const OMPMessageClause *MC = S.getSingleClause<OMPMessageClause>();
  Expr *ME = MC ? MC->getMessageString() : nullptr;
  const OMPSeverityClause *SC = S.getSingleClause<OMPSeverityClause>();
  bool IsFatal = false;
  if (!SC || SC->getSeverityKind() == OMPC_SEVERITY_fatal)
    IsFatal = true;
  CGM.getOpenMPRuntime().emitErrorCall(*this, S.getBeginLoc(), ME, IsFatal);
}

void CodeGenFunction::EmitOMPBarrierDirective(const OMPBarrierDirective &S) {
  CGM.getOpenMPRuntime().emitBarrierCall(*this, S.getBeginLoc(), OMPD_barrier);
}

void CodeGenFunction::EmitOMPTaskwaitDirective(const OMPTaskwaitDirective &S) {
  OMPTaskDataTy Data;
  // Build list of dependences
  buildDependences(S, Data);
  Data.HasNowaitClause = S.hasClausesOfKind<OMPNowaitClause>();
  CGM.getOpenMPRuntime().emitTaskwaitCall(*this, S.getBeginLoc(), Data);
}

bool isSupportedByOpenMPIRBuilder(const OMPTaskgroupDirective &T) {
  return T.clauses().empty();
}

void CodeGenFunction::EmitOMPTaskgroupDirective(
    const OMPTaskgroupDirective &S) {
  OMPLexicalScope Scope(*this, S, OMPD_unknown);
  if (CGM.getLangOpts().OpenMPIRBuilder && isSupportedByOpenMPIRBuilder(S)) {
    llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
    using InsertPointTy = llvm::OpenMPIRBuilder::InsertPointTy;
    InsertPointTy AllocaIP(AllocaInsertPt->getParent(),
                           AllocaInsertPt->getIterator());

    auto BodyGenCB = [&, this](InsertPointTy AllocaIP,
                               InsertPointTy CodeGenIP) {
      Builder.restoreIP(CodeGenIP);
      EmitStmt(S.getInnermostCapturedStmt()->getCapturedStmt());
    };
    CodeGenFunction::CGCapturedStmtInfo CapStmtInfo;
    if (!CapturedStmtInfo)
      CapturedStmtInfo = &CapStmtInfo;
    Builder.restoreIP(OMPBuilder.createTaskgroup(Builder, AllocaIP, BodyGenCB));
    return;
  }
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    if (const Expr *E = S.getReductionRef()) {
      SmallVector<const Expr *, 4> LHSs;
      SmallVector<const Expr *, 4> RHSs;
      OMPTaskDataTy Data;
      for (const auto *C : S.getClausesOfKind<OMPTaskReductionClause>()) {
        Data.ReductionVars.append(C->varlist_begin(), C->varlist_end());
        Data.ReductionOrigs.append(C->varlist_begin(), C->varlist_end());
        Data.ReductionCopies.append(C->privates().begin(), C->privates().end());
        Data.ReductionOps.append(C->reduction_ops().begin(),
                                 C->reduction_ops().end());
        LHSs.append(C->lhs_exprs().begin(), C->lhs_exprs().end());
        RHSs.append(C->rhs_exprs().begin(), C->rhs_exprs().end());
      }
      llvm::Value *ReductionDesc =
          CGF.CGM.getOpenMPRuntime().emitTaskReductionInit(CGF, S.getBeginLoc(),
                                                           LHSs, RHSs, Data);
      const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl());
      CGF.EmitVarDecl(*VD);
      CGF.EmitStoreOfScalar(ReductionDesc, CGF.GetAddrOfLocalVar(VD),
                            /*Volatile=*/false, E->getType());
    }
    CGF.EmitStmt(S.getInnermostCapturedStmt()->getCapturedStmt());
  };
  CGM.getOpenMPRuntime().emitTaskgroupRegion(*this, CodeGen, S.getBeginLoc());
}

void CodeGenFunction::EmitOMPFlushDirective(const OMPFlushDirective &S) {
  llvm::AtomicOrdering AO = S.getSingleClause<OMPFlushClause>()
                                ? llvm::AtomicOrdering::NotAtomic
                                : llvm::AtomicOrdering::AcquireRelease;
  CGM.getOpenMPRuntime().emitFlush(
      *this,
      [&S]() -> ArrayRef<const Expr *> {
        if (const auto *FlushClause = S.getSingleClause<OMPFlushClause>())
          return llvm::ArrayRef(FlushClause->varlist_begin(),
                                FlushClause->varlist_end());
        return std::nullopt;
      }(),
      S.getBeginLoc(), AO);
}

void CodeGenFunction::EmitOMPDepobjDirective(const OMPDepobjDirective &S) {
  const auto *DO = S.getSingleClause<OMPDepobjClause>();
  LValue DOLVal = EmitLValue(DO->getDepobj());
  if (const auto *DC = S.getSingleClause<OMPDependClause>()) {
    OMPTaskDataTy::DependData Dependencies(DC->getDependencyKind(),
                                           DC->getModifier());
    Dependencies.DepExprs.append(DC->varlist_begin(), DC->varlist_end());
    Address DepAddr = CGM.getOpenMPRuntime().emitDepobjDependClause(
        *this, Dependencies, DC->getBeginLoc());
    EmitStoreOfScalar(DepAddr.emitRawPointer(*this), DOLVal);
    return;
  }
  if (const auto *DC = S.getSingleClause<OMPDestroyClause>()) {
    CGM.getOpenMPRuntime().emitDestroyClause(*this, DOLVal, DC->getBeginLoc());
    return;
  }
  if (const auto *UC = S.getSingleClause<OMPUpdateClause>()) {
    CGM.getOpenMPRuntime().emitUpdateClause(
        *this, DOLVal, UC->getDependencyKind(), UC->getBeginLoc());
    return;
  }
}

void CodeGenFunction::EmitOMPScanDirective(const OMPScanDirective &S) {
  if (!OMPParentLoopDirectiveForScan)
    return;
  const OMPExecutableDirective &ParentDir = *OMPParentLoopDirectiveForScan;
  bool IsInclusive = S.hasClausesOfKind<OMPInclusiveClause>();
  SmallVector<const Expr *, 4> Shareds;
  SmallVector<const Expr *, 4> Privates;
  SmallVector<const Expr *, 4> LHSs;
  SmallVector<const Expr *, 4> RHSs;
  SmallVector<const Expr *, 4> ReductionOps;
  SmallVector<const Expr *, 4> CopyOps;
  SmallVector<const Expr *, 4> CopyArrayTemps;
  SmallVector<const Expr *, 4> CopyArrayElems;
  for (const auto *C : ParentDir.getClausesOfKind<OMPReductionClause>()) {
    if (C->getModifier() != OMPC_REDUCTION_inscan)
      continue;
    Shareds.append(C->varlist_begin(), C->varlist_end());
    Privates.append(C->privates().begin(), C->privates().end());
    LHSs.append(C->lhs_exprs().begin(), C->lhs_exprs().end());
    RHSs.append(C->rhs_exprs().begin(), C->rhs_exprs().end());
    ReductionOps.append(C->reduction_ops().begin(), C->reduction_ops().end());
    CopyOps.append(C->copy_ops().begin(), C->copy_ops().end());
    CopyArrayTemps.append(C->copy_array_temps().begin(),
                          C->copy_array_temps().end());
    CopyArrayElems.append(C->copy_array_elems().begin(),
                          C->copy_array_elems().end());
  }
  if (ParentDir.getDirectiveKind() == OMPD_simd ||
      (getLangOpts().OpenMPSimd &&
       isOpenMPSimdDirective(ParentDir.getDirectiveKind()))) {
    // For simd directive and simd-based directives in simd only mode, use the
    // following codegen:
    // int x = 0;
    // #pragma omp simd reduction(inscan, +: x)
    // for (..) {
    //   <first part>
    //   #pragma omp scan inclusive(x)
    //   <second part>
    //  }
    // is transformed to:
    // int x = 0;
    // for (..) {
    //   int x_priv = 0;
    //   <first part>
    //   x = x_priv + x;
    //   x_priv = x;
    //   <second part>
    // }
    // and
    // int x = 0;
    // #pragma omp simd reduction(inscan, +: x)
    // for (..) {
    //   <first part>
    //   #pragma omp scan exclusive(x)
    //   <second part>
    // }
    // to
    // int x = 0;
    // for (..) {
    //   int x_priv = 0;
    //   <second part>
    //   int temp = x;
    //   x = x_priv + x;
    //   x_priv = temp;
    //   <first part>
    // }
    llvm::BasicBlock *OMPScanReduce = createBasicBlock("omp.inscan.reduce");
    EmitBranch(IsInclusive
                   ? OMPScanReduce
                   : BreakContinueStack.back().ContinueBlock.getBlock());
    EmitBlock(OMPScanDispatch);
    {
      // New scope for correct construction/destruction of temp variables for
      // exclusive scan.
      LexicalScope Scope(*this, S.getSourceRange());
      EmitBranch(IsInclusive ? OMPBeforeScanBlock : OMPAfterScanBlock);
      EmitBlock(OMPScanReduce);
      if (!IsInclusive) {
        // Create temp var and copy LHS value to this temp value.
        // TMP = LHS;
        for (unsigned I = 0, E = CopyArrayElems.size(); I < E; ++I) {
          const Expr *PrivateExpr = Privates[I];
          const Expr *TempExpr = CopyArrayTemps[I];
          EmitAutoVarDecl(
              *cast<VarDecl>(cast<DeclRefExpr>(TempExpr)->getDecl()));
          LValue DestLVal = EmitLValue(TempExpr);
          LValue SrcLVal = EmitLValue(LHSs[I]);
          EmitOMPCopy(PrivateExpr->getType(), DestLVal.getAddress(),
                      SrcLVal.getAddress(),
                      cast<VarDecl>(cast<DeclRefExpr>(LHSs[I])->getDecl()),
                      cast<VarDecl>(cast<DeclRefExpr>(RHSs[I])->getDecl()),
                      CopyOps[I]);
        }
      }
      CGM.getOpenMPRuntime().emitReduction(
          *this, ParentDir.getEndLoc(), Privates, LHSs, RHSs, ReductionOps,
          {/*WithNowait=*/true, /*SimpleReduction=*/true, OMPD_simd});
      for (unsigned I = 0, E = CopyArrayElems.size(); I < E; ++I) {
        const Expr *PrivateExpr = Privates[I];
        LValue DestLVal;
        LValue SrcLVal;
        if (IsInclusive) {
          DestLVal = EmitLValue(RHSs[I]);
          SrcLVal = EmitLValue(LHSs[I]);
        } else {
          const Expr *TempExpr = CopyArrayTemps[I];
          DestLVal = EmitLValue(RHSs[I]);
          SrcLVal = EmitLValue(TempExpr);
        }
        EmitOMPCopy(
            PrivateExpr->getType(), DestLVal.getAddress(), SrcLVal.getAddress(),
            cast<VarDecl>(cast<DeclRefExpr>(LHSs[I])->getDecl()),
            cast<VarDecl>(cast<DeclRefExpr>(RHSs[I])->getDecl()), CopyOps[I]);
      }
    }
    EmitBranch(IsInclusive ? OMPAfterScanBlock : OMPBeforeScanBlock);
    OMPScanExitBlock = IsInclusive
                           ? BreakContinueStack.back().ContinueBlock.getBlock()
                           : OMPScanReduce;
    EmitBlock(OMPAfterScanBlock);
    return;
  }
  if (!IsInclusive) {
    EmitBranch(BreakContinueStack.back().ContinueBlock.getBlock());
    EmitBlock(OMPScanExitBlock);
  }
  if (OMPFirstScanLoop) {
    // Emit buffer[i] = red; at the end of the input phase.
    const auto *IVExpr = cast<OMPLoopDirective>(ParentDir)
                             .getIterationVariable()
                             ->IgnoreParenImpCasts();
    LValue IdxLVal = EmitLValue(IVExpr);
    llvm::Value *IdxVal = EmitLoadOfScalar(IdxLVal, IVExpr->getExprLoc());
    IdxVal = Builder.CreateIntCast(IdxVal, SizeTy, /*isSigned=*/false);
    for (unsigned I = 0, E = CopyArrayElems.size(); I < E; ++I) {
      const Expr *PrivateExpr = Privates[I];
      const Expr *OrigExpr = Shareds[I];
      const Expr *CopyArrayElem = CopyArrayElems[I];
      OpaqueValueMapping IdxMapping(
          *this,
          cast<OpaqueValueExpr>(
              cast<ArraySubscriptExpr>(CopyArrayElem)->getIdx()),
          RValue::get(IdxVal));
      LValue DestLVal = EmitLValue(CopyArrayElem);
      LValue SrcLVal = EmitLValue(OrigExpr);
      EmitOMPCopy(
          PrivateExpr->getType(), DestLVal.getAddress(), SrcLVal.getAddress(),
          cast<VarDecl>(cast<DeclRefExpr>(LHSs[I])->getDecl()),
          cast<VarDecl>(cast<DeclRefExpr>(RHSs[I])->getDecl()), CopyOps[I]);
    }
  }
  EmitBranch(BreakContinueStack.back().ContinueBlock.getBlock());
  if (IsInclusive) {
    EmitBlock(OMPScanExitBlock);
    EmitBranch(BreakContinueStack.back().ContinueBlock.getBlock());
  }
  EmitBlock(OMPScanDispatch);
  if (!OMPFirstScanLoop) {
    // Emit red = buffer[i]; at the entrance to the scan phase.
    const auto *IVExpr = cast<OMPLoopDirective>(ParentDir)
                             .getIterationVariable()
                             ->IgnoreParenImpCasts();
    LValue IdxLVal = EmitLValue(IVExpr);
    llvm::Value *IdxVal = EmitLoadOfScalar(IdxLVal, IVExpr->getExprLoc());
    IdxVal = Builder.CreateIntCast(IdxVal, SizeTy, /*isSigned=*/false);
    llvm::BasicBlock *ExclusiveExitBB = nullptr;
    if (!IsInclusive) {
      llvm::BasicBlock *ContBB = createBasicBlock("omp.exclusive.dec");
      ExclusiveExitBB = createBasicBlock("omp.exclusive.copy.exit");
      llvm::Value *Cmp = Builder.CreateIsNull(IdxVal);
      Builder.CreateCondBr(Cmp, ExclusiveExitBB, ContBB);
      EmitBlock(ContBB);
      // Use idx - 1 iteration for exclusive scan.
      IdxVal = Builder.CreateNUWSub(IdxVal, llvm::ConstantInt::get(SizeTy, 1));
    }
    for (unsigned I = 0, E = CopyArrayElems.size(); I < E; ++I) {
      const Expr *PrivateExpr = Privates[I];
      const Expr *OrigExpr = Shareds[I];
      const Expr *CopyArrayElem = CopyArrayElems[I];
      OpaqueValueMapping IdxMapping(
          *this,
          cast<OpaqueValueExpr>(
              cast<ArraySubscriptExpr>(CopyArrayElem)->getIdx()),
          RValue::get(IdxVal));
      LValue SrcLVal = EmitLValue(CopyArrayElem);
      LValue DestLVal = EmitLValue(OrigExpr);
      EmitOMPCopy(
          PrivateExpr->getType(), DestLVal.getAddress(), SrcLVal.getAddress(),
          cast<VarDecl>(cast<DeclRefExpr>(LHSs[I])->getDecl()),
          cast<VarDecl>(cast<DeclRefExpr>(RHSs[I])->getDecl()), CopyOps[I]);
    }
    if (!IsInclusive) {
      EmitBlock(ExclusiveExitBB);
    }
  }
  EmitBranch((OMPFirstScanLoop == IsInclusive) ? OMPBeforeScanBlock
                                               : OMPAfterScanBlock);
  EmitBlock(OMPAfterScanBlock);
}

void CodeGenFunction::EmitOMPDistributeLoop(const OMPLoopDirective &S,
                                            const CodeGenLoopTy &CodeGenLoop,
                                            Expr *IncExpr) {
  // Emit the loop iteration variable.
  const auto *IVExpr = cast<DeclRefExpr>(S.getIterationVariable());
  const auto *IVDecl = cast<VarDecl>(IVExpr->getDecl());
  EmitVarDecl(*IVDecl);

  // Emit the iterations count variable.
  // If it is not a variable, Sema decided to calculate iterations count on each
  // iteration (e.g., it is foldable into a constant).
  if (const auto *LIExpr = dyn_cast<DeclRefExpr>(S.getLastIteration())) {
    EmitVarDecl(*cast<VarDecl>(LIExpr->getDecl()));
    // Emit calculation of the iterations count.
    EmitIgnoredExpr(S.getCalcLastIteration());
  }

  CGOpenMPRuntime &RT = CGM.getOpenMPRuntime();

  bool HasLastprivateClause = false;
  // Check pre-condition.
  {
    OMPLoopScope PreInitScope(*this, S);
    // Skip the entire loop if we don't meet the precondition.
    // If the condition constant folds and can be elided, avoid emitting the
    // whole loop.
    bool CondConstant;
    llvm::BasicBlock *ContBlock = nullptr;
    if (ConstantFoldsToSimpleInteger(S.getPreCond(), CondConstant)) {
      if (!CondConstant)
        return;
    } else {
      llvm::BasicBlock *ThenBlock = createBasicBlock("omp.precond.then");
      ContBlock = createBasicBlock("omp.precond.end");
      emitPreCond(*this, S, S.getPreCond(), ThenBlock, ContBlock,
                  getProfileCount(&S));
      EmitBlock(ThenBlock);
      incrementProfileCounter(&S);
    }

    emitAlignedClause(*this, S);
    // Emit 'then' code.
    {
      // Emit helper vars inits.

      LValue LB = EmitOMPHelperVar(
          *this, cast<DeclRefExpr>(
                     (isOpenMPLoopBoundSharingDirective(S.getDirectiveKind())
                          ? S.getCombinedLowerBoundVariable()
                          : S.getLowerBoundVariable())));
      LValue UB = EmitOMPHelperVar(
          *this, cast<DeclRefExpr>(
                     (isOpenMPLoopBoundSharingDirective(S.getDirectiveKind())
                          ? S.getCombinedUpperBoundVariable()
                          : S.getUpperBoundVariable())));
      LValue ST =
          EmitOMPHelperVar(*this, cast<DeclRefExpr>(S.getStrideVariable()));
      LValue IL =
          EmitOMPHelperVar(*this, cast<DeclRefExpr>(S.getIsLastIterVariable()));

      OMPPrivateScope LoopScope(*this);
      if (EmitOMPFirstprivateClause(S, LoopScope)) {
        // Emit implicit barrier to synchronize threads and avoid data races
        // on initialization of firstprivate variables and post-update of
        // lastprivate variables.
        CGM.getOpenMPRuntime().emitBarrierCall(
            *this, S.getBeginLoc(), OMPD_unknown, /*EmitChecks=*/false,
            /*ForceSimpleCall=*/true);
      }
      EmitOMPPrivateClause(S, LoopScope);
      if (isOpenMPSimdDirective(S.getDirectiveKind()) &&
          !isOpenMPParallelDirective(S.getDirectiveKind()) &&
          !isOpenMPTeamsDirective(S.getDirectiveKind()))
        EmitOMPReductionClauseInit(S, LoopScope);
      HasLastprivateClause = EmitOMPLastprivateClauseInit(S, LoopScope);
      EmitOMPPrivateLoopCounters(S, LoopScope);
      (void)LoopScope.Privatize();
      if (isOpenMPTargetExecutionDirective(S.getDirectiveKind()))
        CGM.getOpenMPRuntime().adjustTargetSpecificDataForLambdas(*this, S);

      // Detect the distribute schedule kind and chunk.
      llvm::Value *Chunk = nullptr;
      OpenMPDistScheduleClauseKind ScheduleKind = OMPC_DIST_SCHEDULE_unknown;
      if (const auto *C = S.getSingleClause<OMPDistScheduleClause>()) {
        ScheduleKind = C->getDistScheduleKind();
        if (const Expr *Ch = C->getChunkSize()) {
          Chunk = EmitScalarExpr(Ch);
          Chunk = EmitScalarConversion(Chunk, Ch->getType(),
                                       S.getIterationVariable()->getType(),
                                       S.getBeginLoc());
        }
      } else {
        // Default behaviour for dist_schedule clause.
        CGM.getOpenMPRuntime().getDefaultDistScheduleAndChunk(
            *this, S, ScheduleKind, Chunk);
      }
      const unsigned IVSize = getContext().getTypeSize(IVExpr->getType());
      const bool IVSigned = IVExpr->getType()->hasSignedIntegerRepresentation();

      // OpenMP [2.10.8, distribute Construct, Description]
      // If dist_schedule is specified, kind must be static. If specified,
      // iterations are divided into chunks of size chunk_size, chunks are
      // assigned to the teams of the league in a round-robin fashion in the
      // order of the team number. When no chunk_size is specified, the
      // iteration space is divided into chunks that are approximately equal
      // in size, and at most one chunk is distributed to each team of the
      // league. The size of the chunks is unspecified in this case.
      bool StaticChunked =
          RT.isStaticChunked(ScheduleKind, /* Chunked */ Chunk != nullptr) &&
          isOpenMPLoopBoundSharingDirective(S.getDirectiveKind());
      if (RT.isStaticNonchunked(ScheduleKind,
                                /* Chunked */ Chunk != nullptr) ||
          StaticChunked) {
        CGOpenMPRuntime::StaticRTInput StaticInit(
            IVSize, IVSigned, /* Ordered = */ false, IL.getAddress(),
            LB.getAddress(), UB.getAddress(), ST.getAddress(),
            StaticChunked ? Chunk : nullptr);
        RT.emitDistributeStaticInit(*this, S.getBeginLoc(), ScheduleKind,
                                    StaticInit);
        JumpDest LoopExit =
            getJumpDestInCurrentScope(createBasicBlock("omp.loop.exit"));
        // UB = min(UB, GlobalUB);
        EmitIgnoredExpr(isOpenMPLoopBoundSharingDirective(S.getDirectiveKind())
                            ? S.getCombinedEnsureUpperBound()
                            : S.getEnsureUpperBound());
        // IV = LB;
        EmitIgnoredExpr(isOpenMPLoopBoundSharingDirective(S.getDirectiveKind())
                            ? S.getCombinedInit()
                            : S.getInit());

        const Expr *Cond =
            isOpenMPLoopBoundSharingDirective(S.getDirectiveKind())
                ? S.getCombinedCond()
                : S.getCond();

        if (StaticChunked)
          Cond = S.getCombinedDistCond();

        // For static unchunked schedules generate:
        //
        //  1. For distribute alone, codegen
        //    while (idx <= UB) {
        //      BODY;
        //      ++idx;
        //    }
        //
        //  2. When combined with 'for' (e.g. as in 'distribute parallel for')
        //    while (idx <= UB) {
        //      <CodeGen rest of pragma>(LB, UB);
        //      idx += ST;
        //    }
        //
        // For static chunk one schedule generate:
        //
        // while (IV <= GlobalUB) {
        //   <CodeGen rest of pragma>(LB, UB);
        //   LB += ST;
        //   UB += ST;
        //   UB = min(UB, GlobalUB);
        //   IV = LB;
        // }
        //
        emitCommonSimdLoop(
            *this, S,
            [&S](CodeGenFunction &CGF, PrePostActionTy &) {
              if (isOpenMPSimdDirective(S.getDirectiveKind()))
                CGF.EmitOMPSimdInit(S);
            },
            [&S, &LoopScope, Cond, IncExpr, LoopExit, &CodeGenLoop,
             StaticChunked](CodeGenFunction &CGF, PrePostActionTy &) {
              CGF.EmitOMPInnerLoop(
                  S, LoopScope.requiresCleanups(), Cond, IncExpr,
                  [&S, LoopExit, &CodeGenLoop](CodeGenFunction &CGF) {
                    CodeGenLoop(CGF, S, LoopExit);
                  },
                  [&S, StaticChunked](CodeGenFunction &CGF) {
                    if (StaticChunked) {
                      CGF.EmitIgnoredExpr(S.getCombinedNextLowerBound());
                      CGF.EmitIgnoredExpr(S.getCombinedNextUpperBound());
                      CGF.EmitIgnoredExpr(S.getCombinedEnsureUpperBound());
                      CGF.EmitIgnoredExpr(S.getCombinedInit());
                    }
                  });
            });
        EmitBlock(LoopExit.getBlock());
        // Tell the runtime we are done.
        RT.emitForStaticFinish(*this, S.getEndLoc(), OMPD_distribute);
      } else {
        // Emit the outer loop, which requests its work chunk [LB..UB] from
        // runtime and runs the inner loop to process it.
        const OMPLoopArguments LoopArguments = {
            LB.getAddress(), UB.getAddress(), ST.getAddress(), IL.getAddress(),
            Chunk};
        EmitOMPDistributeOuterLoop(ScheduleKind, S, LoopScope, LoopArguments,
                                   CodeGenLoop);
      }
      if (isOpenMPSimdDirective(S.getDirectiveKind())) {
        EmitOMPSimdFinal(S, [IL, &S](CodeGenFunction &CGF) {
          return CGF.Builder.CreateIsNotNull(
              CGF.EmitLoadOfScalar(IL, S.getBeginLoc()));
        });
      }
      if (isOpenMPSimdDirective(S.getDirectiveKind()) &&
          !isOpenMPParallelDirective(S.getDirectiveKind()) &&
          !isOpenMPTeamsDirective(S.getDirectiveKind())) {
        EmitOMPReductionClauseFinal(S, OMPD_simd);
        // Emit post-update of the reduction variables if IsLastIter != 0.
        emitPostUpdateForReductionClause(
            *this, S, [IL, &S](CodeGenFunction &CGF) {
              return CGF.Builder.CreateIsNotNull(
                  CGF.EmitLoadOfScalar(IL, S.getBeginLoc()));
            });
      }
      // Emit final copy of the lastprivate variables if IsLastIter != 0.
      if (HasLastprivateClause) {
        EmitOMPLastprivateClauseFinal(
            S, /*NoFinals=*/false,
            Builder.CreateIsNotNull(EmitLoadOfScalar(IL, S.getBeginLoc())));
      }
    }

    // We're now done with the loop, so jump to the continuation block.
    if (ContBlock) {
      EmitBranch(ContBlock);
      EmitBlock(ContBlock, true);
    }
  }
}

void CodeGenFunction::EmitOMPDistributeDirective(
    const OMPDistributeDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitOMPLoopBodyWithStopPoint, S.getInc());
  };
  OMPLexicalScope Scope(*this, S, OMPD_unknown);
  CGM.getOpenMPRuntime().emitInlinedDirective(*this, OMPD_distribute, CodeGen);
}

static llvm::Function *emitOutlinedOrderedFunction(CodeGenModule &CGM,
                                                   const CapturedStmt *S,
                                                   SourceLocation Loc) {
  CodeGenFunction CGF(CGM, /*suppressNewContext=*/true);
  CodeGenFunction::CGCapturedStmtInfo CapStmtInfo;
  CGF.CapturedStmtInfo = &CapStmtInfo;
  llvm::Function *Fn = CGF.GenerateOpenMPCapturedStmtFunction(*S, Loc);
  Fn->setDoesNotRecurse();
  return Fn;
}

template <typename T>
static void emitRestoreIP(CodeGenFunction &CGF, const T *C,
                          llvm::OpenMPIRBuilder::InsertPointTy AllocaIP,
                          llvm::OpenMPIRBuilder &OMPBuilder) {

  unsigned NumLoops = C->getNumLoops();
  QualType Int64Ty = CGF.CGM.getContext().getIntTypeForBitwidth(
      /*DestWidth=*/64, /*Signed=*/1);
  llvm::SmallVector<llvm::Value *> StoreValues;
  for (unsigned I = 0; I < NumLoops; I++) {
    const Expr *CounterVal = C->getLoopData(I);
    assert(CounterVal);
    llvm::Value *StoreValue = CGF.EmitScalarConversion(
        CGF.EmitScalarExpr(CounterVal), CounterVal->getType(), Int64Ty,
        CounterVal->getExprLoc());
    StoreValues.emplace_back(StoreValue);
  }
  OMPDoacrossKind<T> ODK;
  bool IsDependSource = ODK.isSource(C);
  CGF.Builder.restoreIP(
      OMPBuilder.createOrderedDepend(CGF.Builder, AllocaIP, NumLoops,
                                     StoreValues, ".cnt.addr", IsDependSource));
}

void CodeGenFunction::EmitOMPOrderedDirective(const OMPOrderedDirective &S) {
  if (CGM.getLangOpts().OpenMPIRBuilder) {
    llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
    using InsertPointTy = llvm::OpenMPIRBuilder::InsertPointTy;

    if (S.hasClausesOfKind<OMPDependClause>() ||
        S.hasClausesOfKind<OMPDoacrossClause>()) {
      // The ordered directive with depend clause.
      assert(!S.hasAssociatedStmt() && "No associated statement must be in "
                                       "ordered depend|doacross construct.");
      InsertPointTy AllocaIP(AllocaInsertPt->getParent(),
                             AllocaInsertPt->getIterator());
      for (const auto *DC : S.getClausesOfKind<OMPDependClause>())
        emitRestoreIP(*this, DC, AllocaIP, OMPBuilder);
      for (const auto *DC : S.getClausesOfKind<OMPDoacrossClause>())
        emitRestoreIP(*this, DC, AllocaIP, OMPBuilder);
    } else {
      // The ordered directive with threads or simd clause, or without clause.
      // Without clause, it behaves as if the threads clause is specified.
      const auto *C = S.getSingleClause<OMPSIMDClause>();

      auto FiniCB = [this](InsertPointTy IP) {
        OMPBuilderCBHelpers::FinalizeOMPRegion(*this, IP);
      };

      auto BodyGenCB = [&S, C, this](InsertPointTy AllocaIP,
                                     InsertPointTy CodeGenIP) {
        Builder.restoreIP(CodeGenIP);

        const CapturedStmt *CS = S.getInnermostCapturedStmt();
        if (C) {
          llvm::BasicBlock *FiniBB = splitBBWithSuffix(
              Builder, /*CreateBranch=*/false, ".ordered.after");
          llvm::SmallVector<llvm::Value *, 16> CapturedVars;
          GenerateOpenMPCapturedVars(*CS, CapturedVars);
          llvm::Function *OutlinedFn =
              emitOutlinedOrderedFunction(CGM, CS, S.getBeginLoc());
          assert(S.getBeginLoc().isValid() &&
                 "Outlined function call location must be valid.");
          ApplyDebugLocation::CreateDefaultArtificial(*this, S.getBeginLoc());
          OMPBuilderCBHelpers::EmitCaptureStmt(*this, CodeGenIP, *FiniBB,
                                               OutlinedFn, CapturedVars);
        } else {
          OMPBuilderCBHelpers::EmitOMPInlinedRegionBody(
              *this, CS->getCapturedStmt(), AllocaIP, CodeGenIP, "ordered");
        }
      };

      OMPLexicalScope Scope(*this, S, OMPD_unknown);
      Builder.restoreIP(
          OMPBuilder.createOrderedThreadsSimd(Builder, BodyGenCB, FiniCB, !C));
    }
    return;
  }

  if (S.hasClausesOfKind<OMPDependClause>()) {
    assert(!S.hasAssociatedStmt() &&
           "No associated statement must be in ordered depend construct.");
    for (const auto *DC : S.getClausesOfKind<OMPDependClause>())
      CGM.getOpenMPRuntime().emitDoacrossOrdered(*this, DC);
    return;
  }
  if (S.hasClausesOfKind<OMPDoacrossClause>()) {
    assert(!S.hasAssociatedStmt() &&
           "No associated statement must be in ordered doacross construct.");
    for (const auto *DC : S.getClausesOfKind<OMPDoacrossClause>())
      CGM.getOpenMPRuntime().emitDoacrossOrdered(*this, DC);
    return;
  }
  const auto *C = S.getSingleClause<OMPSIMDClause>();
  auto &&CodeGen = [&S, C, this](CodeGenFunction &CGF,
                                 PrePostActionTy &Action) {
    const CapturedStmt *CS = S.getInnermostCapturedStmt();
    if (C) {
      llvm::SmallVector<llvm::Value *, 16> CapturedVars;
      CGF.GenerateOpenMPCapturedVars(*CS, CapturedVars);
      llvm::Function *OutlinedFn =
          emitOutlinedOrderedFunction(CGM, CS, S.getBeginLoc());
      CGM.getOpenMPRuntime().emitOutlinedFunctionCall(CGF, S.getBeginLoc(),
                                                      OutlinedFn, CapturedVars);
    } else {
      Action.Enter(CGF);
      CGF.EmitStmt(CS->getCapturedStmt());
    }
  };
  OMPLexicalScope Scope(*this, S, OMPD_unknown);
  CGM.getOpenMPRuntime().emitOrderedRegion(*this, CodeGen, S.getBeginLoc(), !C);
}

static llvm::Value *convertToScalarValue(CodeGenFunction &CGF, RValue Val,
                                         QualType SrcType, QualType DestType,
                                         SourceLocation Loc) {
  assert(CGF.hasScalarEvaluationKind(DestType) &&
         "DestType must have scalar evaluation kind.");
  assert(!Val.isAggregate() && "Must be a scalar or complex.");
  return Val.isScalar() ? CGF.EmitScalarConversion(Val.getScalarVal(), SrcType,
                                                   DestType, Loc)
                        : CGF.EmitComplexToScalarConversion(
                              Val.getComplexVal(), SrcType, DestType, Loc);
}

static CodeGenFunction::ComplexPairTy
convertToComplexValue(CodeGenFunction &CGF, RValue Val, QualType SrcType,
                      QualType DestType, SourceLocation Loc) {
  assert(CGF.getEvaluationKind(DestType) == TEK_Complex &&
         "DestType must have complex evaluation kind.");
  CodeGenFunction::ComplexPairTy ComplexVal;
  if (Val.isScalar()) {
    // Convert the input element to the element type of the complex.
    QualType DestElementType =
        DestType->castAs<ComplexType>()->getElementType();
    llvm::Value *ScalarVal = CGF.EmitScalarConversion(
        Val.getScalarVal(), SrcType, DestElementType, Loc);
    ComplexVal = CodeGenFunction::ComplexPairTy(
        ScalarVal, llvm::Constant::getNullValue(ScalarVal->getType()));
  } else {
    assert(Val.isComplex() && "Must be a scalar or complex.");
    QualType SrcElementType = SrcType->castAs<ComplexType>()->getElementType();
    QualType DestElementType =
        DestType->castAs<ComplexType>()->getElementType();
    ComplexVal.first = CGF.EmitScalarConversion(
        Val.getComplexVal().first, SrcElementType, DestElementType, Loc);
    ComplexVal.second = CGF.EmitScalarConversion(
        Val.getComplexVal().second, SrcElementType, DestElementType, Loc);
  }
  return ComplexVal;
}

static void emitSimpleAtomicStore(CodeGenFunction &CGF, llvm::AtomicOrdering AO,
                                  LValue LVal, RValue RVal) {
  if (LVal.isGlobalReg())
    CGF.EmitStoreThroughGlobalRegLValue(RVal, LVal);
  else
    CGF.EmitAtomicStore(RVal, LVal, AO, LVal.isVolatile(), /*isInit=*/false);
}

static RValue emitSimpleAtomicLoad(CodeGenFunction &CGF,
                                   llvm::AtomicOrdering AO, LValue LVal,
                                   SourceLocation Loc) {
  if (LVal.isGlobalReg())
    return CGF.EmitLoadOfLValue(LVal, Loc);
  return CGF.EmitAtomicLoad(
      LVal, Loc, llvm::AtomicCmpXchgInst::getStrongestFailureOrdering(AO),
      LVal.isVolatile());
}

void CodeGenFunction::emitOMPSimpleStore(LValue LVal, RValue RVal,
                                         QualType RValTy, SourceLocation Loc) {
  switch (getEvaluationKind(LVal.getType())) {
  case TEK_Scalar:
    EmitStoreThroughLValue(RValue::get(convertToScalarValue(
                               *this, RVal, RValTy, LVal.getType(), Loc)),
                           LVal);
    break;
  case TEK_Complex:
    EmitStoreOfComplex(
        convertToComplexValue(*this, RVal, RValTy, LVal.getType(), Loc), LVal,
        /*isInit=*/false);
    break;
  case TEK_Aggregate:
    llvm_unreachable("Must be a scalar or complex.");
  }
}

static void emitOMPAtomicReadExpr(CodeGenFunction &CGF, llvm::AtomicOrdering AO,
                                  const Expr *X, const Expr *V,
                                  SourceLocation Loc) {
  // v = x;
  assert(V->isLValue() && "V of 'omp atomic read' is not lvalue");
  assert(X->isLValue() && "X of 'omp atomic read' is not lvalue");
  LValue XLValue = CGF.EmitLValue(X);
  LValue VLValue = CGF.EmitLValue(V);
  RValue Res = emitSimpleAtomicLoad(CGF, AO, XLValue, Loc);
  // OpenMP, 2.17.7, atomic Construct
  // If the read or capture clause is specified and the acquire, acq_rel, or
  // seq_cst clause is specified then the strong flush on exit from the atomic
  // operation is also an acquire flush.
  switch (AO) {
  case llvm::AtomicOrdering::Acquire:
  case llvm::AtomicOrdering::AcquireRelease:
  case llvm::AtomicOrdering::SequentiallyConsistent:
    CGF.CGM.getOpenMPRuntime().emitFlush(CGF, std::nullopt, Loc,
                                         llvm::AtomicOrdering::Acquire);
    break;
  case llvm::AtomicOrdering::Monotonic:
  case llvm::AtomicOrdering::Release:
    break;
  case llvm::AtomicOrdering::NotAtomic:
  case llvm::AtomicOrdering::Unordered:
    llvm_unreachable("Unexpected ordering.");
  }
  CGF.emitOMPSimpleStore(VLValue, Res, X->getType().getNonReferenceType(), Loc);
  CGF.CGM.getOpenMPRuntime().checkAndEmitLastprivateConditional(CGF, V);
}

static void emitOMPAtomicWriteExpr(CodeGenFunction &CGF,
                                   llvm::AtomicOrdering AO, const Expr *X,
                                   const Expr *E, SourceLocation Loc) {
  // x = expr;
  assert(X->isLValue() && "X of 'omp atomic write' is not lvalue");
  emitSimpleAtomicStore(CGF, AO, CGF.EmitLValue(X), CGF.EmitAnyExpr(E));
  CGF.CGM.getOpenMPRuntime().checkAndEmitLastprivateConditional(CGF, X);
  // OpenMP, 2.17.7, atomic Construct
  // If the write, update, or capture clause is specified and the release,
  // acq_rel, or seq_cst clause is specified then the strong flush on entry to
  // the atomic operation is also a release flush.
  switch (AO) {
  case llvm::AtomicOrdering::Release:
  case llvm::AtomicOrdering::AcquireRelease:
  case llvm::AtomicOrdering::SequentiallyConsistent:
    CGF.CGM.getOpenMPRuntime().emitFlush(CGF, std::nullopt, Loc,
                                         llvm::AtomicOrdering::Release);
    break;
  case llvm::AtomicOrdering::Acquire:
  case llvm::AtomicOrdering::Monotonic:
    break;
  case llvm::AtomicOrdering::NotAtomic:
  case llvm::AtomicOrdering::Unordered:
    llvm_unreachable("Unexpected ordering.");
  }
}

static std::pair<bool, RValue> emitOMPAtomicRMW(CodeGenFunction &CGF, LValue X,
                                                RValue Update,
                                                BinaryOperatorKind BO,
                                                llvm::AtomicOrdering AO,
                                                bool IsXLHSInRHSPart) {
  ASTContext &Context = CGF.getContext();
  // Allow atomicrmw only if 'x' and 'update' are integer values, lvalue for 'x'
  // expression is simple and atomic is allowed for the given type for the
  // target platform.
  if (BO == BO_Comma || !Update.isScalar() || !X.isSimple() ||
      (!isa<llvm::ConstantInt>(Update.getScalarVal()) &&
       (Update.getScalarVal()->getType() != X.getAddress().getElementType())) ||
      !Context.getTargetInfo().hasBuiltinAtomic(
          Context.getTypeSize(X.getType()), Context.toBits(X.getAlignment())))
    return std::make_pair(false, RValue::get(nullptr));

  auto &&CheckAtomicSupport = [&CGF](llvm::Type *T, BinaryOperatorKind BO) {
    if (T->isIntegerTy())
      return true;

    if (T->isFloatingPointTy() && (BO == BO_Add || BO == BO_Sub))
      return llvm::isPowerOf2_64(CGF.CGM.getDataLayout().getTypeStoreSize(T));

    return false;
  };

  if (!CheckAtomicSupport(Update.getScalarVal()->getType(), BO) ||
      !CheckAtomicSupport(X.getAddress().getElementType(), BO))
    return std::make_pair(false, RValue::get(nullptr));

  bool IsInteger = X.getAddress().getElementType()->isIntegerTy();
  llvm::AtomicRMWInst::BinOp RMWOp;
  switch (BO) {
  case BO_Add:
    RMWOp = IsInteger ? llvm::AtomicRMWInst::Add : llvm::AtomicRMWInst::FAdd;
    break;
  case BO_Sub:
    if (!IsXLHSInRHSPart)
      return std::make_pair(false, RValue::get(nullptr));
    RMWOp = IsInteger ? llvm::AtomicRMWInst::Sub : llvm::AtomicRMWInst::FSub;
    break;
  case BO_And:
    RMWOp = llvm::AtomicRMWInst::And;
    break;
  case BO_Or:
    RMWOp = llvm::AtomicRMWInst::Or;
    break;
  case BO_Xor:
    RMWOp = llvm::AtomicRMWInst::Xor;
    break;
  case BO_LT:
    if (IsInteger)
      RMWOp = X.getType()->hasSignedIntegerRepresentation()
                  ? (IsXLHSInRHSPart ? llvm::AtomicRMWInst::Min
                                     : llvm::AtomicRMWInst::Max)
                  : (IsXLHSInRHSPart ? llvm::AtomicRMWInst::UMin
                                     : llvm::AtomicRMWInst::UMax);
    else
      RMWOp = IsXLHSInRHSPart ? llvm::AtomicRMWInst::FMin
                              : llvm::AtomicRMWInst::FMax;
    break;
  case BO_GT:
    if (IsInteger)
      RMWOp = X.getType()->hasSignedIntegerRepresentation()
                  ? (IsXLHSInRHSPart ? llvm::AtomicRMWInst::Max
                                     : llvm::AtomicRMWInst::Min)
                  : (IsXLHSInRHSPart ? llvm::AtomicRMWInst::UMax
                                     : llvm::AtomicRMWInst::UMin);
    else
      RMWOp = IsXLHSInRHSPart ? llvm::AtomicRMWInst::FMax
                              : llvm::AtomicRMWInst::FMin;
    break;
  case BO_Assign:
    RMWOp = llvm::AtomicRMWInst::Xchg;
    break;
  case BO_Mul:
  case BO_Div:
  case BO_Rem:
  case BO_Shl:
  case BO_Shr:
  case BO_LAnd:
  case BO_LOr:
    return std::make_pair(false, RValue::get(nullptr));
  case BO_PtrMemD:
  case BO_PtrMemI:
  case BO_LE:
  case BO_GE:
  case BO_EQ:
  case BO_NE:
  case BO_Cmp:
  case BO_AddAssign:
  case BO_SubAssign:
  case BO_AndAssign:
  case BO_OrAssign:
  case BO_XorAssign:
  case BO_MulAssign:
  case BO_DivAssign:
  case BO_RemAssign:
  case BO_ShlAssign:
  case BO_ShrAssign:
  case BO_Comma:
    llvm_unreachable("Unsupported atomic update operation");
  }
  llvm::Value *UpdateVal = Update.getScalarVal();
  if (auto *IC = dyn_cast<llvm::ConstantInt>(UpdateVal)) {
    if (IsInteger)
      UpdateVal = CGF.Builder.CreateIntCast(
          IC, X.getAddress().getElementType(),
          X.getType()->hasSignedIntegerRepresentation());
    else
      UpdateVal = CGF.Builder.CreateCast(llvm::Instruction::CastOps::UIToFP, IC,
                                         X.getAddress().getElementType());
  }
  llvm::Value *Res =
      CGF.Builder.CreateAtomicRMW(RMWOp, X.getAddress(), UpdateVal, AO);
  return std::make_pair(true, RValue::get(Res));
}

std::pair<bool, RValue> CodeGenFunction::EmitOMPAtomicSimpleUpdateExpr(
    LValue X, RValue E, BinaryOperatorKind BO, bool IsXLHSInRHSPart,
    llvm::AtomicOrdering AO, SourceLocation Loc,
    const llvm::function_ref<RValue(RValue)> CommonGen) {
  // Update expressions are allowed to have the following forms:
  // x binop= expr; -> xrval + expr;
  // x++, ++x -> xrval + 1;
  // x--, --x -> xrval - 1;
  // x = x binop expr; -> xrval binop expr
  // x = expr Op x; - > expr binop xrval;
  auto Res = emitOMPAtomicRMW(*this, X, E, BO, AO, IsXLHSInRHSPart);
  if (!Res.first) {
    if (X.isGlobalReg()) {
      // Emit an update expression: 'xrval' binop 'expr' or 'expr' binop
      // 'xrval'.
      EmitStoreThroughLValue(CommonGen(EmitLoadOfLValue(X, Loc)), X);
    } else {
      // Perform compare-and-swap procedure.
      EmitAtomicUpdate(X, AO, CommonGen, X.getType().isVolatileQualified());
    }
  }
  return Res;
}

static void emitOMPAtomicUpdateExpr(CodeGenFunction &CGF,
                                    llvm::AtomicOrdering AO, const Expr *X,
                                    const Expr *E, const Expr *UE,
                                    bool IsXLHSInRHSPart, SourceLocation Loc) {
  assert(isa<BinaryOperator>(UE->IgnoreImpCasts()) &&
         "Update expr in 'atomic update' must be a binary operator.");
  const auto *BOUE = cast<BinaryOperator>(UE->IgnoreImpCasts());
  // Update expressions are allowed to have the following forms:
  // x binop= expr; -> xrval + expr;
  // x++, ++x -> xrval + 1;
  // x--, --x -> xrval - 1;
  // x = x binop expr; -> xrval binop expr
  // x = expr Op x; - > expr binop xrval;
  assert(X->isLValue() && "X of 'omp atomic update' is not lvalue");
  LValue XLValue = CGF.EmitLValue(X);
  RValue ExprRValue = CGF.EmitAnyExpr(E);
  const auto *LHS = cast<OpaqueValueExpr>(BOUE->getLHS()->IgnoreImpCasts());
  const auto *RHS = cast<OpaqueValueExpr>(BOUE->getRHS()->IgnoreImpCasts());
  const OpaqueValueExpr *XRValExpr = IsXLHSInRHSPart ? LHS : RHS;
  const OpaqueValueExpr *ERValExpr = IsXLHSInRHSPart ? RHS : LHS;
  auto &&Gen = [&CGF, UE, ExprRValue, XRValExpr, ERValExpr](RValue XRValue) {
    CodeGenFunction::OpaqueValueMapping MapExpr(CGF, ERValExpr, ExprRValue);
    CodeGenFunction::OpaqueValueMapping MapX(CGF, XRValExpr, XRValue);
    return CGF.EmitAnyExpr(UE);
  };
  (void)CGF.EmitOMPAtomicSimpleUpdateExpr(
      XLValue, ExprRValue, BOUE->getOpcode(), IsXLHSInRHSPart, AO, Loc, Gen);
  CGF.CGM.getOpenMPRuntime().checkAndEmitLastprivateConditional(CGF, X);
  // OpenMP, 2.17.7, atomic Construct
  // If the write, update, or capture clause is specified and the release,
  // acq_rel, or seq_cst clause is specified then the strong flush on entry to
  // the atomic operation is also a release flush.
  switch (AO) {
  case llvm::AtomicOrdering::Release:
  case llvm::AtomicOrdering::AcquireRelease:
  case llvm::AtomicOrdering::SequentiallyConsistent:
    CGF.CGM.getOpenMPRuntime().emitFlush(CGF, std::nullopt, Loc,
                                         llvm::AtomicOrdering::Release);
    break;
  case llvm::AtomicOrdering::Acquire:
  case llvm::AtomicOrdering::Monotonic:
    break;
  case llvm::AtomicOrdering::NotAtomic:
  case llvm::AtomicOrdering::Unordered:
    llvm_unreachable("Unexpected ordering.");
  }
}

static RValue convertToType(CodeGenFunction &CGF, RValue Value,
                            QualType SourceType, QualType ResType,
                            SourceLocation Loc) {
  switch (CGF.getEvaluationKind(ResType)) {
  case TEK_Scalar:
    return RValue::get(
        convertToScalarValue(CGF, Value, SourceType, ResType, Loc));
  case TEK_Complex: {
    auto Res = convertToComplexValue(CGF, Value, SourceType, ResType, Loc);
    return RValue::getComplex(Res.first, Res.second);
  }
  case TEK_Aggregate:
    break;
  }
  llvm_unreachable("Must be a scalar or complex.");
}

static void emitOMPAtomicCaptureExpr(CodeGenFunction &CGF,
                                     llvm::AtomicOrdering AO,
                                     bool IsPostfixUpdate, const Expr *V,
                                     const Expr *X, const Expr *E,
                                     const Expr *UE, bool IsXLHSInRHSPart,
                                     SourceLocation Loc) {
  assert(X->isLValue() && "X of 'omp atomic capture' is not lvalue");
  assert(V->isLValue() && "V of 'omp atomic capture' is not lvalue");
  RValue NewVVal;
  LValue VLValue = CGF.EmitLValue(V);
  LValue XLValue = CGF.EmitLValue(X);
  RValue ExprRValue = CGF.EmitAnyExpr(E);
  QualType NewVValType;
  if (UE) {
    // 'x' is updated with some additional value.
    assert(isa<BinaryOperator>(UE->IgnoreImpCasts()) &&
           "Update expr in 'atomic capture' must be a binary operator.");
    const auto *BOUE = cast<BinaryOperator>(UE->IgnoreImpCasts());
    // Update expressions are allowed to have the following forms:
    // x binop= expr; -> xrval + expr;
    // x++, ++x -> xrval + 1;
    // x--, --x -> xrval - 1;
    // x = x binop expr; -> xrval binop expr
    // x = expr Op x; - > expr binop xrval;
    const auto *LHS = cast<OpaqueValueExpr>(BOUE->getLHS()->IgnoreImpCasts());
    const auto *RHS = cast<OpaqueValueExpr>(BOUE->getRHS()->IgnoreImpCasts());
    const OpaqueValueExpr *XRValExpr = IsXLHSInRHSPart ? LHS : RHS;
    NewVValType = XRValExpr->getType();
    const OpaqueValueExpr *ERValExpr = IsXLHSInRHSPart ? RHS : LHS;
    auto &&Gen = [&CGF, &NewVVal, UE, ExprRValue, XRValExpr, ERValExpr,
                  IsPostfixUpdate](RValue XRValue) {
      CodeGenFunction::OpaqueValueMapping MapExpr(CGF, ERValExpr, ExprRValue);
      CodeGenFunction::OpaqueValueMapping MapX(CGF, XRValExpr, XRValue);
      RValue Res = CGF.EmitAnyExpr(UE);
      NewVVal = IsPostfixUpdate ? XRValue : Res;
      return Res;
    };
    auto Res = CGF.EmitOMPAtomicSimpleUpdateExpr(
        XLValue, ExprRValue, BOUE->getOpcode(), IsXLHSInRHSPart, AO, Loc, Gen);
    CGF.CGM.getOpenMPRuntime().checkAndEmitLastprivateConditional(CGF, X);
    if (Res.first) {
      // 'atomicrmw' instruction was generated.
      if (IsPostfixUpdate) {
        // Use old value from 'atomicrmw'.
        NewVVal = Res.second;
      } else {
        // 'atomicrmw' does not provide new value, so evaluate it using old
        // value of 'x'.
        CodeGenFunction::OpaqueValueMapping MapExpr(CGF, ERValExpr, ExprRValue);
        CodeGenFunction::OpaqueValueMapping MapX(CGF, XRValExpr, Res.second);
        NewVVal = CGF.EmitAnyExpr(UE);
      }
    }
  } else {
    // 'x' is simply rewritten with some 'expr'.
    NewVValType = X->getType().getNonReferenceType();
    ExprRValue = convertToType(CGF, ExprRValue, E->getType(),
                               X->getType().getNonReferenceType(), Loc);
    auto &&Gen = [&NewVVal, ExprRValue](RValue XRValue) {
      NewVVal = XRValue;
      return ExprRValue;
    };
    // Try to perform atomicrmw xchg, otherwise simple exchange.
    auto Res = CGF.EmitOMPAtomicSimpleUpdateExpr(
        XLValue, ExprRValue, /*BO=*/BO_Assign, /*IsXLHSInRHSPart=*/false, AO,
        Loc, Gen);
    CGF.CGM.getOpenMPRuntime().checkAndEmitLastprivateConditional(CGF, X);
    if (Res.first) {
      // 'atomicrmw' instruction was generated.
      NewVVal = IsPostfixUpdate ? Res.second : ExprRValue;
    }
  }
  // Emit post-update store to 'v' of old/new 'x' value.
  CGF.emitOMPSimpleStore(VLValue, NewVVal, NewVValType, Loc);
  CGF.CGM.getOpenMPRuntime().checkAndEmitLastprivateConditional(CGF, V);
  // OpenMP 5.1 removes the required flush for capture clause.
  if (CGF.CGM.getLangOpts().OpenMP < 51) {
    // OpenMP, 2.17.7, atomic Construct
    // If the write, update, or capture clause is specified and the release,
    // acq_rel, or seq_cst clause is specified then the strong flush on entry to
    // the atomic operation is also a release flush.
    // If the read or capture clause is specified and the acquire, acq_rel, or
    // seq_cst clause is specified then the strong flush on exit from the atomic
    // operation is also an acquire flush.
    switch (AO) {
    case llvm::AtomicOrdering::Release:
      CGF.CGM.getOpenMPRuntime().emitFlush(CGF, std::nullopt, Loc,
                                           llvm::AtomicOrdering::Release);
      break;
    case llvm::AtomicOrdering::Acquire:
      CGF.CGM.getOpenMPRuntime().emitFlush(CGF, std::nullopt, Loc,
                                           llvm::AtomicOrdering::Acquire);
      break;
    case llvm::AtomicOrdering::AcquireRelease:
    case llvm::AtomicOrdering::SequentiallyConsistent:
      CGF.CGM.getOpenMPRuntime().emitFlush(
          CGF, std::nullopt, Loc, llvm::AtomicOrdering::AcquireRelease);
      break;
    case llvm::AtomicOrdering::Monotonic:
      break;
    case llvm::AtomicOrdering::NotAtomic:
    case llvm::AtomicOrdering::Unordered:
      llvm_unreachable("Unexpected ordering.");
    }
  }
}

static void emitOMPAtomicCompareExpr(
    CodeGenFunction &CGF, llvm::AtomicOrdering AO, llvm::AtomicOrdering FailAO,
    const Expr *X, const Expr *V, const Expr *R, const Expr *E, const Expr *D,
    const Expr *CE, bool IsXBinopExpr, bool IsPostfixUpdate, bool IsFailOnly,
    SourceLocation Loc) {
  llvm::OpenMPIRBuilder &OMPBuilder =
      CGF.CGM.getOpenMPRuntime().getOMPBuilder();

  OMPAtomicCompareOp Op;
  assert(isa<BinaryOperator>(CE) && "CE is not a BinaryOperator");
  switch (cast<BinaryOperator>(CE)->getOpcode()) {
  case BO_EQ:
    Op = OMPAtomicCompareOp::EQ;
    break;
  case BO_LT:
    Op = OMPAtomicCompareOp::MIN;
    break;
  case BO_GT:
    Op = OMPAtomicCompareOp::MAX;
    break;
  default:
    llvm_unreachable("unsupported atomic compare binary operator");
  }

  LValue XLVal = CGF.EmitLValue(X);
  Address XAddr = XLVal.getAddress();

  auto EmitRValueWithCastIfNeeded = [&CGF, Loc](const Expr *X, const Expr *E) {
    if (X->getType() == E->getType())
      return CGF.EmitScalarExpr(E);
    const Expr *NewE = E->IgnoreImplicitAsWritten();
    llvm::Value *V = CGF.EmitScalarExpr(NewE);
    if (NewE->getType() == X->getType())
      return V;
    return CGF.EmitScalarConversion(V, NewE->getType(), X->getType(), Loc);
  };

  llvm::Value *EVal = EmitRValueWithCastIfNeeded(X, E);
  llvm::Value *DVal = D ? EmitRValueWithCastIfNeeded(X, D) : nullptr;
  if (auto *CI = dyn_cast<llvm::ConstantInt>(EVal))
    EVal = CGF.Builder.CreateIntCast(
        CI, XLVal.getAddress().getElementType(),
        E->getType()->hasSignedIntegerRepresentation());
  if (DVal)
    if (auto *CI = dyn_cast<llvm::ConstantInt>(DVal))
      DVal = CGF.Builder.CreateIntCast(
          CI, XLVal.getAddress().getElementType(),
          D->getType()->hasSignedIntegerRepresentation());

  llvm::OpenMPIRBuilder::AtomicOpValue XOpVal{
      XAddr.emitRawPointer(CGF), XAddr.getElementType(),
      X->getType()->hasSignedIntegerRepresentation(),
      X->getType().isVolatileQualified()};
  llvm::OpenMPIRBuilder::AtomicOpValue VOpVal, ROpVal;
  if (V) {
    LValue LV = CGF.EmitLValue(V);
    Address Addr = LV.getAddress();
    VOpVal = {Addr.emitRawPointer(CGF), Addr.getElementType(),
              V->getType()->hasSignedIntegerRepresentation(),
              V->getType().isVolatileQualified()};
  }
  if (R) {
    LValue LV = CGF.EmitLValue(R);
    Address Addr = LV.getAddress();
    ROpVal = {Addr.emitRawPointer(CGF), Addr.getElementType(),
              R->getType()->hasSignedIntegerRepresentation(),
              R->getType().isVolatileQualified()};
  }

  if (FailAO == llvm::AtomicOrdering::NotAtomic) {
    // fail clause was not mentionend on the
    // "#pragma omp atomic compare" construct.
    CGF.Builder.restoreIP(OMPBuilder.createAtomicCompare(
        CGF.Builder, XOpVal, VOpVal, ROpVal, EVal, DVal, AO, Op, IsXBinopExpr,
        IsPostfixUpdate, IsFailOnly));
  } else
    CGF.Builder.restoreIP(OMPBuilder.createAtomicCompare(
        CGF.Builder, XOpVal, VOpVal, ROpVal, EVal, DVal, AO, Op, IsXBinopExpr,
        IsPostfixUpdate, IsFailOnly, FailAO));
}

static void emitOMPAtomicExpr(CodeGenFunction &CGF, OpenMPClauseKind Kind,
                              llvm::AtomicOrdering AO,
                              llvm::AtomicOrdering FailAO, bool IsPostfixUpdate,
                              const Expr *X, const Expr *V, const Expr *R,
                              const Expr *E, const Expr *UE, const Expr *D,
                              const Expr *CE, bool IsXLHSInRHSPart,
                              bool IsFailOnly, SourceLocation Loc) {
  switch (Kind) {
  case OMPC_read:
    emitOMPAtomicReadExpr(CGF, AO, X, V, Loc);
    break;
  case OMPC_write:
    emitOMPAtomicWriteExpr(CGF, AO, X, E, Loc);
    break;
  case OMPC_unknown:
  case OMPC_update:
    emitOMPAtomicUpdateExpr(CGF, AO, X, E, UE, IsXLHSInRHSPart, Loc);
    break;
  case OMPC_capture:
    emitOMPAtomicCaptureExpr(CGF, AO, IsPostfixUpdate, V, X, E, UE,
                             IsXLHSInRHSPart, Loc);
    break;
  case OMPC_compare: {
    emitOMPAtomicCompareExpr(CGF, AO, FailAO, X, V, R, E, D, CE,
                             IsXLHSInRHSPart, IsPostfixUpdate, IsFailOnly, Loc);
    break;
  }
  default:
    llvm_unreachable("Clause is not allowed in 'omp atomic'.");
  }
}

void CodeGenFunction::EmitOMPAtomicDirective(const OMPAtomicDirective &S) {
  llvm::AtomicOrdering AO = llvm::AtomicOrdering::Monotonic;
  // Fail Memory Clause Ordering.
  llvm::AtomicOrdering FailAO = llvm::AtomicOrdering::NotAtomic;
  bool MemOrderingSpecified = false;
  if (S.getSingleClause<OMPSeqCstClause>()) {
    AO = llvm::AtomicOrdering::SequentiallyConsistent;
    MemOrderingSpecified = true;
  } else if (S.getSingleClause<OMPAcqRelClause>()) {
    AO = llvm::AtomicOrdering::AcquireRelease;
    MemOrderingSpecified = true;
  } else if (S.getSingleClause<OMPAcquireClause>()) {
    AO = llvm::AtomicOrdering::Acquire;
    MemOrderingSpecified = true;
  } else if (S.getSingleClause<OMPReleaseClause>()) {
    AO = llvm::AtomicOrdering::Release;
    MemOrderingSpecified = true;
  } else if (S.getSingleClause<OMPRelaxedClause>()) {
    AO = llvm::AtomicOrdering::Monotonic;
    MemOrderingSpecified = true;
  }
  llvm::SmallSet<OpenMPClauseKind, 2> KindsEncountered;
  OpenMPClauseKind Kind = OMPC_unknown;
  for (const OMPClause *C : S.clauses()) {
    // Find first clause (skip seq_cst|acq_rel|aqcuire|release|relaxed clause,
    // if it is first).
    OpenMPClauseKind K = C->getClauseKind();
    // TBD
    if (K == OMPC_weak)
      return;
    if (K == OMPC_seq_cst || K == OMPC_acq_rel || K == OMPC_acquire ||
        K == OMPC_release || K == OMPC_relaxed || K == OMPC_hint)
      continue;
    Kind = K;
    KindsEncountered.insert(K);
  }
  // We just need to correct Kind here. No need to set a bool saying it is
  // actually compare capture because we can tell from whether V and R are
  // nullptr.
  if (KindsEncountered.contains(OMPC_compare) &&
      KindsEncountered.contains(OMPC_capture))
    Kind = OMPC_compare;
  if (!MemOrderingSpecified) {
    llvm::AtomicOrdering DefaultOrder =
        CGM.getOpenMPRuntime().getDefaultMemoryOrdering();
    if (DefaultOrder == llvm::AtomicOrdering::Monotonic ||
        DefaultOrder == llvm::AtomicOrdering::SequentiallyConsistent ||
        (DefaultOrder == llvm::AtomicOrdering::AcquireRelease &&
         Kind == OMPC_capture)) {
      AO = DefaultOrder;
    } else if (DefaultOrder == llvm::AtomicOrdering::AcquireRelease) {
      if (Kind == OMPC_unknown || Kind == OMPC_update || Kind == OMPC_write) {
        AO = llvm::AtomicOrdering::Release;
      } else if (Kind == OMPC_read) {
        assert(Kind == OMPC_read && "Unexpected atomic kind.");
        AO = llvm::AtomicOrdering::Acquire;
      }
    }
  }

  if (KindsEncountered.contains(OMPC_compare) &&
      KindsEncountered.contains(OMPC_fail)) {
    Kind = OMPC_compare;
    const auto *FailClause = S.getSingleClause<OMPFailClause>();
    if (FailClause) {
      OpenMPClauseKind FailParameter = FailClause->getFailParameter();
      if (FailParameter == llvm::omp::OMPC_relaxed)
        FailAO = llvm::AtomicOrdering::Monotonic;
      else if (FailParameter == llvm::omp::OMPC_acquire)
        FailAO = llvm::AtomicOrdering::Acquire;
      else if (FailParameter == llvm::omp::OMPC_seq_cst)
        FailAO = llvm::AtomicOrdering::SequentiallyConsistent;
    }
  }

  LexicalScope Scope(*this, S.getSourceRange());
  EmitStopPoint(S.getAssociatedStmt());
  emitOMPAtomicExpr(*this, Kind, AO, FailAO, S.isPostfixUpdate(), S.getX(),
                    S.getV(), S.getR(), S.getExpr(), S.getUpdateExpr(),
                    S.getD(), S.getCondExpr(), S.isXLHSInRHSPart(),
                    S.isFailOnly(), S.getBeginLoc());
}

static void emitCommonOMPTargetDirective(CodeGenFunction &CGF,
                                         const OMPExecutableDirective &S,
                                         const RegionCodeGenTy &CodeGen) {
  assert(isOpenMPTargetExecutionDirective(S.getDirectiveKind()));
  CodeGenModule &CGM = CGF.CGM;

  // On device emit this construct as inlined code.
  if (CGM.getLangOpts().OpenMPIsTargetDevice) {
    OMPLexicalScope Scope(CGF, S, OMPD_target);
    CGM.getOpenMPRuntime().emitInlinedDirective(
        CGF, OMPD_target, [&S](CodeGenFunction &CGF, PrePostActionTy &) {
          CGF.EmitStmt(S.getInnermostCapturedStmt()->getCapturedStmt());
        });
    return;
  }

  auto LPCRegion = CGOpenMPRuntime::LastprivateConditionalRAII::disable(CGF, S);
  llvm::Function *Fn = nullptr;
  llvm::Constant *FnID = nullptr;

  const Expr *IfCond = nullptr;
  // Check for the at most one if clause associated with the target region.
  for (const auto *C : S.getClausesOfKind<OMPIfClause>()) {
    if (C->getNameModifier() == OMPD_unknown ||
        C->getNameModifier() == OMPD_target) {
      IfCond = C->getCondition();
      break;
    }
  }

  // Check if we have any device clause associated with the directive.
  llvm::PointerIntPair<const Expr *, 2, OpenMPDeviceClauseModifier> Device(
      nullptr, OMPC_DEVICE_unknown);
  if (auto *C = S.getSingleClause<OMPDeviceClause>())
    Device.setPointerAndInt(C->getDevice(), C->getModifier());

  // Check if we have an if clause whose conditional always evaluates to false
  // or if we do not have any targets specified. If so the target region is not
  // an offload entry point.
  bool IsOffloadEntry = true;
  if (IfCond) {
    bool Val;
    if (CGF.ConstantFoldsToSimpleInteger(IfCond, Val) && !Val)
      IsOffloadEntry = false;
  }
  if (CGM.getLangOpts().OMPTargetTriples.empty())
    IsOffloadEntry = false;

  if (CGM.getLangOpts().OpenMPOffloadMandatory && !IsOffloadEntry) {
    unsigned DiagID = CGM.getDiags().getCustomDiagID(
        DiagnosticsEngine::Error,
        "No offloading entry generated while offloading is mandatory.");
    CGM.getDiags().Report(DiagID);
  }

  assert(CGF.CurFuncDecl && "No parent declaration for target region!");
  StringRef ParentName;
  // In case we have Ctors/Dtors we use the complete type variant to produce
  // the mangling of the device outlined kernel.
  if (const auto *D = dyn_cast<CXXConstructorDecl>(CGF.CurFuncDecl))
    ParentName = CGM.getMangledName(GlobalDecl(D, Ctor_Complete));
  else if (const auto *D = dyn_cast<CXXDestructorDecl>(CGF.CurFuncDecl))
    ParentName = CGM.getMangledName(GlobalDecl(D, Dtor_Complete));
  else
    ParentName =
        CGM.getMangledName(GlobalDecl(cast<FunctionDecl>(CGF.CurFuncDecl)));

  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(S, ParentName, Fn, FnID,
                                                    IsOffloadEntry, CodeGen);
  OMPLexicalScope Scope(CGF, S, OMPD_task);
  auto &&SizeEmitter =
      [IsOffloadEntry](CodeGenFunction &CGF,
                       const OMPLoopDirective &D) -> llvm::Value * {
    if (IsOffloadEntry) {
      OMPLoopScope(CGF, D);
      // Emit calculation of the iterations count.
      llvm::Value *NumIterations = CGF.EmitScalarExpr(D.getNumIterations());
      NumIterations = CGF.Builder.CreateIntCast(NumIterations, CGF.Int64Ty,
                                                /*isSigned=*/false);
      return NumIterations;
    }
    return nullptr;
  };
  CGM.getOpenMPRuntime().emitTargetCall(CGF, S, Fn, FnID, IfCond, Device,
                                        SizeEmitter);
}

static void emitTargetRegion(CodeGenFunction &CGF, const OMPTargetDirective &S,
                             PrePostActionTy &Action) {
  Action.Enter(CGF);
  CodeGenFunction::OMPPrivateScope PrivateScope(CGF);
  (void)CGF.EmitOMPFirstprivateClause(S, PrivateScope);
  CGF.EmitOMPPrivateClause(S, PrivateScope);
  (void)PrivateScope.Privatize();
  if (isOpenMPTargetExecutionDirective(S.getDirectiveKind()))
    CGF.CGM.getOpenMPRuntime().adjustTargetSpecificDataForLambdas(CGF, S);

  CGF.EmitStmt(S.getCapturedStmt(OMPD_target)->getCapturedStmt());
  CGF.EnsureInsertPoint();
}

void CodeGenFunction::EmitOMPTargetDeviceFunction(CodeGenModule &CGM,
                                                  StringRef ParentName,
                                                  const OMPTargetDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetRegion(CGF, S, Action);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

void CodeGenFunction::EmitOMPTargetDirective(const OMPTargetDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetRegion(CGF, S, Action);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

static void emitCommonOMPTeamsDirective(CodeGenFunction &CGF,
                                        const OMPExecutableDirective &S,
                                        OpenMPDirectiveKind InnermostKind,
                                        const RegionCodeGenTy &CodeGen) {
  const CapturedStmt *CS = S.getCapturedStmt(OMPD_teams);
  llvm::Function *OutlinedFn =
      CGF.CGM.getOpenMPRuntime().emitTeamsOutlinedFunction(
          CGF, S, *CS->getCapturedDecl()->param_begin(), InnermostKind,
          CodeGen);

  const auto *NT = S.getSingleClause<OMPNumTeamsClause>();
  const auto *TL = S.getSingleClause<OMPThreadLimitClause>();
  if (NT || TL) {
    const Expr *NumTeams = NT ? NT->getNumTeams() : nullptr;
    const Expr *ThreadLimit = TL ? TL->getThreadLimit() : nullptr;

    CGF.CGM.getOpenMPRuntime().emitNumTeamsClause(CGF, NumTeams, ThreadLimit,
                                                  S.getBeginLoc());
  }

  OMPTeamsScope Scope(CGF, S);
  llvm::SmallVector<llvm::Value *, 16> CapturedVars;
  CGF.GenerateOpenMPCapturedVars(*CS, CapturedVars);
  CGF.CGM.getOpenMPRuntime().emitTeamsCall(CGF, S, S.getBeginLoc(), OutlinedFn,
                                           CapturedVars);
}

void CodeGenFunction::EmitOMPTeamsDirective(const OMPTeamsDirective &S) {
  // Emit teams region as a standalone region.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    OMPPrivateScope PrivateScope(CGF);
    (void)CGF.EmitOMPFirstprivateClause(S, PrivateScope);
    CGF.EmitOMPPrivateClause(S, PrivateScope);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.EmitStmt(S.getCapturedStmt(OMPD_teams)->getCapturedStmt());
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  emitCommonOMPTeamsDirective(*this, S, OMPD_distribute, CodeGen);
  emitPostUpdateForReductionClause(*this, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

static void emitTargetTeamsRegion(CodeGenFunction &CGF, PrePostActionTy &Action,
                                  const OMPTargetTeamsDirective &S) {
  auto *CS = S.getCapturedStmt(OMPD_teams);
  Action.Enter(CGF);
  // Emit teams region as a standalone region.
  auto &&CodeGen = [&S, CS](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    CodeGenFunction::OMPPrivateScope PrivateScope(CGF);
    (void)CGF.EmitOMPFirstprivateClause(S, PrivateScope);
    CGF.EmitOMPPrivateClause(S, PrivateScope);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    if (isOpenMPTargetExecutionDirective(S.getDirectiveKind()))
      CGF.CGM.getOpenMPRuntime().adjustTargetSpecificDataForLambdas(CGF, S);
    CGF.EmitStmt(CS->getCapturedStmt());
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  emitCommonOMPTeamsDirective(CGF, S, OMPD_teams, CodeGen);
  emitPostUpdateForReductionClause(CGF, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPTargetTeamsDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName,
    const OMPTargetTeamsDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetTeamsRegion(CGF, Action, S);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

void CodeGenFunction::EmitOMPTargetTeamsDirective(
    const OMPTargetTeamsDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetTeamsRegion(CGF, Action, S);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

static void
emitTargetTeamsDistributeRegion(CodeGenFunction &CGF, PrePostActionTy &Action,
                                const OMPTargetTeamsDistributeDirective &S) {
  Action.Enter(CGF);
  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitOMPLoopBodyWithStopPoint, S.getInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGen = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                            PrePostActionTy &Action) {
    Action.Enter(CGF);
    CodeGenFunction::OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(CGF, OMPD_distribute,
                                                    CodeGenDistribute);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  emitCommonOMPTeamsDirective(CGF, S, OMPD_distribute, CodeGen);
  emitPostUpdateForReductionClause(CGF, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPTargetTeamsDistributeDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName,
    const OMPTargetTeamsDistributeDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetTeamsDistributeRegion(CGF, Action, S);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

void CodeGenFunction::EmitOMPTargetTeamsDistributeDirective(
    const OMPTargetTeamsDistributeDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetTeamsDistributeRegion(CGF, Action, S);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

static void emitTargetTeamsDistributeSimdRegion(
    CodeGenFunction &CGF, PrePostActionTy &Action,
    const OMPTargetTeamsDistributeSimdDirective &S) {
  Action.Enter(CGF);
  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitOMPLoopBodyWithStopPoint, S.getInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGen = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                            PrePostActionTy &Action) {
    Action.Enter(CGF);
    CodeGenFunction::OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(CGF, OMPD_distribute,
                                                    CodeGenDistribute);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  emitCommonOMPTeamsDirective(CGF, S, OMPD_distribute_simd, CodeGen);
  emitPostUpdateForReductionClause(CGF, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPTargetTeamsDistributeSimdDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName,
    const OMPTargetTeamsDistributeSimdDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetTeamsDistributeSimdRegion(CGF, Action, S);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

void CodeGenFunction::EmitOMPTargetTeamsDistributeSimdDirective(
    const OMPTargetTeamsDistributeSimdDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetTeamsDistributeSimdRegion(CGF, Action, S);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

void CodeGenFunction::EmitOMPTeamsDistributeDirective(
    const OMPTeamsDistributeDirective &S) {

  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitOMPLoopBodyWithStopPoint, S.getInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGen = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                            PrePostActionTy &Action) {
    Action.Enter(CGF);
    OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(CGF, OMPD_distribute,
                                                    CodeGenDistribute);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  emitCommonOMPTeamsDirective(*this, S, OMPD_distribute, CodeGen);
  emitPostUpdateForReductionClause(*this, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPTeamsDistributeSimdDirective(
    const OMPTeamsDistributeSimdDirective &S) {
  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitOMPLoopBodyWithStopPoint, S.getInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGen = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                            PrePostActionTy &Action) {
    Action.Enter(CGF);
    OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(CGF, OMPD_simd,
                                                    CodeGenDistribute);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  emitCommonOMPTeamsDirective(*this, S, OMPD_distribute_simd, CodeGen);
  emitPostUpdateForReductionClause(*this, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPTeamsDistributeParallelForDirective(
    const OMPTeamsDistributeParallelForDirective &S) {
  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitInnerParallelForWhenCombined,
                              S.getDistInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGen = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                            PrePostActionTy &Action) {
    Action.Enter(CGF);
    OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(CGF, OMPD_distribute,
                                                    CodeGenDistribute);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  emitCommonOMPTeamsDirective(*this, S, OMPD_distribute_parallel_for, CodeGen);
  emitPostUpdateForReductionClause(*this, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPTeamsDistributeParallelForSimdDirective(
    const OMPTeamsDistributeParallelForSimdDirective &S) {
  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitInnerParallelForWhenCombined,
                              S.getDistInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGen = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                            PrePostActionTy &Action) {
    Action.Enter(CGF);
    OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(
        CGF, OMPD_distribute, CodeGenDistribute, /*HasCancel=*/false);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  emitCommonOMPTeamsDirective(*this, S, OMPD_distribute_parallel_for_simd,
                              CodeGen);
  emitPostUpdateForReductionClause(*this, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPInteropDirective(const OMPInteropDirective &S) {
  llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
  llvm::Value *Device = nullptr;
  llvm::Value *NumDependences = nullptr;
  llvm::Value *DependenceList = nullptr;

  if (const auto *C = S.getSingleClause<OMPDeviceClause>())
    Device = EmitScalarExpr(C->getDevice());

  // Build list and emit dependences
  OMPTaskDataTy Data;
  buildDependences(S, Data);
  if (!Data.Dependences.empty()) {
    Address DependenciesArray = Address::invalid();
    std::tie(NumDependences, DependenciesArray) =
        CGM.getOpenMPRuntime().emitDependClause(*this, Data.Dependences,
                                                S.getBeginLoc());
    DependenceList = DependenciesArray.emitRawPointer(*this);
  }
  Data.HasNowaitClause = S.hasClausesOfKind<OMPNowaitClause>();

  assert(!(Data.HasNowaitClause && !(S.getSingleClause<OMPInitClause>() ||
                                     S.getSingleClause<OMPDestroyClause>() ||
                                     S.getSingleClause<OMPUseClause>())) &&
         "OMPNowaitClause clause is used separately in OMPInteropDirective.");

  auto ItOMPInitClause = S.getClausesOfKind<OMPInitClause>();
  if (!ItOMPInitClause.empty()) {
    // Look at the multiple init clauses
    for (const OMPInitClause *C : ItOMPInitClause) {
      llvm::Value *InteropvarPtr =
          EmitLValue(C->getInteropVar()).getPointer(*this);
      llvm::omp::OMPInteropType InteropType =
          llvm::omp::OMPInteropType::Unknown;
      if (C->getIsTarget()) {
        InteropType = llvm::omp::OMPInteropType::Target;
      } else {
        assert(C->getIsTargetSync() &&
               "Expected interop-type target/targetsync");
        InteropType = llvm::omp::OMPInteropType::TargetSync;
      }
      OMPBuilder.createOMPInteropInit(Builder, InteropvarPtr, InteropType,
                                      Device, NumDependences, DependenceList,
                                      Data.HasNowaitClause);
    }
  }
  auto ItOMPDestroyClause = S.getClausesOfKind<OMPDestroyClause>();
  if (!ItOMPDestroyClause.empty()) {
    // Look at the multiple destroy clauses
    for (const OMPDestroyClause *C : ItOMPDestroyClause) {
      llvm::Value *InteropvarPtr =
          EmitLValue(C->getInteropVar()).getPointer(*this);
      OMPBuilder.createOMPInteropDestroy(Builder, InteropvarPtr, Device,
                                         NumDependences, DependenceList,
                                         Data.HasNowaitClause);
    }
  }
  auto ItOMPUseClause = S.getClausesOfKind<OMPUseClause>();
  if (!ItOMPUseClause.empty()) {
    // Look at the multiple use clauses
    for (const OMPUseClause *C : ItOMPUseClause) {
      llvm::Value *InteropvarPtr =
          EmitLValue(C->getInteropVar()).getPointer(*this);
      OMPBuilder.createOMPInteropUse(Builder, InteropvarPtr, Device,
                                     NumDependences, DependenceList,
                                     Data.HasNowaitClause);
    }
  }
}

static void emitTargetTeamsDistributeParallelForRegion(
    CodeGenFunction &CGF, const OMPTargetTeamsDistributeParallelForDirective &S,
    PrePostActionTy &Action) {
  Action.Enter(CGF);
  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitInnerParallelForWhenCombined,
                              S.getDistInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGenTeams = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                                 PrePostActionTy &Action) {
    Action.Enter(CGF);
    CodeGenFunction::OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(
        CGF, OMPD_distribute, CodeGenDistribute, /*HasCancel=*/false);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };

  emitCommonOMPTeamsDirective(CGF, S, OMPD_distribute_parallel_for,
                              CodeGenTeams);
  emitPostUpdateForReductionClause(CGF, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPTargetTeamsDistributeParallelForDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName,
    const OMPTargetTeamsDistributeParallelForDirective &S) {
  // Emit SPMD target teams distribute parallel for region as a standalone
  // region.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetTeamsDistributeParallelForRegion(CGF, S, Action);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

void CodeGenFunction::EmitOMPTargetTeamsDistributeParallelForDirective(
    const OMPTargetTeamsDistributeParallelForDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetTeamsDistributeParallelForRegion(CGF, S, Action);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

static void emitTargetTeamsDistributeParallelForSimdRegion(
    CodeGenFunction &CGF,
    const OMPTargetTeamsDistributeParallelForSimdDirective &S,
    PrePostActionTy &Action) {
  Action.Enter(CGF);
  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitInnerParallelForWhenCombined,
                              S.getDistInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGenTeams = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                                 PrePostActionTy &Action) {
    Action.Enter(CGF);
    CodeGenFunction::OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(
        CGF, OMPD_distribute, CodeGenDistribute, /*HasCancel=*/false);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };

  emitCommonOMPTeamsDirective(CGF, S, OMPD_distribute_parallel_for_simd,
                              CodeGenTeams);
  emitPostUpdateForReductionClause(CGF, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPTargetTeamsDistributeParallelForSimdDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName,
    const OMPTargetTeamsDistributeParallelForSimdDirective &S) {
  // Emit SPMD target teams distribute parallel for simd region as a standalone
  // region.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetTeamsDistributeParallelForSimdRegion(CGF, S, Action);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

void CodeGenFunction::EmitOMPTargetTeamsDistributeParallelForSimdDirective(
    const OMPTargetTeamsDistributeParallelForSimdDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetTeamsDistributeParallelForSimdRegion(CGF, S, Action);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

void CodeGenFunction::EmitOMPCancellationPointDirective(
    const OMPCancellationPointDirective &S) {
  CGM.getOpenMPRuntime().emitCancellationPointCall(*this, S.getBeginLoc(),
                                                   S.getCancelRegion());
}

void CodeGenFunction::EmitOMPCancelDirective(const OMPCancelDirective &S) {
  const Expr *IfCond = nullptr;
  for (const auto *C : S.getClausesOfKind<OMPIfClause>()) {
    if (C->getNameModifier() == OMPD_unknown ||
        C->getNameModifier() == OMPD_cancel) {
      IfCond = C->getCondition();
      break;
    }
  }
  if (CGM.getLangOpts().OpenMPIRBuilder) {
    llvm::OpenMPIRBuilder &OMPBuilder = CGM.getOpenMPRuntime().getOMPBuilder();
    // TODO: This check is necessary as we only generate `omp parallel` through
    // the OpenMPIRBuilder for now.
    if (S.getCancelRegion() == OMPD_parallel ||
        S.getCancelRegion() == OMPD_sections ||
        S.getCancelRegion() == OMPD_section) {
      llvm::Value *IfCondition = nullptr;
      if (IfCond)
        IfCondition = EmitScalarExpr(IfCond,
                                     /*IgnoreResultAssign=*/true);
      return Builder.restoreIP(
          OMPBuilder.createCancel(Builder, IfCondition, S.getCancelRegion()));
    }
  }

  CGM.getOpenMPRuntime().emitCancelCall(*this, S.getBeginLoc(), IfCond,
                                        S.getCancelRegion());
}

CodeGenFunction::JumpDest
CodeGenFunction::getOMPCancelDestination(OpenMPDirectiveKind Kind) {
  if (Kind == OMPD_parallel || Kind == OMPD_task ||
      Kind == OMPD_target_parallel || Kind == OMPD_taskloop ||
      Kind == OMPD_master_taskloop || Kind == OMPD_parallel_master_taskloop)
    return ReturnBlock;
  assert(Kind == OMPD_for || Kind == OMPD_section || Kind == OMPD_sections ||
         Kind == OMPD_parallel_sections || Kind == OMPD_parallel_for || Kind == OMPD_autotune || Kind == OMPD_autotune_for ||
         Kind == OMPD_distribute_parallel_for ||
         Kind == OMPD_target_parallel_for ||
         Kind == OMPD_teams_distribute_parallel_for ||
         Kind == OMPD_target_teams_distribute_parallel_for);
  return OMPCancelStack.getExitBlock();
}

void CodeGenFunction::EmitOMPUseDevicePtrClause(
    const OMPUseDevicePtrClause &C, OMPPrivateScope &PrivateScope,
    const llvm::DenseMap<const ValueDecl *, llvm::Value *>
        CaptureDeviceAddrMap) {
  llvm::SmallDenseSet<CanonicalDeclPtr<const Decl>, 4> Processed;
  for (const Expr *OrigVarIt : C.varlists()) {
    const auto *OrigVD = cast<VarDecl>(cast<DeclRefExpr>(OrigVarIt)->getDecl());
    if (!Processed.insert(OrigVD).second)
      continue;

    // In order to identify the right initializer we need to match the
    // declaration used by the mapping logic. In some cases we may get
    // OMPCapturedExprDecl that refers to the original declaration.
    const ValueDecl *MatchingVD = OrigVD;
    if (const auto *OED = dyn_cast<OMPCapturedExprDecl>(MatchingVD)) {
      // OMPCapturedExprDecl are used to privative fields of the current
      // structure.
      const auto *ME = cast<MemberExpr>(OED->getInit());
      assert(isa<CXXThisExpr>(ME->getBase()->IgnoreImpCasts()) &&
             "Base should be the current struct!");
      MatchingVD = ME->getMemberDecl();
    }

    // If we don't have information about the current list item, move on to
    // the next one.
    auto InitAddrIt = CaptureDeviceAddrMap.find(MatchingVD);
    if (InitAddrIt == CaptureDeviceAddrMap.end())
      continue;

    llvm::Type *Ty = ConvertTypeForMem(OrigVD->getType().getNonReferenceType());

    // Return the address of the private variable.
    bool IsRegistered = PrivateScope.addPrivate(
        OrigVD,
        Address(InitAddrIt->second, Ty,
                getContext().getTypeAlignInChars(getContext().VoidPtrTy)));
    assert(IsRegistered && "firstprivate var already registered as private");
    // Silence the warning about unused variable.
    (void)IsRegistered;
  }
}

static const VarDecl *getBaseDecl(const Expr *Ref) {
  const Expr *Base = Ref->IgnoreParenImpCasts();
  while (const auto *OASE = dyn_cast<ArraySectionExpr>(Base))
    Base = OASE->getBase()->IgnoreParenImpCasts();
  while (const auto *ASE = dyn_cast<ArraySubscriptExpr>(Base))
    Base = ASE->getBase()->IgnoreParenImpCasts();
  return cast<VarDecl>(cast<DeclRefExpr>(Base)->getDecl());
}

void CodeGenFunction::EmitOMPUseDeviceAddrClause(
    const OMPUseDeviceAddrClause &C, OMPPrivateScope &PrivateScope,
    const llvm::DenseMap<const ValueDecl *, llvm::Value *>
        CaptureDeviceAddrMap) {
  llvm::SmallDenseSet<CanonicalDeclPtr<const Decl>, 4> Processed;
  for (const Expr *Ref : C.varlists()) {
    const VarDecl *OrigVD = getBaseDecl(Ref);
    if (!Processed.insert(OrigVD).second)
      continue;
    // In order to identify the right initializer we need to match the
    // declaration used by the mapping logic. In some cases we may get
    // OMPCapturedExprDecl that refers to the original declaration.
    const ValueDecl *MatchingVD = OrigVD;
    if (const auto *OED = dyn_cast<OMPCapturedExprDecl>(MatchingVD)) {
      // OMPCapturedExprDecl are used to privative fields of the current
      // structure.
      const auto *ME = cast<MemberExpr>(OED->getInit());
      assert(isa<CXXThisExpr>(ME->getBase()) &&
             "Base should be the current struct!");
      MatchingVD = ME->getMemberDecl();
    }

    // If we don't have information about the current list item, move on to
    // the next one.
    auto InitAddrIt = CaptureDeviceAddrMap.find(MatchingVD);
    if (InitAddrIt == CaptureDeviceAddrMap.end())
      continue;

    llvm::Type *Ty = ConvertTypeForMem(OrigVD->getType().getNonReferenceType());

    Address PrivAddr =
        Address(InitAddrIt->second, Ty,
                getContext().getTypeAlignInChars(getContext().VoidPtrTy));
    // For declrefs and variable length array need to load the pointer for
    // correct mapping, since the pointer to the data was passed to the runtime.
    if (isa<DeclRefExpr>(Ref->IgnoreParenImpCasts()) ||
        MatchingVD->getType()->isArrayType()) {
      QualType PtrTy = getContext().getPointerType(
          OrigVD->getType().getNonReferenceType());
      PrivAddr =
          EmitLoadOfPointer(PrivAddr.withElementType(ConvertTypeForMem(PtrTy)),
                            PtrTy->castAs<PointerType>());
    }

    (void)PrivateScope.addPrivate(OrigVD, PrivAddr);
  }
}

// Generate the instructions for '#pragma omp target data' directive.
void CodeGenFunction::EmitOMPTargetDataDirective(
    const OMPTargetDataDirective &S) {
  CGOpenMPRuntime::TargetDataInfo Info(/*RequiresDevicePointerInfo=*/true,
                                       /*SeparateBeginEndCalls=*/true);

  // Create a pre/post action to signal the privatization of the device pointer.
  // This action can be replaced by the OpenMP runtime code generation to
  // deactivate privatization.
  bool PrivatizeDevicePointers = false;
  class DevicePointerPrivActionTy : public PrePostActionTy {
    bool &PrivatizeDevicePointers;

  public:
    explicit DevicePointerPrivActionTy(bool &PrivatizeDevicePointers)
        : PrivatizeDevicePointers(PrivatizeDevicePointers) {}
    void Enter(CodeGenFunction &CGF) override {
      PrivatizeDevicePointers = true;
    }
  };
  DevicePointerPrivActionTy PrivAction(PrivatizeDevicePointers);

  auto &&CodeGen = [&](CodeGenFunction &CGF, PrePostActionTy &Action) {
    auto &&InnermostCodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
      CGF.EmitStmt(S.getInnermostCapturedStmt()->getCapturedStmt());
    };

    // Codegen that selects whether to generate the privatization code or not.
    auto &&PrivCodeGen = [&](CodeGenFunction &CGF, PrePostActionTy &Action) {
      RegionCodeGenTy RCG(InnermostCodeGen);
      PrivatizeDevicePointers = false;

      // Call the pre-action to change the status of PrivatizeDevicePointers if
      // needed.
      Action.Enter(CGF);

      if (PrivatizeDevicePointers) {
        OMPPrivateScope PrivateScope(CGF);
        // Emit all instances of the use_device_ptr clause.
        for (const auto *C : S.getClausesOfKind<OMPUseDevicePtrClause>())
          CGF.EmitOMPUseDevicePtrClause(*C, PrivateScope,
                                        Info.CaptureDeviceAddrMap);
        for (const auto *C : S.getClausesOfKind<OMPUseDeviceAddrClause>())
          CGF.EmitOMPUseDeviceAddrClause(*C, PrivateScope,
                                         Info.CaptureDeviceAddrMap);
        (void)PrivateScope.Privatize();
        RCG(CGF);
      } else {
        // If we don't have target devices, don't bother emitting the data
        // mapping code.
        std::optional<OpenMPDirectiveKind> CaptureRegion;
        if (CGM.getLangOpts().OMPTargetTriples.empty()) {
          // Emit helper decls of the use_device_ptr/use_device_addr clauses.
          for (const auto *C : S.getClausesOfKind<OMPUseDevicePtrClause>())
            for (const Expr *E : C->varlists()) {
              const Decl *D = cast<DeclRefExpr>(E)->getDecl();
              if (const auto *OED = dyn_cast<OMPCapturedExprDecl>(D))
                CGF.EmitVarDecl(*OED);
            }
          for (const auto *C : S.getClausesOfKind<OMPUseDeviceAddrClause>())
            for (const Expr *E : C->varlists()) {
              const Decl *D = getBaseDecl(E);
              if (const auto *OED = dyn_cast<OMPCapturedExprDecl>(D))
                CGF.EmitVarDecl(*OED);
            }
        } else {
          CaptureRegion = OMPD_unknown;
        }

        OMPLexicalScope Scope(CGF, S, CaptureRegion);
        RCG(CGF);
      }
    };

    // Forward the provided action to the privatization codegen.
    RegionCodeGenTy PrivRCG(PrivCodeGen);
    PrivRCG.setAction(Action);

    // Notwithstanding the body of the region is emitted as inlined directive,
    // we don't use an inline scope as changes in the references inside the
    // region are expected to be visible outside, so we do not privative them.
    OMPLexicalScope Scope(CGF, S);
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(CGF, OMPD_target_data,
                                                    PrivRCG);
  };

  RegionCodeGenTy RCG(CodeGen);

  // If we don't have target devices, don't bother emitting the data mapping
  // code.
  if (CGM.getLangOpts().OMPTargetTriples.empty()) {
    RCG(*this);
    return;
  }

  // Check if we have any if clause associated with the directive.
  const Expr *IfCond = nullptr;
  if (const auto *C = S.getSingleClause<OMPIfClause>())
    IfCond = C->getCondition();

  // Check if we have any device clause associated with the directive.
  const Expr *Device = nullptr;
  if (const auto *C = S.getSingleClause<OMPDeviceClause>())
    Device = C->getDevice();

  // Set the action to signal privatization of device pointers.
  RCG.setAction(PrivAction);

  // Emit region code.
  CGM.getOpenMPRuntime().emitTargetDataCalls(*this, S, IfCond, Device, RCG,
                                             Info);
}

void CodeGenFunction::EmitOMPTargetEnterDataDirective(
    const OMPTargetEnterDataDirective &S) {
  // If we don't have target devices, don't bother emitting the data mapping
  // code.
  if (CGM.getLangOpts().OMPTargetTriples.empty())
    return;

  // Check if we have any if clause associated with the directive.
  const Expr *IfCond = nullptr;
  if (const auto *C = S.getSingleClause<OMPIfClause>())
    IfCond = C->getCondition();

  // Check if we have any device clause associated with the directive.
  const Expr *Device = nullptr;
  if (const auto *C = S.getSingleClause<OMPDeviceClause>())
    Device = C->getDevice();

  OMPLexicalScope Scope(*this, S, OMPD_task);
  CGM.getOpenMPRuntime().emitTargetDataStandAloneCall(*this, S, IfCond, Device);
}

void CodeGenFunction::EmitOMPTargetExitDataDirective(
    const OMPTargetExitDataDirective &S) {
  // If we don't have target devices, don't bother emitting the data mapping
  // code.
  if (CGM.getLangOpts().OMPTargetTriples.empty())
    return;

  // Check if we have any if clause associated with the directive.
  const Expr *IfCond = nullptr;
  if (const auto *C = S.getSingleClause<OMPIfClause>())
    IfCond = C->getCondition();

  // Check if we have any device clause associated with the directive.
  const Expr *Device = nullptr;
  if (const auto *C = S.getSingleClause<OMPDeviceClause>())
    Device = C->getDevice();

  OMPLexicalScope Scope(*this, S, OMPD_task);
  CGM.getOpenMPRuntime().emitTargetDataStandAloneCall(*this, S, IfCond, Device);
}

static void emitTargetParallelRegion(CodeGenFunction &CGF,
                                     const OMPTargetParallelDirective &S,
                                     PrePostActionTy &Action) {
  // Get the captured statement associated with the 'parallel' region.
  const CapturedStmt *CS = S.getCapturedStmt(OMPD_parallel);
  Action.Enter(CGF);
  auto &&CodeGen = [&S, CS](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    CodeGenFunction::OMPPrivateScope PrivateScope(CGF);
    (void)CGF.EmitOMPFirstprivateClause(S, PrivateScope);
    CGF.EmitOMPPrivateClause(S, PrivateScope);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    if (isOpenMPTargetExecutionDirective(S.getDirectiveKind()))
      CGF.CGM.getOpenMPRuntime().adjustTargetSpecificDataForLambdas(CGF, S);
    // TODO: Add support for clauses.
    CGF.EmitStmt(CS->getCapturedStmt());
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_parallel);
  };
  emitCommonOMPParallelDirective(CGF, S, OMPD_parallel, CodeGen,
                                 emitEmptyBoundParameters);
  emitPostUpdateForReductionClause(CGF, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPTargetParallelDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName,
    const OMPTargetParallelDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetParallelRegion(CGF, S, Action);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

void CodeGenFunction::EmitOMPTargetParallelDirective(
    const OMPTargetParallelDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetParallelRegion(CGF, S, Action);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

static void emitTargetParallelForRegion(CodeGenFunction &CGF,
                                        const OMPTargetParallelForDirective &S,
                                        PrePostActionTy &Action) {
  Action.Enter(CGF);
  // Emit directive as a combined directive that consists of two implicit
  // directives: 'parallel' with 'for' directive.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    CodeGenFunction::OMPCancelStackRAII CancelRegion(
        CGF, OMPD_target_parallel_for, S.hasCancel());
    CGF.EmitOMPWorksharingLoop(S, S.getEnsureUpperBound(), emitForLoopBounds,
                               emitDispatchForLoopBounds);
  };
  emitCommonOMPParallelDirective(CGF, S, OMPD_for, CodeGen,
                                 emitEmptyBoundParameters);
}

void CodeGenFunction::EmitOMPTargetParallelForDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName,
    const OMPTargetParallelForDirective &S) {
  // Emit SPMD target parallel for region as a standalone region.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetParallelForRegion(CGF, S, Action);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

void CodeGenFunction::EmitOMPTargetParallelForDirective(
    const OMPTargetParallelForDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetParallelForRegion(CGF, S, Action);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

static void
emitTargetParallelForSimdRegion(CodeGenFunction &CGF,
                                const OMPTargetParallelForSimdDirective &S,
                                PrePostActionTy &Action) {
  Action.Enter(CGF);
  // Emit directive as a combined directive that consists of two implicit
  // directives: 'parallel' with 'for' directive.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    CGF.EmitOMPWorksharingLoop(S, S.getEnsureUpperBound(), emitForLoopBounds,
                               emitDispatchForLoopBounds);
  };
  emitCommonOMPParallelDirective(CGF, S, OMPD_simd, CodeGen,
                                 emitEmptyBoundParameters);
}

void CodeGenFunction::EmitOMPTargetParallelForSimdDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName,
    const OMPTargetParallelForSimdDirective &S) {
  // Emit SPMD target parallel for region as a standalone region.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetParallelForSimdRegion(CGF, S, Action);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

void CodeGenFunction::EmitOMPTargetParallelForSimdDirective(
    const OMPTargetParallelForSimdDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetParallelForSimdRegion(CGF, S, Action);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

/// Emit a helper variable and return corresponding lvalue.
static void mapParam(CodeGenFunction &CGF, const DeclRefExpr *Helper,
                     const ImplicitParamDecl *PVD,
                     CodeGenFunction::OMPPrivateScope &Privates) {
  const auto *VDecl = cast<VarDecl>(Helper->getDecl());
  Privates.addPrivate(VDecl, CGF.GetAddrOfLocalVar(PVD));
}

void CodeGenFunction::EmitOMPTaskLoopBasedDirective(const OMPLoopDirective &S) {
  assert(isOpenMPTaskLoopDirective(S.getDirectiveKind()));
  // Emit outlined function for task construct.
  const CapturedStmt *CS = S.getCapturedStmt(OMPD_taskloop);
  Address CapturedStruct = Address::invalid();
  {
    OMPLexicalScope Scope(*this, S, OMPD_taskloop, /*EmitPreInitStmt=*/false);
    CapturedStruct = GenerateCapturedStmtArgument(*CS);
  }
  QualType SharedsTy = getContext().getRecordType(CS->getCapturedRecordDecl());
  const Expr *IfCond = nullptr;
  for (const auto *C : S.getClausesOfKind<OMPIfClause>()) {
    if (C->getNameModifier() == OMPD_unknown ||
        C->getNameModifier() == OMPD_taskloop) {
      IfCond = C->getCondition();
      break;
    }
  }

  OMPTaskDataTy Data;
  // Check if taskloop must be emitted without taskgroup.
  Data.Nogroup = S.getSingleClause<OMPNogroupClause>();
  // TODO: Check if we should emit tied or untied task.
  Data.Tied = true;
  // Set scheduling for taskloop
  if (const auto *Clause = S.getSingleClause<OMPGrainsizeClause>()) {
    // grainsize clause
    Data.Schedule.setInt(/*IntVal=*/false);
    Data.Schedule.setPointer(EmitScalarExpr(Clause->getGrainsize()));
  } else if (const auto *Clause = S.getSingleClause<OMPNumTasksClause>()) {
    // num_tasks clause
    Data.Schedule.setInt(/*IntVal=*/true);
    Data.Schedule.setPointer(EmitScalarExpr(Clause->getNumTasks()));
  }

  auto &&BodyGen = [CS, &S](CodeGenFunction &CGF, PrePostActionTy &) {
    // if (PreCond) {
    //   for (IV in 0..LastIteration) BODY;
    //   <Final counter/linear vars updates>;
    // }
    //

    // Emit: if (PreCond) - begin.
    // If the condition constant folds and can be elided, avoid emitting the
    // whole loop.
    bool CondConstant;
    llvm::BasicBlock *ContBlock = nullptr;
    OMPLoopScope PreInitScope(CGF, S);
    if (CGF.ConstantFoldsToSimpleInteger(S.getPreCond(), CondConstant)) {
      if (!CondConstant)
        return;
    } else {
      llvm::BasicBlock *ThenBlock = CGF.createBasicBlock("taskloop.if.then");
      ContBlock = CGF.createBasicBlock("taskloop.if.end");
      emitPreCond(CGF, S, S.getPreCond(), ThenBlock, ContBlock,
                  CGF.getProfileCount(&S));
      CGF.EmitBlock(ThenBlock);
      CGF.incrementProfileCounter(&S);
    }

    (void)CGF.EmitOMPLinearClauseInit(S);

    OMPPrivateScope LoopScope(CGF);
    // Emit helper vars inits.
    enum { LowerBound = 5, UpperBound, Stride, LastIter };
    auto *I = CS->getCapturedDecl()->param_begin();
    auto *LBP = std::next(I, LowerBound);
    auto *UBP = std::next(I, UpperBound);
    auto *STP = std::next(I, Stride);
    auto *LIP = std::next(I, LastIter);
    mapParam(CGF, cast<DeclRefExpr>(S.getLowerBoundVariable()), *LBP,
             LoopScope);
    mapParam(CGF, cast<DeclRefExpr>(S.getUpperBoundVariable()), *UBP,
             LoopScope);
    mapParam(CGF, cast<DeclRefExpr>(S.getStrideVariable()), *STP, LoopScope);
    mapParam(CGF, cast<DeclRefExpr>(S.getIsLastIterVariable()), *LIP,
             LoopScope);
    CGF.EmitOMPPrivateLoopCounters(S, LoopScope);
    CGF.EmitOMPLinearClause(S, LoopScope);
    bool HasLastprivateClause = CGF.EmitOMPLastprivateClauseInit(S, LoopScope);
    (void)LoopScope.Privatize();
    // Emit the loop iteration variable.
    const Expr *IVExpr = S.getIterationVariable();
    const auto *IVDecl = cast<VarDecl>(cast<DeclRefExpr>(IVExpr)->getDecl());
    CGF.EmitVarDecl(*IVDecl);
    CGF.EmitIgnoredExpr(S.getInit());

    // Emit the iterations count variable.
    // If it is not a variable, Sema decided to calculate iterations count on
    // each iteration (e.g., it is foldable into a constant).
    if (const auto *LIExpr = dyn_cast<DeclRefExpr>(S.getLastIteration())) {
      CGF.EmitVarDecl(*cast<VarDecl>(LIExpr->getDecl()));
      // Emit calculation of the iterations count.
      CGF.EmitIgnoredExpr(S.getCalcLastIteration());
    }

    {
      OMPLexicalScope Scope(CGF, S, OMPD_taskloop, /*EmitPreInitStmt=*/false);
      emitCommonSimdLoop(
          CGF, S,
          [&S](CodeGenFunction &CGF, PrePostActionTy &) {
            if (isOpenMPSimdDirective(S.getDirectiveKind()))
              CGF.EmitOMPSimdInit(S);
          },
          [&S, &LoopScope](CodeGenFunction &CGF, PrePostActionTy &) {
            CGF.EmitOMPInnerLoop(
                S, LoopScope.requiresCleanups(), S.getCond(), S.getInc(),
                [&S](CodeGenFunction &CGF) {
                  emitOMPLoopBodyWithStopPoint(CGF, S,
                                               CodeGenFunction::JumpDest());
                },
                [](CodeGenFunction &) {});
          });
    }
    // Emit: if (PreCond) - end.
    if (ContBlock) {
      CGF.EmitBranch(ContBlock);
      CGF.EmitBlock(ContBlock, true);
    }
    // Emit final copy of the lastprivate variables if IsLastIter != 0.
    if (HasLastprivateClause) {
      CGF.EmitOMPLastprivateClauseFinal(
          S, isOpenMPSimdDirective(S.getDirectiveKind()),
          CGF.Builder.CreateIsNotNull(CGF.EmitLoadOfScalar(
              CGF.GetAddrOfLocalVar(*LIP), /*Volatile=*/false,
              (*LIP)->getType(), S.getBeginLoc())));
    }
    LoopScope.restoreMap();
    CGF.EmitOMPLinearClauseFinal(S, [LIP, &S](CodeGenFunction &CGF) {
      return CGF.Builder.CreateIsNotNull(
          CGF.EmitLoadOfScalar(CGF.GetAddrOfLocalVar(*LIP), /*Volatile=*/false,
                               (*LIP)->getType(), S.getBeginLoc()));
    });
  };
  auto &&TaskGen = [&S, SharedsTy, CapturedStruct,
                    IfCond](CodeGenFunction &CGF, llvm::Function *OutlinedFn,
                            const OMPTaskDataTy &Data) {
    auto &&CodeGen = [&S, OutlinedFn, SharedsTy, CapturedStruct, IfCond,
                      &Data](CodeGenFunction &CGF, PrePostActionTy &) {
      OMPLoopScope PreInitScope(CGF, S);
      CGF.CGM.getOpenMPRuntime().emitTaskLoopCall(CGF, S.getBeginLoc(), S,
                                                  OutlinedFn, SharedsTy,
                                                  CapturedStruct, IfCond, Data);
    };
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(CGF, OMPD_taskloop,
                                                    CodeGen);
  };
  if (Data.Nogroup) {
    EmitOMPTaskBasedDirective(S, OMPD_taskloop, BodyGen, TaskGen, Data);
  } else {
    CGM.getOpenMPRuntime().emitTaskgroupRegion(
        *this,
        [&S, &BodyGen, &TaskGen, &Data](CodeGenFunction &CGF,
                                        PrePostActionTy &Action) {
          Action.Enter(CGF);
          CGF.EmitOMPTaskBasedDirective(S, OMPD_taskloop, BodyGen, TaskGen,
                                        Data);
        },
        S.getBeginLoc());
  }
}

void CodeGenFunction::EmitOMPTaskLoopDirective(const OMPTaskLoopDirective &S) {
  auto LPCRegion =
      CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
  EmitOMPTaskLoopBasedDirective(S);
}

void CodeGenFunction::EmitOMPTaskLoopSimdDirective(
    const OMPTaskLoopSimdDirective &S) {
  auto LPCRegion =
      CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
  OMPLexicalScope Scope(*this, S);
  EmitOMPTaskLoopBasedDirective(S);
}

void CodeGenFunction::EmitOMPMasterTaskLoopDirective(
    const OMPMasterTaskLoopDirective &S) {
  auto &&CodeGen = [this, &S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    EmitOMPTaskLoopBasedDirective(S);
  };
  auto LPCRegion =
      CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
  OMPLexicalScope Scope(*this, S, std::nullopt, /*EmitPreInitStmt=*/false);
  CGM.getOpenMPRuntime().emitMasterRegion(*this, CodeGen, S.getBeginLoc());
}

void CodeGenFunction::EmitOMPMasterTaskLoopSimdDirective(
    const OMPMasterTaskLoopSimdDirective &S) {
  auto &&CodeGen = [this, &S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    EmitOMPTaskLoopBasedDirective(S);
  };
  auto LPCRegion =
      CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
  OMPLexicalScope Scope(*this, S);
  CGM.getOpenMPRuntime().emitMasterRegion(*this, CodeGen, S.getBeginLoc());
}

void CodeGenFunction::EmitOMPParallelMasterTaskLoopDirective(
    const OMPParallelMasterTaskLoopDirective &S) {
  auto &&CodeGen = [this, &S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    auto &&TaskLoopCodeGen = [&S](CodeGenFunction &CGF,
                                  PrePostActionTy &Action) {
      Action.Enter(CGF);
      CGF.EmitOMPTaskLoopBasedDirective(S);
    };
    OMPLexicalScope Scope(CGF, S, OMPD_parallel, /*EmitPreInitStmt=*/false);
    CGM.getOpenMPRuntime().emitMasterRegion(CGF, TaskLoopCodeGen,
                                            S.getBeginLoc());
  };
  auto LPCRegion =
      CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
  emitCommonOMPParallelDirective(*this, S, OMPD_master_taskloop, CodeGen,
                                 emitEmptyBoundParameters);
}

void CodeGenFunction::EmitOMPParallelMasterTaskLoopSimdDirective(
    const OMPParallelMasterTaskLoopSimdDirective &S) {
  auto &&CodeGen = [this, &S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    auto &&TaskLoopCodeGen = [&S](CodeGenFunction &CGF,
                                  PrePostActionTy &Action) {
      Action.Enter(CGF);
      CGF.EmitOMPTaskLoopBasedDirective(S);
    };
    OMPLexicalScope Scope(CGF, S, OMPD_parallel, /*EmitPreInitStmt=*/false);
    CGM.getOpenMPRuntime().emitMasterRegion(CGF, TaskLoopCodeGen,
                                            S.getBeginLoc());
  };
  auto LPCRegion =
      CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
  emitCommonOMPParallelDirective(*this, S, OMPD_master_taskloop_simd, CodeGen,
                                 emitEmptyBoundParameters);
}

// Generate the instructions for '#pragma omp target update' directive.
void CodeGenFunction::EmitOMPTargetUpdateDirective(
    const OMPTargetUpdateDirective &S) {
  // If we don't have target devices, don't bother emitting the data mapping
  // code.
  if (CGM.getLangOpts().OMPTargetTriples.empty())
    return;

  // Check if we have any if clause associated with the directive.
  const Expr *IfCond = nullptr;
  if (const auto *C = S.getSingleClause<OMPIfClause>())
    IfCond = C->getCondition();

  // Check if we have any device clause associated with the directive.
  const Expr *Device = nullptr;
  if (const auto *C = S.getSingleClause<OMPDeviceClause>())
    Device = C->getDevice();

  OMPLexicalScope Scope(*this, S, OMPD_task);
  CGM.getOpenMPRuntime().emitTargetDataStandAloneCall(*this, S, IfCond, Device);
}

void CodeGenFunction::EmitOMPGenericLoopDirective(
    const OMPGenericLoopDirective &S) {
  // Unimplemented, just inline the underlying statement for now.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    // Emit the loop iteration variable.
    const Stmt *CS =
        cast<CapturedStmt>(S.getAssociatedStmt())->getCapturedStmt();
    const auto *ForS = dyn_cast<ForStmt>(CS);
    if (ForS && !isa<DeclStmt>(ForS->getInit())) {
      OMPPrivateScope LoopScope(CGF);
      CGF.EmitOMPPrivateLoopCounters(S, LoopScope);
      (void)LoopScope.Privatize();
      CGF.EmitStmt(CS);
      LoopScope.restoreMap();
    } else {
      CGF.EmitStmt(CS);
    }
  };
  OMPLexicalScope Scope(*this, S, OMPD_unknown);
  CGM.getOpenMPRuntime().emitInlinedDirective(*this, OMPD_loop, CodeGen);
}

void CodeGenFunction::EmitOMPParallelGenericLoopDirective(
    const OMPLoopDirective &S) {
  // Emit combined directive as if its consituent constructs are 'parallel'
  // and 'for'.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    emitOMPCopyinClause(CGF, S);
    (void)emitWorksharingDirective(CGF, S, /*HasCancel=*/false);
  };
  {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, S);
    emitCommonOMPParallelDirective(*this, S, OMPD_for, CodeGen,
                                   emitEmptyBoundParameters);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, S);
}

void CodeGenFunction::EmitOMPTeamsGenericLoopDirective(
    const OMPTeamsGenericLoopDirective &S) {
  // To be consistent with current behavior of 'target teams loop', emit
  // 'teams loop' as if its constituent constructs are 'teams' and 'distribute'.
  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitOMPLoopBodyWithStopPoint, S.getInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGen = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                            PrePostActionTy &Action) {
    Action.Enter(CGF);
    OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(CGF, OMPD_distribute,
                                                    CodeGenDistribute);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  emitCommonOMPTeamsDirective(*this, S, OMPD_distribute, CodeGen);
  emitPostUpdateForReductionClause(*this, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

#ifndef NDEBUG
static void emitTargetTeamsLoopCodegenStatus(CodeGenFunction &CGF,
                                             std::string StatusMsg,
                                             const OMPExecutableDirective &D) {
  bool IsDevice = CGF.CGM.getLangOpts().OpenMPIsTargetDevice;
  if (IsDevice)
    StatusMsg += ": DEVICE";
  else
    StatusMsg += ": HOST";
  SourceLocation L = D.getBeginLoc();
  auto &SM = CGF.getContext().getSourceManager();
  PresumedLoc PLoc = SM.getPresumedLoc(L);
  const char *FileName = PLoc.isValid() ? PLoc.getFilename() : nullptr;
  unsigned LineNo =
      PLoc.isValid() ? PLoc.getLine() : SM.getExpansionLineNumber(L);
  llvm::dbgs() << StatusMsg << ": " << FileName << ": " << LineNo << "\n";
}
#endif

static void emitTargetTeamsGenericLoopRegionAsParallel(
    CodeGenFunction &CGF, PrePostActionTy &Action,
    const OMPTargetTeamsGenericLoopDirective &S) {
  Action.Enter(CGF);
  // Emit 'teams loop' as if its constituent constructs are 'distribute,
  // 'parallel, and 'for'.
  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitInnerParallelForWhenCombined,
                              S.getDistInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGenTeams = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                                 PrePostActionTy &Action) {
    Action.Enter(CGF);
    CodeGenFunction::OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(
        CGF, OMPD_distribute, CodeGenDistribute, /*HasCancel=*/false);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  DEBUG_WITH_TYPE(TTL_CODEGEN_TYPE,
                  emitTargetTeamsLoopCodegenStatus(
                      CGF, TTL_CODEGEN_TYPE " as parallel for", S));
  emitCommonOMPTeamsDirective(CGF, S, OMPD_distribute_parallel_for,
                              CodeGenTeams);
  emitPostUpdateForReductionClause(CGF, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

static void emitTargetTeamsGenericLoopRegionAsDistribute(
    CodeGenFunction &CGF, PrePostActionTy &Action,
    const OMPTargetTeamsGenericLoopDirective &S) {
  Action.Enter(CGF);
  // Emit 'teams loop' as if its constituent construct is 'distribute'.
  auto &&CodeGenDistribute = [&S](CodeGenFunction &CGF, PrePostActionTy &) {
    CGF.EmitOMPDistributeLoop(S, emitOMPLoopBodyWithStopPoint, S.getInc());
  };

  // Emit teams region as a standalone region.
  auto &&CodeGen = [&S, &CodeGenDistribute](CodeGenFunction &CGF,
                                            PrePostActionTy &Action) {
    Action.Enter(CGF);
    CodeGenFunction::OMPPrivateScope PrivateScope(CGF);
    CGF.EmitOMPReductionClauseInit(S, PrivateScope);
    (void)PrivateScope.Privatize();
    CGF.CGM.getOpenMPRuntime().emitInlinedDirective(
        CGF, OMPD_distribute, CodeGenDistribute, /*HasCancel=*/false);
    CGF.EmitOMPReductionClauseFinal(S, /*ReductionKind=*/OMPD_teams);
  };
  DEBUG_WITH_TYPE(TTL_CODEGEN_TYPE,
                  emitTargetTeamsLoopCodegenStatus(
                      CGF, TTL_CODEGEN_TYPE " as distribute", S));
  emitCommonOMPTeamsDirective(CGF, S, OMPD_distribute, CodeGen);
  emitPostUpdateForReductionClause(CGF, S,
                                   [](CodeGenFunction &) { return nullptr; });
}

void CodeGenFunction::EmitOMPTargetTeamsGenericLoopDirective(
    const OMPTargetTeamsGenericLoopDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    if (S.canBeParallelFor())
      emitTargetTeamsGenericLoopRegionAsParallel(CGF, Action, S);
    else
      emitTargetTeamsGenericLoopRegionAsDistribute(CGF, Action, S);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

void CodeGenFunction::EmitOMPTargetTeamsGenericLoopDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName,
    const OMPTargetTeamsGenericLoopDirective &S) {
  // Emit SPMD target parallel loop region as a standalone region.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    if (S.canBeParallelFor())
      emitTargetTeamsGenericLoopRegionAsParallel(CGF, Action, S);
    else
      emitTargetTeamsGenericLoopRegionAsDistribute(CGF, Action, S);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr &&
         "Target device function emission failed for 'target teams loop'.");
}

static void emitTargetParallelGenericLoopRegion(
    CodeGenFunction &CGF, const OMPTargetParallelGenericLoopDirective &S,
    PrePostActionTy &Action) {
  Action.Enter(CGF);
  // Emit as 'parallel for'.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    Action.Enter(CGF);
    CodeGenFunction::OMPCancelStackRAII CancelRegion(
        CGF, OMPD_target_parallel_loop, /*hasCancel=*/false);
    CGF.EmitOMPWorksharingLoop(S, S.getEnsureUpperBound(), emitForLoopBounds,
                               emitDispatchForLoopBounds);
  };
  emitCommonOMPParallelDirective(CGF, S, OMPD_for, CodeGen,
                                 emitEmptyBoundParameters);
}

void CodeGenFunction::EmitOMPTargetParallelGenericLoopDeviceFunction(
    CodeGenModule &CGM, StringRef ParentName,
    const OMPTargetParallelGenericLoopDirective &S) {
  // Emit target parallel loop region as a standalone region.
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetParallelGenericLoopRegion(CGF, S, Action);
  };
  llvm::Function *Fn;
  llvm::Constant *Addr;
  // Emit target region as a standalone region.
  CGM.getOpenMPRuntime().emitTargetOutlinedFunction(
      S, ParentName, Fn, Addr, /*IsOffloadEntry=*/true, CodeGen);
  assert(Fn && Addr && "Target device function emission failed.");
}

/// Emit combined directive 'target parallel loop' as if its constituent
/// constructs are 'target', 'parallel', and 'for'.
void CodeGenFunction::EmitOMPTargetParallelGenericLoopDirective(
    const OMPTargetParallelGenericLoopDirective &S) {
  auto &&CodeGen = [&S](CodeGenFunction &CGF, PrePostActionTy &Action) {
    emitTargetParallelGenericLoopRegion(CGF, S, Action);
  };
  emitCommonOMPTargetDirective(*this, S, CodeGen);
}

void CodeGenFunction::EmitSimpleOMPExecutableDirective(
    const OMPExecutableDirective &D) {
  if (const auto *SD = dyn_cast<OMPScanDirective>(&D)) {
    EmitOMPScanDirective(*SD);
    return;
  }
  if (!D.hasAssociatedStmt() || !D.getAssociatedStmt())
    return;
  auto &&CodeGen = [&D](CodeGenFunction &CGF, PrePostActionTy &Action) {
    OMPPrivateScope GlobalsScope(CGF);
    if (isOpenMPTaskingDirective(D.getDirectiveKind())) {
      // Capture global firstprivates to avoid crash.
      for (const auto *C : D.getClausesOfKind<OMPFirstprivateClause>()) {
        for (const Expr *Ref : C->varlists()) {
          const auto *DRE = cast<DeclRefExpr>(Ref->IgnoreParenImpCasts());
          if (!DRE)
            continue;
          const auto *VD = dyn_cast<VarDecl>(DRE->getDecl());
          if (!VD || VD->hasLocalStorage())
            continue;
          if (!CGF.LocalDeclMap.count(VD)) {
            LValue GlobLVal = CGF.EmitLValue(Ref);
            GlobalsScope.addPrivate(VD, GlobLVal.getAddress());
          }
        }
      }
    }
    if (isOpenMPSimdDirective(D.getDirectiveKind())) {
      (void)GlobalsScope.Privatize();
      ParentLoopDirectiveForScanRegion ScanRegion(CGF, D);
      emitOMPSimdRegion(CGF, cast<OMPLoopDirective>(D), Action);
    } else {
      if (const auto *LD = dyn_cast<OMPLoopDirective>(&D)) {
        for (const Expr *E : LD->counters()) {
          const auto *VD = cast<VarDecl>(cast<DeclRefExpr>(E)->getDecl());
          if (!VD->hasLocalStorage() && !CGF.LocalDeclMap.count(VD)) {
            LValue GlobLVal = CGF.EmitLValue(E);
            GlobalsScope.addPrivate(VD, GlobLVal.getAddress());
          }
          if (isa<OMPCapturedExprDecl>(VD)) {
            // Emit only those that were not explicitly referenced in clauses.
            if (!CGF.LocalDeclMap.count(VD))
              CGF.EmitVarDecl(*VD);
          }
        }
        for (const auto *C : D.getClausesOfKind<OMPOrderedClause>()) {
          if (!C->getNumForLoops())
            continue;
          for (unsigned I = LD->getLoopsNumber(),
                        E = C->getLoopNumIterations().size();
               I < E; ++I) {
            if (const auto *VD = dyn_cast<OMPCapturedExprDecl>(
                    cast<DeclRefExpr>(C->getLoopCounter(I))->getDecl())) {
              // Emit only those that were not explicitly referenced in clauses.
              if (!CGF.LocalDeclMap.count(VD))
                CGF.EmitVarDecl(*VD);
            }
          }
        }
      }
      (void)GlobalsScope.Privatize();
      CGF.EmitStmt(D.getInnermostCapturedStmt()->getCapturedStmt());
    }
  };
  if (D.getDirectiveKind() == OMPD_atomic ||
      D.getDirectiveKind() == OMPD_critical ||
      D.getDirectiveKind() == OMPD_section ||
      D.getDirectiveKind() == OMPD_master ||
      D.getDirectiveKind() == OMPD_masked ||
      D.getDirectiveKind() == OMPD_unroll) {
    EmitStmt(D.getAssociatedStmt());
  } else {
    auto LPCRegion =
        CGOpenMPRuntime::LastprivateConditionalRAII::disable(*this, D);
    OMPSimdLexicalScope Scope(*this, D);
    CGM.getOpenMPRuntime().emitInlinedDirective(
        *this,
        isOpenMPSimdDirective(D.getDirectiveKind()) ? OMPD_simd
                                                    : D.getDirectiveKind(),
        CodeGen);
  }
  // Check for outer lastprivate conditional update.
  checkForLastprivateConditionalUpdate(*this, D);
}
